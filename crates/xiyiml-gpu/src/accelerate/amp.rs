use super::*;
use std::cell::Cell;
use xiyiml::{
    DType,
    amp::{GradScaler, StepOutcome},
};

// Mode 0 preserves the original native half products with F32 outputs.
// Modes 1 and 2 round eligible inputs and outputs around F32 accumulation.
thread_local! {
    static MIXED: Cell<Option<(u32, usize)>> = const { Cell::new(None) };
}
fn mode(dtype: DType) -> Result<u32> {
    match dtype {
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        _ => Err(invalid("GPU autocast requires F16 or BF16")),
    }
}

struct Scope(Option<(u32, usize)>);
impl Drop for Scope {
    fn drop(&mut self) {
        MIXED.set(self.0);
    }
}

impl Gpu {
    /// Whether this Vulkan context was opened with native shader F16 support.
    pub fn supports_f16(&self) -> bool {
        self.0.half_gemm.is_some()
    }

    pub(crate) fn autocast_product(&self) -> Result<Option<(&ComputePipeline, u32)>> {
        let Some((rounding, count)) = MIXED.get() else {
            return Ok(None);
        };
        MIXED.set(Some((rounding, count + 1)));
        if rounding != 2
            && let Some(native) = &self.0.half_gemm
        {
            return Ok(Some((native, rounding)));
        }
        let pipeline = &self.cached_program(
            &self.0.rounded_gemm,
            ["half_gemm"],
            &[],
            concat!(
                include_str!("../rounding.wgsl"),
                "alias Tile = vec4f;\nfn operand(x:f32)->f32{return rounded(x,p.rounding);}\n",
                include_str!("amp.wgsl")
            ),
        )?[0];
        Ok(Some((pipeline, rounding)))
    }

    /// Batched matrix products and spatial convolutions reuse their existing
    /// F32 pipelines with explicitly rounded operands and destination.
    pub(crate) fn rounded_operands(&self) -> Option<u32> {
        let (rounding, count) = MIXED.get()?;
        if rounding == 0 {
            return None;
        }
        MIXED.set(Some((rounding, count + 1)));
        Some(rounding)
    }

    fn mixed<T>(&self, rounding: u32, run: impl FnOnce() -> Result<T>) -> Result<T> {
        if rounding == 0 && !self.supports_f16() {
            return Err(invalid("GPU lacks SHADER_F16"));
        }
        if MIXED.get().is_some() {
            return Err(invalid("cannot nest mixed precision captures"));
        }
        let _reset = Scope(MIXED.replace(Some((rounding, 0))));
        run()
    }

    fn unscale(
        &self,
        loss: &GpuTensor,
        gradients: &mut [Option<GpuTensor>],
        scale: f32,
    ) -> Result<(CommandEncoder, GpuTensor)> {
        let pipeline = &self.cached_program(
            &self.0.unscale,
            ["unscale"],
            &[],
            include_str!("unscale.wgsl"),
        )?[0];
        if gradients.iter().all(Option::is_none) {
            return Err(invalid("no connected trainable gradients"));
        }
        // Leave the encoder open so grouped optimizers can append candidate
        // checks and reuse the same flag and synchronization.
        self.capture(|| {
            let failed = self.allocate(&[])?;
            self.record(|enc| {
                enc.clear_buffer(&failed.buffer);
                for grad in gradients.iter_mut().flatten() {
                    let n = grad.numel() as u32;
                    let groups = n.div_ceil(256);
                    // Distinct outputs also handle shared gradients and views.
                    let dst = self.allocate(grad.shape())?;
                    self.dispatch(
                        enc,
                        pipeline,
                        &[n, scale.to_bits()],
                        &[&loss.buffer, &grad.buffer, &dst.buffer, &failed.buffer],
                        [groups.min(65535), groups.div_ceil(65535)],
                    )?;
                    *grad = dst;
                }
                Ok(failed)
            })
        })
    }

    pub(super) fn finite_flag(&self, encoder: CommandEncoder, failed: &GpuTensor) -> Result<bool> {
        self.finish_readback(
            encoder,
            4,
            |e, dst| e.copy_buffer_to_buffer(&failed.buffer, 0, dst, 0, 4),
            |bytes| Ok(bytes == [0; 4]),
        )
    }
}

impl GpuTensor {
    /// Round floating-point values on device, keeping an F32 storage buffer.
    pub fn round_to(&self, dtype: DType) -> Result<Self> {
        self.round_precision(mode(dtype)?)
    }
    pub(crate) fn round_precision(&self, rounding: u32) -> Result<Self> {
        self.round_with_bias(rounding, None, 0, false)
    }

    pub(super) fn round_with_bias(
        &self,
        rounding: u32,
        bias: Option<&GpuTensor>,
        rank: usize,
        relu: bool,
    ) -> Result<Self> {
        if self.tokens.is_some() {
            return Err(invalid("cannot round token IDs"));
        }
        let gpu = &self.gpu;
        let kernel = &gpu.cached_program(
            &gpu.0.cast_precision,
            ["cast_precision"],
            &[],
            concat!(include_str!("../rounding.wgsl"), include_str!("cast.wgsl")),
        )?[0];
        let dst = gpu.allocate(self.shape())?;
        let spatial = self.shape()[self.shape().len() - rank..]
            .iter()
            .product::<usize>();
        let channels = bias.map_or(0, |t| t.numel());
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                kernel,
                &[
                    self.numel() as u32,
                    rounding,
                    channels as u32,
                    spatial as u32,
                    relu as u32,
                ],
                &[
                    &self.buffer,
                    &dst.buffer,
                    bias.map_or(&gpu.0.dummy, |t| &t.buffer),
                ],
                grid_128(self.numel()),
            )
        })?;
        Ok(dst)
    }

    /// Strict `[M,K]` by `[K,N]` product. Native FP16 tiles and multiplication,
    /// with FP32 accumulation and output. Requires [Gpu::supports_f16].
    pub fn matmul_f16(&self, rhs: &Self) -> Result<Self> {
        self.gpu.check(rhs)?;
        self.matrix()?;
        rhs.matrix()?;
        if self.tokens.is_some() || rhs.tokens.is_some() {
            return Err(invalid("F16 matmul needs floating-point inputs"));
        }
        self.gpu.mixed(0, || self.matrix_product(rhs, false, false))
    }
}

impl Accelerated<'_> {
    /// SGD with FP32 master weights, F16 matrix products and dynamic loss
    /// scaling. Other operations, including the loss, run in F32. Only a
    /// 4-byte overflow flag is downloaded. Skipped steps leave weights alone
    /// but still advance any RNGs or running statistics used by the forward.
    ///
    /// ```no_run
    /// # use xiyiml_gpu::{Accelerated, GpuTensor, Target};
    /// # fn run(net: &mut Accelerated<'_>, x: &GpuTensor, y: &GpuTensor) -> xiyiml::Result<()> {
    /// let mut scaler = xiyiml::amp::GradScaler::default();
    /// let (loss, outcome) = net.mixed_precision_step(x, Target::Mse(y), 0.01, &mut scaler)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn mixed_precision_step(
        &mut self,
        input: &GpuTensor,
        target: Target<'_>,
        lr: f32,
        scaler: &mut GradScaler,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.mixed_update(
            &[input],
            mlp::Update::sgd(lr)?,
            0,
            scaler,
            objective(target),
        )
    }

    /// Native F16 products, F32 outputs and custom unscaled loss gradients.
    pub fn mixed_precision_step_with_loss(
        &mut self,
        inputs: &[&GpuTensor],
        lr: f32,
        scaler: &mut GradScaler,
        loss: impl FnOnce(&[GpuTensor]) -> Result<(GpuTensor, Vec<GpuTensor>)>,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.mixed_update(inputs, mlp::Update::sgd(lr)?, 0, scaler, loss)
    }

    /// F16 or BF16 autocast for dense, batched and convolutional products.
    /// Master parameters, optimizer state, reductions and tensor storage stay F32.
    pub fn mixed_precision_step_as(
        &mut self,
        dtype: DType,
        input: &GpuTensor,
        target: Target<'_>,
        lr: f32,
        scaler: &mut GradScaler,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.mixed_precision_step_with_loss_as(dtype, &[input], lr, scaler, objective(target))
    }

    /// Return the loss and one unscaled seed per graph output. The loss
    /// callback runs in F32, using the same forward as the reverse pass.
    pub fn mixed_precision_step_with_loss_as(
        &mut self,
        dtype: DType,
        inputs: &[&GpuTensor],
        lr: f32,
        scaler: &mut GradScaler,
        loss: impl FnOnce(&[GpuTensor]) -> Result<(GpuTensor, Vec<GpuTensor>)>,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.mixed_update(inputs, mlp::Update::sgd(lr)?, mode(dtype)?, scaler, loss)
    }

    /// Evaluate a device-only graph under the same policy as the typed training methods.
    pub fn mixed_precision_forward(
        &self,
        dtype: DType,
        inputs: &[&GpuTensor],
    ) -> Result<Vec<GpuTensor>> {
        self.gpu.mixed(mode(dtype)?, || {
            self.gpu.segment(|| {
                let result = self.forward_multi(inputs)?;
                eligible()?;
                Ok(result)
            })
        })
    }

    fn mixed_update(
        &self,
        inputs: &[&GpuTensor],
        update: mlp::Update<'_>,
        rounding: u32,
        scaler: &mut GradScaler,
        loss: impl FnOnce(&[GpuTensor]) -> Result<(GpuTensor, Vec<GpuTensor>)>,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.mixed_gradients(inputs, rounding, scaler, loss, |grads, encoder, failed| {
            if !self.gpu.finite_flag(encoder, &failed)? {
                return Ok(false);
            }
            self.gpu
                .submit(self.prepare_gradient_update(grads, update)?);
            Ok(true)
        })
    }

    /// Apply a grouped GPU optimizer to a resident batch under F16 or BF16 autocast.
    pub fn mixed_optimize(
        &mut self,
        optimizer: &mut GpuOptimizer,
        dtype: DType,
        input: &GpuTensor,
        target: Target<'_>,
        scaler: &mut GradScaler,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.mixed_optimize_with_loss(optimizer, dtype, &[input], scaler, objective(target))
    }

    /// Apply a grouped GPU optimizer using a custom loss and unscaled output seeds.
    /// Nonfinite losses, gradients, proposed weights or optimizer history skip
    /// all groups and trigger the same scaler backoff.
    pub fn mixed_optimize_with_loss(
        &mut self,
        optimizer: &mut GpuOptimizer,
        dtype: DType,
        inputs: &[&GpuTensor],
        scaler: &mut GradScaler,
        loss: impl FnOnce(&[GpuTensor]) -> Result<(GpuTensor, Vec<GpuTensor>)>,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.check_optimizer(optimizer)?;
        self.mixed_gradients(
            inputs,
            mode(dtype)?,
            scaler,
            loss,
            |grads, encoder, failed| optimizer.step_after_unscale(grads, encoder, failed),
        )
    }

    fn mixed_gradients(
        &self,
        inputs: &[&GpuTensor],
        rounding: u32,
        scaler: &mut GradScaler,
        loss: impl FnOnce(&[GpuTensor]) -> Result<(GpuTensor, Vec<GpuTensor>)>,
        apply: impl FnOnce(&[Option<GpuTensor>], CommandEncoder, GpuTensor) -> Result<bool>,
    ) -> Result<(GpuTensor, StepOutcome)> {
        let state = scaler.state_dict()?;
        let scale = scaler.get_scale() as f32;
        let (value, mut grads) = self.gpu.mixed(rounding, || {
            self.capture_gradients(inputs, None, false, |outputs| {
                eligible()?;
                let _restore = Scope(MIXED.take());
                let (value, seeds) = loss(outputs)?;
                self.gpu.check(&value)?;
                if value.numel() != 1 || value.tokens.is_some() {
                    return Err(invalid("expected a floating-point scalar loss"));
                }
                let scaled = seeds
                    .into_iter()
                    .map(|seed| {
                        self.gpu.check(&seed)?;
                        if seed.tokens.is_some() {
                            return Err(invalid("expected floating-point gradients"));
                        }
                        if scale == 1. {
                            Ok(seed)
                        } else {
                            seed.scale(scale)
                        }
                    })
                    .collect::<Result<_>>()?;
                Ok((value, scaled))
            })
        })?;
        let (encoder, failed) = self.gpu.unscale(&value, &mut grads.parameters, scale)?;
        let finite = apply(&grads.parameters, encoder, failed)?;
        Ok((value, finish_scale(scaler, state, finite)?))
    }
}

pub(super) fn finish_scale(
    scaler: &mut GradScaler,
    mut state: xiyiml::amp::GradScalerState,
    finite: bool,
) -> Result<StepOutcome> {
    if state.config.enabled {
        if finite {
            state.growth_tracker += 1;
            if state.growth_tracker == state.config.growth_interval {
                let next = (state.scale * state.config.growth_factor) as f32;
                if next.is_finite() {
                    state.scale = f64::from(next);
                }
                state.growth_tracker = 0;
            }
        } else {
            let next = (state.scale * state.config.backoff_factor) as f32;
            if next > 0. {
                state.scale = f64::from(next);
            }
            state.growth_tracker = 0;
        }
        scaler.load_state_dict(&state)?;
    }
    Ok(if finite {
        StepOutcome::Applied
    } else {
        StepOutcome::SkippedNonFinite
    })
}

fn eligible() -> Result<()> {
    if let Some((_, 0)) = MIXED.get() {
        return Err(invalid("model has no eligible mixed-precision products"));
    }
    Ok(())
}
fn objective(
    target: Target<'_>,
) -> impl FnOnce(&[GpuTensor]) -> Result<(GpuTensor, Vec<GpuTensor>)> {
    move |outputs| {
        let [output] = outputs else {
            return Err(invalid("provide a custom loss for multiple outputs"));
        };
        let (loss, grad) = output.loss_seed(&mut cache::Labels::direct(target))?;
        Ok((loss, vec![grad]))
    }
}

impl AcceleratedAdam<'_, '_> {
    /// Adam, AdamW or AMSGrad under native F16 matrix-product autocast.
    pub fn mixed_precision_step(
        &mut self,
        input: &GpuTensor,
        target: Target<'_>,
        scaler: &mut GradScaler,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.mixed_precision_step_with_loss(&[input], scaler, objective(target))
    }

    /// Native F16 products and an F32 custom loss.
    pub fn mixed_precision_step_with_loss(
        &mut self,
        inputs: &[&GpuTensor],
        scaler: &mut GradScaler,
        loss: impl FnOnce(&[GpuTensor]) -> Result<(GpuTensor, Vec<GpuTensor>)>,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.mixed_update(inputs, 0, scaler, loss)
    }

    /// Typed autocast. Skipped steps do not advance moments or the step counter.
    pub fn mixed_precision_step_as(
        &mut self,
        dtype: DType,
        input: &GpuTensor,
        target: Target<'_>,
        scaler: &mut GradScaler,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.mixed_precision_step_with_loss_as(dtype, &[input], scaler, objective(target))
    }
    /// F16 or BF16 graph products, with one unscaled gradient per output.
    pub fn mixed_precision_step_with_loss_as(
        &mut self,
        dtype: DType,
        inputs: &[&GpuTensor],
        scaler: &mut GradScaler,
        loss: impl FnOnce(&[GpuTensor]) -> Result<(GpuTensor, Vec<GpuTensor>)>,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.mixed_update(inputs, mode(dtype)?, scaler, loss)
    }
    fn mixed_update(
        &mut self,
        inputs: &[&GpuTensor],
        rounding: u32,
        scaler: &mut GradScaler,
        loss: impl FnOnce(&[GpuTensor]) -> Result<(GpuTensor, Vec<GpuTensor>)>,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.validate()?;
        let next = self
            .steps()
            .checked_add(1)
            .ok_or_else(|| invalid("Adam step overflow"))?;
        let result = self.model.mixed_update(
            inputs,
            mlp::Update::Adam(&self.state),
            rounding,
            scaler,
            loss,
        )?;
        if result.1 == StepOutcome::Applied {
            self.state.steps = next;
        }
        Ok(result)
    }
}
#[test]
#[ignore = "requires hardware Vulkan compute"]
fn no_half_feature_rejects_native_but_supports_typed_amp() -> Result<()> {
    let adapter = Gpu::adapters()?
        .into_iter()
        .next()
        .ok_or_else(|| invalid("no hardware GPU"))?;
    let gpu = Gpu::open_with_features(adapter, wgpu::Features::empty())?;
    assert!(!gpu.supports_f16());
    let x = gpu.upload(&Tensor::from_f32_values(vec![2.], vec![1, 1])?)?;
    assert!(x.matmul_f16(&x).is_err());
    assert_eq!(x.matmul(&x)?.to_cpu()?.item()?, 4.);
    for dtype in [DType::F16, DType::BF16] {
        let packed = x.pack16(dtype)?;
        assert_eq!(packed.matmul(&packed)?.to_cpu()?.item()?, 4.);
        assert!(packed.matmul_f16_accum(&packed).is_err());
    }
    let layer = nn::Linear::new(1, 1, true, &mut xiyiml::random::Rng::new(1))?;
    layer.to_dtype(xiyiml::DType::F32)?;
    let mut net = gpu.accelerate(&layer)?;
    let start = gpu.transfer_stats();
    assert!(
        net.mixed_precision_step(&x, Target::Mse(&x), 0.01, &mut GradScaler::default())
            .is_err()
    );
    assert_eq!(gpu.transfer_stats(), start);
    let mut scale = GradScaler::new(xiyiml::amp::GradScalerConfig {
        init_scale: 4.,
        ..Default::default()
    })?;
    for dtype in [DType::F16, DType::BF16] {
        let (loss, status) =
            net.mixed_precision_step_as(dtype, &x, Target::Mse(&x), 0.01, &mut scale)?;
        assert_eq!(status, StepOutcome::Applied);
        assert!(loss.to_cpu()?.item()?.is_finite());
    }
    Ok(())
}
