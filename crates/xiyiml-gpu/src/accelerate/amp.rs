use super::*;
use std::cell::Cell;
use xiyiml::amp::{GradScaler, StepOutcome};

// Limit mixed precision to explicit, uncached command captures. The counter
// also lets a model with no eligible matrix products fail before submission.
thread_local! {
    static HALF_PRODUCTS: Cell<Option<usize>> = const { Cell::new(None) };
}

impl Gpu {
    /// Whether this Vulkan context was opened with native shader F16 support.
    pub fn supports_f16(&self) -> bool {
        self.0.half_gemm.is_some()
    }

    pub(crate) fn autocast_product(&self) -> bool {
        let Some(count) = HALF_PRODUCTS.get() else {
            return false;
        };
        HALF_PRODUCTS.set(Some(count + 1));
        true
    }

    fn mixed<T>(&self, run: impl FnOnce() -> Result<T>) -> Result<T> {
        if !self.supports_f16() {
            return Err(invalid("GPU lacks SHADER_F16"));
        }
        if HALF_PRODUCTS.get().is_some() {
            return Err(invalid("cannot nest mixed precision captures"));
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                HALF_PRODUCTS.set(None);
            }
        }
        HALF_PRODUCTS.set(Some(0));
        let _reset = Reset;
        run()
    }

    fn unscale(
        &self,
        loss: &GpuTensor,
        gradients: &mut [Option<GpuTensor>],
        scale: f32,
    ) -> Result<bool> {
        let pipeline = self
            .0
            .unscale
            .as_ref()
            .ok_or_else(|| invalid("GPU lacks SHADER_F16"))?;
        if gradients.iter().all(Option::is_none) {
            return Err(invalid("no connected trainable gradients"));
        }
        let flag = self.compute_host(|| {
            let failed = self.allocate(&[])?;
            self.record(|enc| {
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
        })?;
        Ok(flag.item()? == 0.)
    }
}

impl GpuTensor {
    /// Strict `[M,K]` by `[K,N]` product. Native FP16 tiles and multiplication,
    /// with FP32 accumulation and output. Requires [Gpu::supports_f16].
    pub fn matmul_f16(&self, rhs: &Self) -> Result<Self> {
        self.gpu.check(rhs)?;
        self.matrix()?;
        rhs.matrix()?;
        if self.tokens.is_some() || rhs.tokens.is_some() {
            return Err(invalid("F16 matmul needs floating-point inputs"));
        }
        self.gpu.mixed(|| self.matrix_product(rhs, false, false))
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
        self.mixed_precision_step_with_loss(&[input], lr, scaler, |outputs| {
            let [output] = outputs else {
                return Err(invalid("provide a custom loss for multiple outputs"));
            };
            let (loss, grad) = output.loss_seed(&mut cache::Labels::direct(target))?;
            Ok((loss, vec![grad]))
        })
    }

    /// Custom loss for a single or multi-output GPU graph. Return a scalar loss
    /// and unscaled gradients for each output. Standard dense matrix products
    /// use F16 on the forward and reverse passes. Batched kernels stay F32.
    /// Reject graphs without any eligible products instead of reporting AMP.
    pub fn mixed_precision_step_with_loss(
        &mut self,
        inputs: &[&GpuTensor],
        lr: f32,
        scaler: &mut GradScaler,
        loss: impl FnOnce(&[GpuTensor]) -> Result<(GpuTensor, Vec<GpuTensor>)>,
    ) -> Result<(GpuTensor, StepOutcome)> {
        mlp::Update::sgd(lr)?;
        let mut state = scaler.state_dict()?;
        let scale = scaler.get_scale() as f32;
        let (value, mut grads) = self.gpu.mixed(|| {
            self.differentiate(inputs, None, |outputs| {
                if HALF_PRODUCTS.get() == Some(0) {
                    return Err(invalid("model has no eligible FP16 matrix products"));
                }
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
                        seed.scale(scale)
                    })
                    .collect::<Result<_>>()?;
                Ok((value, scaled))
            })
        })?;
        let finite = self.gpu.unscale(&value, &mut grads.parameters, scale)?;
        if finite {
            self.apply_gradients(&grads.parameters, lr)?;
        }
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
                state.scale = f64::from((state.scale * state.config.backoff_factor) as f32);
                state.growth_tracker = 0;
            }
            scaler.load_state_dict(&state)?;
        }
        Ok((
            value,
            if finite {
                StepOutcome::Applied
            } else {
                StepOutcome::SkippedNonFinite
            },
        ))
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn no_half_feature_uses_regular_pipelines_and_rejects_amp() -> Result<()> {
    let adapter = Gpu::adapters()?
        .into_iter()
        .next()
        .ok_or_else(|| invalid("no hardware GPU"))?;
    let gpu = Gpu::open_with_features(adapter, wgpu::Features::empty())?;
    assert!(!gpu.supports_f16());
    let x = gpu.upload(&Tensor::from_f32_values(vec![2.], vec![1, 1])?)?;
    assert!(x.matmul_f16(&x).is_err());
    assert_eq!(x.matmul(&x)?.to_cpu()?.item()?, 4.);
    let layer = nn::Linear::new(1, 1, true, &mut xiyiml::random::Rng::new(1))?;
    layer.to_dtype(xiyiml::DType::F32)?;
    let mut net = gpu.accelerate(&layer)?;
    let start = gpu.transfer_stats();
    assert!(
        net.mixed_precision_step(&x, Target::Mse(&x), 0.01, &mut GradScaler::default())
            .is_err()
    );
    assert_eq!(gpu.transfer_stats(), start);
    Ok(())
}
