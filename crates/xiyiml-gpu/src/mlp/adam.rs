use super::*;
use crate::accelerate::resume::{self, Layout};
use std::path::Path;
use xiyiml::optim::AdamConfig;

const WORDS: usize = 12;
const BYTES: u64 = 4 * WORDS as u64;

#[derive(Debug)]
struct Moments {
    gradient: Option<GpuTensor>,
    first: GpuTensor,
    second: GpuTensor,
    maxima: GpuTensor,
}

impl Moments {
    fn new(gpu: &Gpu, p: &GpuTensor, amsgrad: bool, scratch: bool) -> Result<Self> {
        Ok(Self {
            gradient: scratch.then(|| gpu.allocate(p.shape())).transpose()?,
            first: gpu.allocate(p.shape())?,
            second: gpu.allocate(p.shape())?,
            maxima: gpu.allocate(if amsgrad { p.shape() } else { &[] })?,
        })
    }
}

#[derive(Debug)]
pub(crate) struct AdamState {
    config: AdamConfig,
    pub(crate) steps: u64,
    uniform: Buffer,
    moments: Vec<Vec<Option<Moments>>>,
}

/// An MLP and its persistent F32 Adam, AdamW or AMSGrad state.
#[derive(Debug)]
pub struct GpuAdam {
    model: GpuMlp,
    state: AdamState,
}

fn validate(c: &AdamConfig) -> Result<()> {
    let positive = |v: f64| (v as f32).is_normal() && v as f32 > 0.;
    if (c.learning_rate != 0. && !positive(c.learning_rate))
        || !positive(c.epsilon)
        || !(0.0..1.0).contains(&(c.beta1 as f32))
        || !(0.0..1.0).contains(&(c.beta2 as f32))
        || c.beta1 < 0.
        || c.beta2 < 0.
        || c.weight_decay < 0.
        || !(c.learning_rate as f32 * c.weight_decay as f32).is_finite()
    {
        return Err(invalid("invalid GPU Adam configuration"));
    }
    Ok(())
}

impl GpuAdam {
    pub fn new(mut model: GpuMlp, config: AdamConfig) -> Result<Self> {
        model.clear_cache();
        let state = AdamState::mlp(&model, config)?;
        Ok(Self { model, state })
    }

    pub fn model(&self) -> &GpuMlp {
        &self.model
    }

    /// Discard moments but retain the current model weights.
    pub fn into_model(mut self) -> GpuMlp {
        self.model.clear_cache();
        self.model
    }

    pub fn steps(&self) -> u64 {
        self.state.steps
    }

    pub fn config(&self) -> &AdamConfig {
        self.state.config()
    }

    fn layout(&self) -> Layout {
        Layout::standalone(self.model.layers.iter().enumerate().flat_map(|(i, l)| {
            std::iter::once((format!("parameter/{i}.weight"), &l.weight, l.train_weight)).chain(
                l.bias
                    .as_ref()
                    .map(|b| (format!("parameter/{i}.bias"), b, l.train_bias)),
            )
        }))
    }

    /// Save standalone MLP weights, moments and loop state. EMA requires Accelerated.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>, state: &GpuTrainingState) -> Result<()> {
        self.save_checkpoint_with_extras(path, state, &[])
    }

    /// Include named CPU tensors alongside the complete optimizer state.
    pub fn save_checkpoint_with_extras(
        &self,
        path: impl AsRef<Path>,
        state: &GpuTrainingState,
        extras: &[(String, Tensor)],
    ) -> Result<()> {
        self.layout().save(
            &self.model.gpu,
            path.as_ref(),
            None,
            Some(&self.state),
            state,
            extras,
        )
    }

    /// Restore an identically structured standalone MLP, including Adam settings.
    pub fn load_checkpoint(&mut self, path: impl AsRef<Path>) -> Result<GpuTrainingState> {
        Ok(self
            .load_checkpoint_checked(path.as_ref(), resume::no_extras)?
            .0)
    }

    /// Restore the optimizer and return user tensors sorted by name.
    pub fn load_checkpoint_with_extras(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<(GpuTrainingState, Vec<(String, Tensor)>)> {
        self.load_checkpoint_checked(path.as_ref(), Ok)
    }

    fn load_checkpoint_checked<T>(
        &mut self,
        path: &Path,
        check: impl FnOnce(resume::Extras) -> Result<T>,
    ) -> Result<(GpuTrainingState, T)> {
        let (state, adam, checked) =
            self.layout()
                .load_mlp(path, &self.model.gpu, &self.model, check)?;
        self.model.clear_training();
        self.state = adam;
        Ok((state, checked))
    }

    pub fn set_learning_rate(&mut self, lr: f64) -> Result<()> {
        self.state.set_learning_rate(lr)
    }

    /// Train in the supplied sample order with persistent moments and one bias correction per batch.
    pub fn train_epoch(
        &mut self,
        data: &GpuSamples,
        indices: &[usize],
        batch: usize,
    ) -> Result<f64> {
        Gpu::check_adam_recording()?;
        let losses = self
            .model
            .batches(data, indices, batch, Some(Update::Adam(&self.state)))?;
        self.state.steps += losses.shape()[0] as u64;
        samples::epoch_mean(&losses, indices.len(), batch)
    }

    /// Train one CPU classification batch and return the pre-update mean loss.
    pub fn train_batch(&mut self, input: &Tensor, labels: &[usize]) -> Result<f64> {
        let loss = self
            .model
            .train_host(input, labels, Update::Adam(&self.state))?;
        self.state.steps += 1;
        Ok(loss)
    }

    pub fn step(&mut self, input: &GpuTensor, target: Target<'_>) -> Result<GpuTensor> {
        Gpu::check_adam_recording()?;
        let loss = self
            .model
            .prepare_step(input, target, Update::Adam(&self.state))?
            .submit()?;
        self.state.steps += 1;
        Ok(loss)
    }
}

impl AdamState {
    pub(crate) fn config(&self) -> &AdamConfig {
        &self.config
    }

    /// In trainable parameter order. Gradient scratch and the next schedule
    /// are rebuilt by the next step, and are not optimizer state.
    pub(crate) fn moment_slots(
        &self,
    ) -> impl Iterator<Item = (&GpuTensor, &GpuTensor, Option<&GpuTensor>)> {
        self.moments.iter().flatten().flatten().map(|m| {
            (
                &m.first,
                &m.second,
                self.config.amsgrad.then_some(&m.maxima),
            )
        })
    }

    pub(super) fn mlp(model: &GpuMlp, config: AdamConfig) -> Result<Self> {
        Self::new(
            &model.gpu,
            config,
            model.layers.iter().map(|l| {
                [
                    l.train_weight.then_some(&l.weight),
                    l.bias.as_ref().filter(|_| l.train_bias),
                ]
            }),
            true,
        )
    }

    pub(crate) fn new<'a>(
        gpu: &Gpu,
        config: AdamConfig,
        layers: impl IntoIterator<Item = impl IntoIterator<Item = Option<&'a GpuTensor>>>,
        scratch: bool,
    ) -> Result<Self> {
        validate(&config)?;
        let mut moments = Vec::new();
        let mut trainable = false;
        for layer in layers {
            let mut row = Vec::new();
            for tensor in layer {
                trainable |= tensor.is_some();
                row.push(
                    tensor
                        .map(|p| Moments::new(gpu, p, config.amsgrad, scratch))
                        .transpose()?,
                );
            }
            moments.push(row);
        }
        if !trainable {
            return Err(invalid("Adam requires trainable parameters"));
        }
        let uniform = gpu.0.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: BYTES,
            usage: Usage::UNIFORM | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self {
            config,
            steps: 0,
            uniform,
            moments,
        })
    }

    pub(crate) fn set_learning_rate(&mut self, lr: f64) -> Result<()> {
        let new = AdamConfig {
            learning_rate: lr,
            ..self.config.clone()
        };
        validate(&new)?;
        self.config = new;
        Ok(())
    }

    pub(crate) fn dispatch(
        &self,
        layer: usize,
        index: usize,
        p: &GpuTensor,
        grad: &GpuTensor,
    ) -> Result<Dispatch> {
        let moments = self.moments[layer][index]
            .as_ref()
            .ok_or_else(|| invalid("unexpected gradient for a frozen parameter"))?;
        if p.shape() != grad.shape() || moments.first.shape() != p.shape() {
            return Err(Error::InvalidShape("Adam gradient shape mismatch".into()));
        }
        let blocks = p.buffer.size().div_ceil(4 * 256) as u32;
        p.gpu.bind(
            &p.gpu.0.adam,
            &self.uniform,
            &[
                &grad.buffer,
                &p.buffer,
                &moments.first.buffer,
                &moments.second.buffer,
                &moments.maxima.buffer,
            ],
            [blocks.min(65535), blocks.div_ceil(65535)],
        )
    }
    fn words(&self, step: u64) -> [u32; WORDS] {
        let c = &self.config;
        let bits = |x: f64| (x as f32).to_bits();
        [
            bits(c.learning_rate),
            bits(c.beta1),
            bits(c.beta2),
            bits(c.epsilon),
            bits(1. - c.beta1.powf(step as f64)),
            bits(1. - c.beta2.powf(step as f64)),
            bits(c.weight_decay),
            c.decoupled_weight_decay as u32,
            c.amsgrad as u32,
            bits(1. - c.beta1),
            bits(1. - c.beta2),
            0,
        ]
    }

    pub(super) fn update(
        &self,
        gpu: &Gpu,
        ops: &mut Vec<Dispatch>,
        layer: usize,
        bias: bool,
        p: &GpuTensor,
        gradient: impl FnOnce(&GpuTensor, f32) -> Result<Dispatch>,
    ) -> Result<()> {
        let moments = self.moments[layer][bias as usize].as_ref().unwrap();
        let grad = moments.gradient.as_ref().unwrap();
        ops.push(gradient(grad, 0.)?);
        gpu.check(p)?;
        ops.push(self.dispatch(layer, bias as usize, p, grad)?);
        Ok(())
    }
}

impl Update<'_> {
    pub(crate) fn schedule(self, gpu: &Gpu, count: usize) -> Result<Option<Buffer>> {
        let Self::Adam(state) = self else {
            return Ok(None);
        };
        let end = state
            .steps
            .checked_add(count as u64)
            .ok_or_else(|| invalid("Adam step overflow"))?;
        if count as u64 > gpu.0.limit / BYTES {
            return Err(invalid("Adam schedule exceeds device limit"));
        }
        let mut words = Vec::with_capacity(count * WORDS);
        for step in state.steps + 1..=end {
            words.extend(state.words(step));
        }
        Ok(Some(gpu.init(&words, Usage::COPY_SRC)))
    }

    pub(crate) fn set_step(self, enc: &mut CommandEncoder, params: Option<&Buffer>, index: usize) {
        if let Self::Adam(state) = self {
            enc.copy_buffer_to_buffer(
                params.unwrap(),
                index as u64 * BYTES,
                &state.uniform,
                0,
                BYTES,
            );
        }
    }
}
