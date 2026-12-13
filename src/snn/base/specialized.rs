use super::super::{
    interaction::{IlcKind, Interaction, NoiseConfig},
    normalization::{MpbnConfig, MpbnLif},
};
use super::*;
use crate::random::{Rng, RngState};

/// Custom membrane charge with group-specific feedback, colored noise, or both.
#[derive(Debug)]
pub struct PopulationNode<C> {
    pub charge: C,
    inner: Interaction,
    mode: StepMode,
}
impl<C: Charge> PopulationNode<C> {
    fn from_inner(charge: C, inner: Interaction) -> Self {
        Self {
            charge,
            inner,
            mode: StepMode::BatchFirst,
        }
    }
    pub fn ilc(
        charge: C,
        actions: usize,
        population: usize,
        config: NeuronConfig,
        dtype: DType,
        rng: &mut Rng,
    ) -> Result<Self> {
        Ok(Self::from_inner(
            charge,
            Interaction::ilc(actions, population, IlcKind::If, config, dtype, rng)?,
        ))
    }
    pub fn noisy(
        charge: C,
        nodes: usize,
        config: NeuronConfig,
        noise: NoiseConfig,
        dtype: DType,
    ) -> Result<Self> {
        Ok(Self::from_inner(
            charge,
            Interaction::base(nodes, dtype, IlcKind::If, config)?.with_noise(noise)?,
        ))
    }
    pub fn noisy_ilc(
        charge: C,
        group_shape: [usize; 2],
        config: NeuronConfig,
        noise: NoiseConfig,
        dtype: DType,
        rng: &mut Rng,
    ) -> Result<Self> {
        let mut result = Self::ilc(charge, group_shape[0], group_shape[1], config, dtype, rng)?;
        result.inner = result.inner.with_noise(noise)?;
        Ok(result)
    }
    pub fn noisy_non_spiking(
        charge: C,
        nodes: usize,
        decode: Decode,
        noise: NoiseConfig,
        dtype: DType,
    ) -> Result<Self> {
        Ok(Self::from_inner(
            charge,
            Interaction::noisy_non_spiking_if(nodes, decode, noise, dtype)?,
        ))
    }
    pub fn reset_noise(&self, segments: usize, steps: usize) -> Result<()> {
        self.inner.reset_noise(segments, steps)
    }
    pub fn load_colored_noise(&self, noise: &Tensor) -> Result<()> {
        self.inner.load_colored_noise(noise)
    }
    pub fn cancel_load(&self) {
        self.inner.cancel_load()
    }
    pub fn get_colored_noise(&self) -> Option<Tensor> {
        self.inner.get_colored_noise()
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        self.inner.run(x, None, Some(&self.charge))
    }
    fn fresh(&self, x: &Tensor, params: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        let y = self
            .inner
            .run(&layout(x, self.mode)?, params, Some(&self.charge))?;
        if y.ndim() == 3 {
            restore(y, self.mode)
        } else {
            Ok(y)
        }
    }
}

macro_rules! module {
    () => {
        fn forward(&self, x: &Tensor) -> Result<Tensor> {
            self.fresh(x, None)
        }
        fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
            self.fresh(x, Some(s))
        }
        fn parameters(&self) -> Vec<Tensor> {
            self.named_parameters().into_iter().map(|t| t.1).collect()
        }
        fn named_parameters(&self) -> Vec<(String, Tensor)> {
            let mut p = self.inner.named_parameters();
            p.extend(charge_values(&self.charge, false));
            p
        }
        fn named_buffers(&self) -> Vec<(String, Tensor)> {
            let mut b = self.inner.named_buffers();
            b.extend(charge_values(&self.charge, true));
            b
        }
        fn train(&mut self) {
            self.inner.train()
        }
        fn eval(&mut self) {
            self.inner.eval()
        }
        fn is_training(&self) -> bool {
            self.inner.is_training()
        }
        fn step_mode(&self) -> Option<StepMode> {
            Some(self.mode)
        }
        fn set_step_mode(&mut self, mode: StepMode) {
            if self.mode != mode
                && let Some(stream) = self.temporal_memory()
            {
                stream.reset_memory();
            }
            self.mode = mode;
        }
    };
}

impl<C: Charge> Module for PopulationNode<C> {
    fn supports_step_mode(&self, mode: StepMode) -> bool {
        mode != StepMode::Single
    }
    module!();
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.inner.rng_states()
    }
    fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        self.inner.load_rng_states(s)
    }
    fn apply_dtype_preference(&self, dtype: DType) -> Result<()> {
        self.inner.apply_dtype_preference(dtype)
    }
}

/// Membrane-potential batch normalization after a user-supplied charge rule.
/// `MpbnConfig::tau` and `decay_input` apply only to the built-in MpbnLif.
#[derive(Debug)]
pub struct MpbnBaseNode<C> {
    pub charge: C,
    inner: MpbnLif,
    mode: StepMode,
    voltage: RefCell<Option<Tensor>>,
}
impl<C: Charge> MpbnBaseNode<C> {
    pub fn new(charge: C, channels: usize, mut cfg: MpbnConfig) -> Result<Self> {
        cfg.tau = 2.;
        Ok(Self {
            charge,
            inner: MpbnLif::new(channels, cfg)?,
            mode: StepMode::BatchFirst,
            voltage: RefCell::new(None),
        })
    }
    pub fn reset(&self) {
        self.voltage.replace(None);
    }
    pub fn voltage(&self) -> Option<Tensor> {
        self.voltage.borrow().clone()
    }
    pub fn detach_state(&self) {
        let v = self.voltage().map(|v| v.detach());
        self.voltage.replace(v);
    }
    pub fn fold_threshold(&mut self, normalize_residual: bool, running_stats: bool) -> Result<()> {
        self.inner
            .fold_threshold(normalize_residual, running_stats)?;
        self.reset();
        Ok(())
    }
    pub fn unfold_threshold(&mut self) {
        self.inner.unfold_threshold();
        self.reset();
    }
    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        v: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.inner.run_charge(x, v, None, false, Some(&self.charge))
    }
    pub fn multi_step_trace(&self, x: &Tensor, v: Option<&Tensor>) -> Result<(Tensor, Tensor)> {
        self.inner.run_charge(x, v, None, true, Some(&self.charge))
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        let (y, v) = self.multi_step_with_state(x, self.voltage().as_ref())?;
        self.voltage.replace(Some(v));
        Ok(y)
    }
    pub fn single_step(&self, x: &Tensor) -> Result<Tensor> {
        self.multi_step(&x.unsqueeze(0)?)?.squeeze(Some(0))
    }
    fn fresh(&self, x: &Tensor, params: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        if self.mode == StepMode::Single && params.is_none() {
            return self.single_step(x);
        }
        let (y, _) = self.inner.run_charge(
            &layout(x, self.mode)?,
            None,
            params,
            false,
            Some(&self.charge),
        )?;
        restore(y, self.mode)
    }
}
impl<C: Charge> TemporalMemory for MpbnBaseNode<C> {
    fn memory_slots(&self) -> Result<Vec<crate::nn::MemorySlot<'_>>> {
        Ok(vec![crate::nn::MemorySlot::from_cell("v", &self.voltage)])
    }
    fn reset_memory(&self) {
        self.reset();
    }
    fn detach_memory(&self) -> Result<()> {
        self.detach_state();
        Ok(())
    }
}
impl<C: Charge> Module for MpbnBaseNode<C> {
    fn forward_frames_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        Ok(self
            .inner
            .run_charge(x, None, Some(s), false, Some(&self.charge))?
            .0)
    }
    module!();
    fn temporal_memory(&self) -> Option<&dyn TemporalMemory> {
        Some(self)
    }
}
