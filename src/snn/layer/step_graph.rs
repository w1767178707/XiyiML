use super::*;
use crate::snn::{Neuron, NeuronConfig, Reset, SpikingLayer};
use nn::{ForwardGraph, GraphValue};

/// Balanced concatenation copies each frame at most once per tree level.
pub(in crate::snn) fn stack_frames(
    g: &mut ForwardGraph<'_>,
    values: &[GraphValue],
) -> Result<GraphValue> {
    if let [only] = values {
        return g.unsqueeze(*only, 1);
    }
    if values.is_empty() {
        return Err(invalid("expected at least one frame"));
    }
    let (left, right) = values.split_at(values.len() / 2);
    let left = stack_frames(g, left)?;
    let right = stack_frames(g, right)?;
    g.concat(left, right, 1)
}

/// Shared time length for graph-specialized layers. Clone this handle to link
/// the stem, feedback edges and all per-frame normalizers in one model.
/// A compiled graph captures the length at construction time.
#[derive(Debug, Clone)]
pub struct SequenceSteps(std::rc::Rc<std::cell::Cell<usize>>);

impl Default for SequenceSteps {
    fn default() -> Self {
        Self(std::rc::Rc::new(std::cell::Cell::new(1)))
    }
}
impl SequenceSteps {
    pub fn new(steps: usize) -> Result<Self> {
        let value = Self::default();
        value.set(steps)?;
        Ok(value)
    }
    pub fn get(&self) -> usize {
        self.0.get()
    }
    /// Set the time dimension for CPU execution and subsequent graph builds.
    pub fn set(&self, steps: usize) -> Result<()> {
        if steps == 0 || steps > isize::MAX as usize {
            return Err(invalid("expected a positive frame count"));
        }
        self.0.set(steps);
        Ok(())
    }
}

/// Run the same BatchNorm2d in time order over [batch, time, channels, height, width].
/// Statistics update once per frame in training mode. The number of frames is
/// fixed when constructing the graph. Batch and spatial dimensions can vary.
#[derive(Debug)]
pub struct FrameBatchNorm2d {
    pub module: nn::BatchNorm2d,
    steps: SequenceSteps,
    dynamic: bool,
}

impl FrameBatchNorm2d {
    pub fn new(module: nn::BatchNorm2d, steps: usize) -> Result<Self> {
        Ok(Self {
            module,
            steps: SequenceSteps::new(steps)?,
            dynamic: false,
        })
    }

    /// Follow the shared sequence length instead of fixing it at construction.
    pub fn dynamic(module: nn::BatchNorm2d, steps: &SequenceSteps) -> Self {
        Self {
            module,
            steps: steps.clone(),
            dynamic: true,
        }
    }

    /// Dynamic layers can consume a runtime sequence length on supported devices.
    /// The CPU reference graph follows the shared `SequenceSteps` handle.
    pub fn is_dynamic(&self) -> bool {
        self.dynamic
    }

    fn run(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        if x.shape().get(1) != Some(&self.steps.get()) {
            return Err(shape(
                "frame batch normalization needs its configured step count",
            ));
        }
        run_frames(&self.module, x, state, StepMode::BatchFirst, false)
    }
}

impl Module for FrameBatchNorm2d {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, None)
    }

    fn forward_with_state(&self, x: &Tensor, state: &FunctionalState<'_>) -> Result<Tensor> {
        self.run(x, Some(state))
    }

    fn forward_graph(&self) -> Result<Option<ForwardGraph<'_>>> {
        ForwardGraph::build(|g, x| {
            let x = g.expect_rank(x, 5)?;
            let x = g.expect_dim(x, 1, self.steps.get(), Some(self.steps.get()))?;
            if !self.module.is_training() && self.module.tracks_running_stats() {
                let flat = g.flatten_range(x, 0, 1)?;
                let y = g.apply(flat, &self.module)?;
                return g.restore_frames(y, x);
            }
            let mut frames = Vec::new();
            for t in 0..self.steps.get() {
                let frame = g.select(x, 1, t as isize)?;
                frames.push(g.apply(frame, &self.module)?);
            }
            stack_frames(g, &frames)
        })
        .map(Some)
    }

    delegate_module_state!();
}

/// Single-step LIF with explicit voltage. Reuse the IF spike and surrogate
/// kernels for the charged potential, keeping voltage edges visible to BPTT.
#[derive(Debug)]
pub(in crate::snn) struct LifStep {
    spike: SpikingLayer,
    config: NeuronConfig,
    tau: f64,
    decay_input: bool,
}

impl LifStep {
    pub(in crate::snn) fn new(tau: f64, decay_input: bool, config: NeuronConfig) -> Result<Self> {
        let spike = SpikingLayer::sequence(Neuron::integrate_and_fire(NeuronConfig {
            reset: Reset::Hard(0.),
            ..config
        })?);
        Ok(Self {
            spike,
            config,
            tau,
            decay_input,
        })
    }

    pub(in crate::snn) fn append<'a>(
        &'a self,
        g: &mut ForwardGraph<'a>,
        x: GraphValue,
        prior: Option<GraphValue>,
    ) -> Result<(GraphValue, GraphValue)> {
        let rest = self.config.reset.resting();
        let h = match prior {
            None => g.affine(x, if self.decay_input { 1. / self.tau } else { 1. }, rest)?,
            Some(v) => {
                let relative = if rest == 0. {
                    v
                } else {
                    g.affine(v, 1., -rest)?
                };
                if self.decay_input {
                    let delta = g.sub(x, relative)?;
                    let scaled = g.affine(delta, 1. / self.tau, 0.)?;
                    g.add(v, scaled)?
                } else {
                    let leak = g.affine(relative, 1. / self.tau, 0.)?;
                    let retained = g.sub(v, leak)?;
                    g.add(retained, x)?
                }
            }
        };
        let step = g.unsqueeze(h, 1)?;
        let output = g.apply(step, &self.spike)?;
        let spike = g.squeeze(output, Some(1))?;
        let gate = if self.config.detach_reset {
            g.detach(spike)?
        } else {
            spike
        };
        let voltage = match self.config.reset {
            Reset::Soft => {
                let reset = g.affine(gate, self.config.threshold, 0.)?;
                g.sub(h, reset)?
            }
            Reset::Hard(rest) => {
                let hold = g.affine(gate, -1., 1.)?;
                let v = g.mul(h, hold)?;
                if rest == 0. {
                    v
                } else {
                    let reset = g.affine(gate, rest, 0.)?;
                    g.add(v, reset)?
                }
            }
        };
        Ok((spike, voltage))
    }
}
