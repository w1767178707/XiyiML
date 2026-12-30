//! Time-major conversion of transformer and custom evaluation graphs.
mod classifier;
mod hf;
pub mod qwen2;
pub use classifier::HfClassifier;
mod sta;
mod trace;
mod zip;

use super::{Stbif, StbifState, invalid, validate};
use crate::{Result, Tensor, nn::Module, no_grad};
pub use sta::{StaConfig, StaThreshold};
use std::{
    collections::HashSet,
    fmt,
    sync::atomic::{AtomicUsize, Ordering},
};
pub use trace::EncoderMasks;
pub use zip::{SpikeZipAttention, SpikeZipThreshold};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Signal {
    graph: usize,
    index: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageKind {
    Linear,
    Conv2d,
    LayerNorm,
    Gelu,
    Attention,
    Other,
}

type Operator<'a> = Box<dyn Fn(&[Tensor]) -> Result<Tensor> + 'a>;
struct Stage<'a> {
    name: String,
    kind: StageKind,
    sources: Vec<usize>,
    op: Operator<'a>,
    bias: Option<Tensor>,
    encode: Option<Encoder>,
    context: Option<zip::Context>,
}
enum Encoder {
    Sta { scale: Tensor, axis: usize },
    Zip(Stbif),
}

/// A deterministic DAG of frame operations. The last signal is the readout.
/// Its inputs are increments, masks and other constants belong to the graph.
pub struct TemporalGraph<'a> {
    id: usize,
    inputs: usize,
    stages: Vec<Stage<'a>>,
    tracked: Vec<Tensor>,
    calibrated: Vec<u64>,
    names: HashSet<String>,
    last_use: Vec<usize>,
    emitted: usize,
    bias_steps: Option<usize>,
    inference_only: bool,
}
impl fmt::Debug for TemporalGraph<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TemporalGraph")
            .field("inputs", &self.inputs)
            .field("stages", &self.stages.len())
            .field("encoders", &self.emitted)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Debug)]
struct Encoded {
    analog: Tensor,
    encoded: Tensor,
    residual: Option<Tensor>,
    quant: Option<StbifState>,
}

/// Stream history. Use `None` to begin an independent stream.
#[derive(Clone, Debug)]
pub struct TemporalState {
    graph: usize,
    versions: Vec<u64>,
    stages: usize,
    steps: usize,
    inputs: Vec<Tensor>,
    output: Tensor,
    history: Vec<Encoded>,
}
impl TemporalState {
    pub fn steps(&self) -> usize {
        self.steps
    }
    pub fn cumulative_output(&self) -> &Tensor {
        &self.output
    }
    pub fn detach(&self) -> Self {
        let mut state = self.clone();
        state.inputs.iter_mut().for_each(|t| *t = t.detach());
        state.output = state.output.detach();
        for s in &mut state.history {
            s.analog = s.analog.detach();
            s.encoded = s.encoded.detach();
            s.residual = s.residual.as_ref().map(Tensor::detach);
        }
        state
    }
}

fn next_id() -> usize {
    static ID: AtomicUsize = AtomicUsize::new(0);
    ID.fetch_add(1, Ordering::Relaxed)
}

fn check_eval(model: &dyn Module) -> Result<()> {
    if model.named_mode_states().iter().any(|(_, t)| *t) || model.temporal_memory().is_some() {
        return Err(invalid(
            "trace deterministic, stateless layers in evaluation mode",
        ));
    }
    Ok(())
}

impl<'a> TemporalGraph<'a> {
    pub fn new(inputs: usize) -> Result<Self> {
        if inputs == 0 || inputs > isize::MAX as usize / size_of::<Tensor>() {
            return Err(invalid("invalid temporal input count"));
        }
        Ok(Self {
            id: next_id(),
            inputs,
            stages: Vec::new(),
            tracked: Vec::new(),
            calibrated: Vec::new(),
            names: HashSet::new(),
            last_use: vec![0; inputs],
            emitted: 0,
            bias_steps: None,
            inference_only: false,
        })
    }
    pub fn input(&self, index: usize) -> Result<Signal> {
        if index >= self.inputs {
            return Err(invalid("temporal input index out of range"));
        }
        Ok(Signal {
            graph: self.id,
            index,
        })
    }
    pub fn stages(&self) -> impl Iterator<Item = (&str, StageKind)> {
        self.stages.iter().map(|s| (s.name.as_str(), s.kind))
    }
    /// Trace a pure function of cumulative inputs. Static constants can be captured by the closure.
    pub fn apply(
        &mut self,
        name: impl Into<String>,
        sources: &[Signal],
        kind: StageKind,
        op: impl Fn(&[Tensor]) -> Result<Tensor> + 'a,
    ) -> Result<Signal> {
        let index = self.last_use.len();
        let name = name.into();
        if self.emitted > 0
            || self.inference_only
            || name.is_empty()
            || sources
                .iter()
                .any(|v| v.graph != self.id || v.index >= index)
            || !self.names.insert(name.clone())
        {
            return Err(invalid(
                "sealed graph, invalid temporal sources or duplicate stage name",
            ));
        }
        for source in sources {
            self.last_use[source.index] = index;
        }
        self.last_use.push(0);
        self.stages.push(Stage {
            name,
            sources: sources.iter().map(|s| s.index).collect(),
            kind,
            op: Box::new(op),
            bias: None,
            encode: None,
            context: None,
        });
        Ok(Signal {
            graph: self.id,
            index,
        })
    }
    pub fn layer<M: Module + 'static>(
        &mut self,
        name: impl Into<String>,
        input: Signal,
        layer: &'a M,
    ) -> Result<Signal> {
        self.trace_layer(
            name.into(),
            input,
            super::graph::Layer::Direct(layer, layer),
        )
    }
    fn evaluate(
        &self,
        inputs: &[Tensor],
        mut observe: impl FnMut(usize, &Stage<'_>, Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        if inputs.len() != self.inputs || self.stages.is_empty() {
            return Err(invalid("invalid input count or empty temporal graph"));
        }
        let mut slots = Vec::with_capacity(self.last_use.len());
        slots.extend(inputs.iter().cloned().map(Some));
        let mut args = Vec::new();
        for (i, stage) in self.stages.iter().enumerate() {
            args.clear();
            for &src in &stage.sources {
                args.push(slots[src].as_ref().expect("live signal").clone());
            }
            for &src in &stage.sources {
                if self.last_use[src] == self.inputs + i {
                    slots[src] = None
                }
            }
            let y = (stage.op)(&args)?;
            let y = observe(i, stage, y)?;
            slots.push(
                (self.last_use[self.inputs + i] != 0 || i + 1 == self.stages.len()).then_some(y),
            );
        }
        slots
            .pop()
            .flatten()
            .ok_or_else(|| invalid("missing output"))
    }
    /// Execute the unencoded, single-frame graph.
    pub fn dense(&self, inputs: &[Tensor]) -> Result<Tensor> {
        self.evaluate(inputs, |_, _, y| Ok(y))
    }

    pub fn step(
        &self,
        frames: &[Tensor],
        previous: Option<&TemporalState>,
    ) -> Result<(Tensor, TemporalState)> {
        if self.inference_only {
            return no_grad(|| self.advance(frames, previous));
        }
        self.advance(frames, previous)
    }

    fn advance(
        &self,
        frames: &[Tensor],
        previous: Option<&TemporalState>,
    ) -> Result<(Tensor, TemporalState)> {
        let versions = self.tracked.iter().map(Tensor::version).collect::<Vec<_>>();
        if (self.inference_only && versions != self.calibrated)
            || previous.is_some_and(|s| s.versions != versions)
        {
            return Err(invalid(
                "source tensors changed during conversion or streaming",
            ));
        }
        if frames.len() != self.inputs
            || previous.is_some_and(|s| {
                s.graph != self.id
                    || s.stages != self.stages.len()
                    || s.history.len() != self.emitted
            })
        {
            return Err(invalid("wrong stream state or input count"));
        }
        let steps = previous
            .map_or(0, TemporalState::steps)
            .checked_add(1)
            .ok_or_else(|| invalid("too many frames"))?;
        let mut inputs = Vec::with_capacity(self.inputs);
        for (i, frame) in frames.iter().enumerate() {
            validate(frame)?;
            inputs.push(if let Some(s) = previous {
                strict(frame, &s.inputs[i])?;
                let v = s.inputs[i].add(frame)?;
                validate(&v)?;
                v
            } else {
                frame.copy()
            })
        }
        let mut history = Vec::with_capacity(self.emitted);
        let output = self.evaluate(&inputs, |_, stage, mut y| {
            if let Some(total) = self.bias_steps
                && steps < total
                && let Some(bias) = &stage.bias
            {
                y = y.sub(&bias.scale((total - steps) as f64 / total as f64)?)?;
            }
            let Some(enc) = &stage.encode else {
                return Ok(y);
            };
            let prior = previous.map(|s| &s.history[history.len()]);
            validate(&y)?;
            let dx = if let Some(op) = &stage.context {
                op.increment(&history, previous)?
            } else {
                delta(&y, prior.map(|p| &p.analog))?
            };
            let (encoded, residual, quant) = match enc {
                Encoder::Sta { scale, axis } => {
                    let (z, rem) =
                        sta::spikes(&dx, scale, *axis, prior.and_then(|p| p.residual.as_ref()))?;
                    (
                        if let Some(p) = prior {
                            p.encoded.add(&z)?
                        } else {
                            z
                        },
                        Some(rem),
                        None,
                    )
                }
                Encoder::Zip(q) => {
                    let (_, next) =
                        q.single_step_with_state(&dx, prior.and_then(|p| p.quant.as_ref()))?;
                    (
                        next.acc_q
                            .scale(q.amplitude(dx.dtype()))?
                            .to_dtype(dx.dtype())?,
                        None,
                        Some(next),
                    )
                }
            };
            history.push(Encoded {
                analog: y,
                encoded: encoded.clone(),
                residual,
                quant,
            });
            Ok(encoded)
        })?;
        validate(&output)?;
        let inc = delta(&output, previous.map(|p| &p.output))?;
        validate(&inc)?;
        Ok((
            inc,
            TemporalState {
                graph: self.id,
                versions,
                stages: self.stages.len(),
                steps,
                inputs,
                output,
                history,
            },
        ))
    }

    /// Execute one or more time-major sequences of equal duration. State can cross chunks.
    pub fn run(
        &self,
        sequences: &[Tensor],
        previous: Option<&TemporalState>,
    ) -> Result<(Tensor, TemporalState)> {
        let t = sequences
            .first()
            .and_then(|x| x.shape().first().copied())
            .unwrap_or(0);
        if sequences.len() != self.inputs
            || t == 0
            || sequences
                .iter()
                .any(|x| x.ndim() < 2 || x.shape()[0] != t || x.numel() == 0)
        {
            return Err(invalid("expected matching nonempty [T,...] sequences"));
        }
        let mut state = previous.cloned();
        let mut out = Vec::with_capacity(t);
        let mut frames = Vec::with_capacity(self.inputs);
        for i in 0..t {
            frames.clear();
            for x in sequences {
                frames.push(x.select(0, i as isize)?)
            }
            let (y, s) = self.step(&frames, state.as_ref())?;
            out.push(y);
            state = Some(s);
        }
        Ok((Tensor::stack(&out, 0)?, state.expect("nonempty sequence")))
    }
}

fn strict(a: &Tensor, b: &Tensor) -> Result<()> {
    if a.shape() != b.shape() || a.dtype() != b.dtype() {
        return Err(invalid("stream shape or dtype changed"));
    }
    Ok(())
}
fn delta(t: &Tensor, previous: Option<&Tensor>) -> Result<Tensor> {
    if let Some(p) = previous {
        strict(t, p)?;
        t.sub(p)
    } else {
        Ok(t.clone())
    }
}
