//! NIR 1.0 graph exchange. A frame shape excludes the batch and time axes.
use super::{DiscreteNeuron, Neuron, NeuronConfig, Reset, SpikingLayer, layer::SeqToAnn};
use crate::{
    DType, Error, Result, Tensor,
    func::FunctionalState,
    nn::{self, Module},
    random::Rng,
};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    io::Read,
    path::Path,
};

mod execution;
pub(crate) mod hdf5;
pub mod lava;
mod mapping;
mod sequential;
mod topology;
const MAX_NESTING: usize = 8;
fn invalid() -> Error {
    Error::Format(
        "invalid or unsupported NIR graph, HDF5 encoding, dimensions or discrete coefficients"
            .into(),
    )
}
fn elements(shape: &[usize]) -> Result<usize> {
    if shape.is_empty() || shape.len() > 16 {
        return Err(invalid());
    }
    shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .filter(|&n| n > 0 && n <= hdf5::MAX_BYTES / 8)
        .ok_or_else(invalid)
}

#[derive(Debug)]
pub enum NirNode {
    Input(Vec<usize>),
    Output(Vec<usize>),
    /// A nested NIR 1.0 graph. An edge refers to a node, so both
    /// interfaces of an embedded graph must have exactly one port.
    Graph(Box<NirGraph>),
    Linear(nn::Linear),
    /// Trainable per-feature scale.
    Scale(Tensor),
    /// Per-feature nonnegative integer delays in simulation steps.
    Delay {
        shape: Vec<usize>,
        steps: Vec<usize>,
    },
    SumPool2d {
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    },
    Conv(nn::ConvNd),
    Conv2d(nn::Conv2d),
    AvgPool2d {
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    },
    Flatten {
        start: isize,
        end: isize,
    },
    If(NeuronConfig),
    Lif {
        tau: f64,
        decay_input: bool,
        config: NeuronConfig,
    },
    CubaLif {
        current_decay: f64,
        voltage_decay: f64,
        config: NeuronConfig,
    },
}
impl From<NirGraph> for NirNode {
    fn from(graph: NirGraph) -> Self {
        Self::Graph(Box::new(graph))
    }
}
fn axes(start: isize, end: isize, rank: usize) -> Result<(usize, usize)> {
    let axis = |d: isize| {
        if d < 0 {
            (rank as isize + d) as usize
        } else {
            d as usize
        }
    };
    let (a, b) = (axis(start), axis(end));
    if a > b || b >= rank {
        return Err(invalid());
    }
    Ok((a, b))
}
fn spatial(
    shape: &[usize],
    kernel: &[usize],
    stride: &[usize],
    padding: &[usize],
    dilation: &[usize],
) -> Result<Vec<usize>> {
    let mut dims = shape.to_vec();
    for (i, n) in dims[1..].iter_mut().enumerate() {
        let extent = dilation[i]
            .checked_mul(kernel[i] - 1)
            .and_then(|a| a.checked_add(1))
            .ok_or_else(invalid)?;
        *n = padding[i]
            .checked_mul(2)
            .and_then(|a| n.checked_add(a))
            .and_then(|a| a.checked_sub(extent))
            .and_then(|a| a.checked_div(stride[i]))
            .and_then(|a| a.checked_add(1))
            .ok_or_else(invalid)?;
    }
    Ok(dims)
}
impl NirNode {
    fn module(&self) -> Option<&dyn Module> {
        match self {
            Self::Graph(graph) => Some(graph.as_ref()),
            Self::Linear(m) => Some(m),
            Self::Conv(m) => Some(m),
            Self::Conv2d(m) => Some(m),
            _ => None,
        }
    }
    fn cell(&self) -> Result<Option<Neuron>> {
        match *self {
            Self::If(cfg) => Neuron::integrate_and_fire(cfg).map(Some),
            Self::Lif {
                tau,
                decay_input,
                config,
            } => Neuron::lif(tau, decay_input, config).map(Some),
            _ => Ok(None),
        }
    }
    fn cuba(&self) -> Result<Option<DiscreteNeuron<2>>> {
        if let Self::CubaLif {
            current_decay,
            voltage_decay,
            config,
        } = *self
        {
            if current_decay >= 1. || voltage_decay >= 1. {
                return Err(invalid());
            }
            return Neuron::cuba_lif(current_decay, voltage_decay, config).map(Some);
        }
        Ok(None)
    }
    fn output_shape(&self, input: &[usize]) -> Result<Vec<usize>> {
        let mut shape = input.to_vec();
        match self {
            Self::Input(x) => shape = x.clone(),
            Self::Graph(child) => {
                if child.input_shape() != input {
                    return Err(Error::InvalidShape(
                        "NIR subgraph input shape mismatch".into(),
                    ));
                }
                shape = child.output_shape().to_vec();
            }
            Self::Output(x) => {
                if x != input {
                    return Err(invalid());
                }
            }
            Self::Scale(t) => {
                if t.shape() != input
                    || !matches!(t.dtype(), DType::F64 | DType::F32)
                    || !t.data().iter().all(|v| v.is_finite())
                {
                    return Err(invalid());
                }
            }
            Self::Delay { shape, steps } => {
                if shape != input
                    || steps.len() != elements(shape)?
                    || steps.iter().copied().max().unwrap_or(0) > hdf5::MAX_BYTES / 8 / steps.len()
                {
                    return Err(invalid());
                }
            }
            Self::Linear(m) => {
                if input != [m.in_features()] {
                    return Err(invalid());
                }
                shape[0] = m.out_features();
            }
            Self::Conv(m) => {
                let c = m.config();
                if c.groups != 1
                    || c.transposed
                    || !(1..=2).contains(&c.kernel_size.len())
                    || input.len() != 1 + c.kernel_size.len()
                    || input[0] != c.in_channels
                {
                    return Err(invalid());
                }
                shape = spatial(input, &c.kernel_size, &c.stride, &c.padding, &c.dilation)?;
                shape[0] = c.out_channels;
            }
            Self::Conv2d(m) => {
                let c = m.config();
                if c.groups != 1 || input.len() != 3 || input[0] != c.in_channels {
                    return Err(invalid());
                }
                shape = spatial(input, &c.kernel_size, &c.stride, &c.padding, &c.dilation)?;
                shape[0] = c.out_channels;
            }
            Self::SumPool2d {
                kernel,
                stride,
                padding,
            }
            | Self::AvgPool2d {
                kernel,
                stride,
                padding,
            } => {
                if input.len() != 3 || kernel.contains(&0) || stride.contains(&0) {
                    return Err(invalid());
                }
                nn::AvgPool2d::new(*kernel, *stride, *padding)?;
                shape = spatial(input, kernel, stride, padding, &[1; 2])?;
            }
            Self::Flatten { start, end } => {
                let (a, b) = axes(*start, *end, input.len())?;
                shape.splice(a..=b, [elements(&input[a..=b])?]);
            }
            Self::If(config) | Self::Lif { config, .. } | Self::CubaLif { config, .. } => {
                if !matches!(config.reset, Reset::Hard(_)) {
                    return Err(invalid());
                }
                self.cell()?;
                self.cuba()?;
            }
        }
        elements(&shape)?;
        Ok(shape)
    }
}

#[derive(Debug)]
struct Step {
    name: String,
    node: NirNode,
    from: Vec<usize>,
    delayed: Vec<usize>,
    remember: bool,
    shape: Vec<usize>,
    last: usize,
}
/// Membrane, synaptic and delay states keyed by node. A feedback source
/// additionally stores its most recent output frame as its last entry.
pub type NirState = BTreeMap<String, Vec<Tensor>>;
pub type NirPorts = BTreeMap<String, Tensor>;

/// Incoming edges sum. Use named ports for multiple inputs or outputs.
#[derive(Debug)]
pub struct NirGraph {
    steps: Vec<Step>,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    recurrent: bool,
    depth: usize,
    size: usize,
    dt: f64,
}
impl NirGraph {
    /// dt is in seconds. LIF time constants passed as Rust nodes are in steps.
    pub fn new(
        nodes: Vec<(String, NirNode)>,
        edges: Vec<(String, String)>,
        dt: f64,
    ) -> Result<Self> {
        Self::compile(nodes, edges, dt, false)
    }

    /// Cut DFS back edges at a one-step delay, starting at inputs in lexical order.
    /// Feed-forward paths, including all residual edges, retain zero latency.
    pub fn new_recurrent(
        nodes: Vec<(String, NirNode)>,
        edges: Vec<(String, String)>,
        dt: f64,
    ) -> Result<Self> {
        Self::compile(nodes, edges, dt, true)
    }

    pub fn is_recurrent(&self) -> bool {
        self.recurrent
            || self
                .steps
                .iter()
                .any(|step| matches!(&step.node,NirNode::Graph(child) if child.is_recurrent()))
    }

    /// Depth of the deepest embedded graph. A flat graph has depth zero.
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Node names qualified like parameter and streaming state keys.
    /// Includes the graph nodes as well as their named boundary ports.
    pub fn paths(&self) -> impl Iterator<Item = (String, &NirNode)> {
        let mut result = Vec::with_capacity(self.size);
        self.walk("", &mut result);
        result.into_iter()
    }
    fn walk<'a>(&'a self, prefix: &str, result: &mut Vec<(String, &'a NirNode)>) {
        for step in &self.steps {
            let path = format!("{prefix}{}", step.name);
            if let NirNode::Graph(child) = &step.node {
                let scope = format!("{path}.");
                result.push((path, &step.node));
                child.walk(&scope, result);
            } else {
                result.push((path, &step.node));
            }
        }
    }

    pub fn inputs(&self) -> impl Iterator<Item = (&str, &[usize])> {
        self.inputs
            .iter()
            .map(|&i| (self.steps[i].name.as_str(), self.steps[i].shape.as_slice()))
    }
    pub fn outputs(&self) -> impl Iterator<Item = (&str, &[usize])> {
        self.outputs
            .iter()
            .map(|&i| (self.steps[i].name.as_str(), self.steps[i].shape.as_slice()))
    }
    /// Feedback at this level. Embedded graphs retain their own feedback edges.
    pub fn feedback_edges(&self) -> impl Iterator<Item = (&str, &str)> {
        self.steps.iter().flat_map(move |s| {
            s.delayed
                .iter()
                .map(move |&i| (self.steps[i].name.as_str(), s.name.as_str()))
        })
    }
    pub fn dt(&self) -> f64 {
        self.dt
    }
    pub fn input_shape(&self) -> &[usize] {
        &self.steps[self.inputs[0]].shape
    }
    pub fn output_shape(&self) -> &[usize] {
        &self.steps[self.outputs[0]].shape
    }
    pub fn nodes(&self) -> impl Iterator<Item = (&str, &NirNode)> {
        self.steps.iter().map(|s| (s.name.as_str(), &s.node))
    }
    pub fn edges(&self) -> impl Iterator<Item = (&str, &str)> {
        self.steps.iter().flat_map(move |s| {
            s.from
                .iter()
                .chain(&s.delayed)
                .map(move |&i| (self.steps[i].name.as_str(), s.name.as_str()))
        })
    }
    pub fn load(path: impl AsRef<Path>, dt: f64) -> Result<Self> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)?
            .take((hdf5::MAX_BYTES + 1) as u64)
            .read_to_end(&mut bytes)?;
        Self::decode(&bytes, dt)
    }
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        std::fs::write(path, self.encode()?)?;
        Ok(())
    }
    /// Apply a batch-first sequence and return the states needed by the next chunk.
    pub fn forward_chunk(
        &self,
        x: &Tensor,
        initial: Option<&NirState>,
    ) -> Result<(Tensor, NirState)> {
        self.run(x, initial, None)
    }
    fn run(
        &self,
        x: &Tensor,
        initial: Option<&NirState>,
        parameters: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, NirState)> {
        if self.inputs.len() != 1 || self.outputs.len() != 1 {
            return Err(Error::InvalidArgument(
                "multi-port graph requires forward_named or forward_named_chunk".into(),
            ));
        }
        let mut out = None;
        let state = self.execute(std::slice::from_ref(x), initial, parameters, |_, y| {
            out = Some(y)
        })?;
        Ok((out.ok_or_else(invalid)?, state))
    }
}
impl Module for NirGraph {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.run(x, None, None)?.0)
    }
    fn forward_with_state(&self, x: &Tensor, state: &FunctionalState<'_>) -> Result<Tensor> {
        Ok(self.run(x, None, Some(state))?.0)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, p)| p)
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut params = Vec::new();
        for s in &self.steps {
            if let NirNode::Scale(scale) = &s.node {
                params.push((format!("{}.scale", s.name), scale.clone()));
            } else if let Some(m) = s.node.module() {
                params.extend(
                    m.named_parameters()
                        .into_iter()
                        .map(|(key, v)| (format!("{}.{key}", s.name), v)),
                );
            }
        }
        params
    }
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        self.steps
            .iter()
            .filter_map(|s| Some((s.name.clone(), s.node.module()?)))
            .collect()
    }
}
