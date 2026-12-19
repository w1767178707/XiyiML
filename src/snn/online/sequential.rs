use super::{OnlineLif, OnlineLifState, OnlineState, SpikeTrace, finite, invalid, ottt};
use crate::{
    DType, Result, Tensor,
    func::FunctionalState,
    nn::{self, Module},
    no_grad,
    optim::Optimizer,
    random::RngState,
};

#[derive(Debug, Clone)]
pub struct OtttState {
    pub cells: Vec<OnlineLifState>,
    pub dropout_masks: Vec<Tensor>,
}
impl OnlineState for OtttState {
    fn truncated(&self) -> Result<Self> {
        Ok(Self {
            cells: self
                .cells
                .iter()
                .map(OnlineState::truncated)
                .collect::<Result<_>>()?,
            dropout_masks: self.dropout_masks.iter().map(Tensor::detach).collect(),
        })
    }
}

#[derive(Debug, Clone)]
pub struct OtttOutput {
    pub output: Tensor,
    pub trace: Option<Tensor>,
}

impl Module for OnlineLif {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.sequence.cell().single_step_with_state(x, None)?.0)
    }
    fn forward_with_state(&self, x: &Tensor, _: &FunctionalState<'_>) -> Result<Tensor> {
        self.forward(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

/// Direct OnlineLif children use explicit temporal state. A trainable layer
/// consumes a trace and parameter-free transforms map both signals.
#[derive(Debug, Default)]
pub struct OtttSequential {
    layers: nn::Sequential,
}
impl From<nn::Sequential> for OtttSequential {
    fn from(layers: nn::Sequential) -> Self {
        Self { layers }
    }
}
impl OtttSequential {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn layers(&self) -> &nn::Sequential {
        &self.layers
    }
    #[allow(clippy::should_implement_trait)]
    pub fn add(mut self, layer: impl Module + 'static) -> Self {
        self.layers.push(layer);
        self
    }
    pub fn add_named(
        mut self,
        name: impl Into<String>,
        layer: impl Module + 'static,
    ) -> Result<Self> {
        self.layers.push_named(name, layer)?;
        Ok(self)
    }
    pub fn single_step_with_state(
        &self,
        x: &Tensor,
        prior: Option<&OtttState>,
    ) -> Result<(OtttOutput, OtttState)> {
        self.run(x, prior, None)
    }
    fn run(
        &self,
        x: &Tensor,
        prior: Option<&OtttState>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<(OtttOutput, OtttState)> {
        let count = (0..self.layers.len())
            .filter(|&i| self.layers.get_as::<OnlineLif>(i).is_some())
            .count();
        if x.numel() == 0
            || !x.dtype().is_floating()
            || prior.is_some_and(|p| p.cells.len() != count)
        {
            return Err(invalid(
                "expected nonempty floating input and matching online cell states",
            ));
        }
        let mut cells = Vec::with_capacity(count);
        let mut dropout_masks = Vec::new();
        let mut output = x.clone();
        let mut trace = None;
        for (i, (name, module)) in self.layers.iter_named().enumerate() {
            if let Some(cell) = self.layers.get_as::<OnlineLif>(i) {
                let previous = prior.map(|p| &p.cells[cells.len()]);
                if self.is_training() {
                    let (pair, next) = cell.step(&output, previous)?;
                    output = pair.spike;
                    trace = cell.track.then_some(pair.trace);
                    cells.push(next);
                } else {
                    let frozen = previous.and_then(|p| p.trace.as_ref());
                    if frozen.is_some_and(|t| {
                        !cell.track || t.shape() != output.shape() || t.dtype() != output.dtype()
                    }) {
                        return Err(invalid("invalid frozen OTTT trace"));
                    }
                    let (spike, voltage) = no_grad(|| {
                        cell.sequence
                            .cell()
                            .single_step_with_state(&output, previous.map(|p| &p.voltage))
                    })?;
                    finite(&voltage)?;
                    output = spike;
                    trace = None;
                    cells.push(OnlineLifState {
                        voltage: voltage.detach(),
                        trace: frozen.map(OnlineState::truncated).transpose()?,
                    });
                }
                continue;
            }
            if self
                .layers
                .get_as::<super::super::layer::Dropout>(i)
                .is_some()
            {
                if !module.is_training() {
                    continue;
                }
                let mask = match prior.and_then(|p| p.dropout_masks.get(dropout_masks.len())) {
                    Some(m) if m.shape() == output.shape() && m.dtype() == output.dtype() => {
                        m.detach()
                    }
                    Some(_) => return Err(invalid("incompatible online dropout mask")),
                    None => {
                        let ones = output.ones_like()?.unsqueeze(1)?;
                        let mask = match state {
                            Some(s) => module.forward_with_state(&ones, &s.child(name))?,
                            None => module.forward(&ones)?,
                        };
                        mask.squeeze(Some(1))?.detach()
                    }
                };
                output = output.mul(&mask)?;
                trace = trace.map(|t: Tensor| t.mul(&mask)).transpose()?;
                dropout_masks.push(mask);
                continue;
            }
            let apply = |x: &Tensor| match state {
                Some(s) => module.forward_with_state(x, &s.child(name)),
                None => module.forward(x),
            };
            if let Some(history) = trace.take() {
                let pair = SpikeTrace {
                    spike: output,
                    trace: history,
                };
                if module.parameters().is_empty() {
                    let pair = pair.map_with(apply)?;
                    output = pair.spike;
                    trace = Some(pair.trace);
                } else {
                    output = pair.project_with(apply)?;
                }
            } else {
                output = apply(&output)?;
            }
        }
        Ok((
            OtttOutput { output, trace },
            OtttState {
                cells,
                dropout_masks,
            },
        ))
    }
    /// Time-major sequence. Only the voltage and detached trace cross frame boundaries.
    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        prior: Option<&OtttState>,
    ) -> Result<(Tensor, OtttState)> {
        self.sequence(x, prior, None, 0)
    }
    fn sequence(
        &self,
        x: &Tensor,
        prior: Option<&OtttState>,
        state: Option<&FunctionalState<'_>>,
        axis: usize,
    ) -> Result<(Tensor, OtttState)> {
        let dims = x.shape();
        if dims.len() < 2 || dims.contains(&0) {
            return Err(invalid("expected nonempty batch and time axes"));
        }
        let mut carry = prior.cloned();
        let outputs = super::super::functional::map_frames(x, axis, false, |frame| {
            let (out, next) = self.run(frame, carry.as_ref(), state)?;
            carry = Some(next);
            Ok(out.output)
        })?;
        Ok((
            outputs,
            carry.ok_or_else(|| invalid("missing online state"))?,
        ))
    }
    /// Train on batch-first sequences. Update after each frame when online is true.
    pub fn train_batch(
        &self,
        optimizer: &mut dyn Optimizer,
        x: &Tensor,
        target: &Tensor,
        state: &mut Option<OtttState>,
        online: bool,
        mut loss: impl FnMut(&Tensor, &Tensor) -> Result<Tensor>,
    ) -> Result<(f64, Tensor)> {
        if !self.is_training()
            || x.ndim() < 2
            || target.ndim() < 2
            || x.shape()[..2] != target.shape()[..2]
        {
            return Err(invalid(
                "OTTT requires training mode and matching batch and time axes",
            ));
        }
        let (total, out) = ottt(
            optimizer,
            &x.transpose(0, 1)?,
            &target.transpose(0, 1)?,
            state,
            online,
            |input, labels, prior| {
                let (y, next) = self.single_step_with_state(input, prior)?;
                Ok((loss(&y.output, labels)?, y.output, next))
            },
        )?;
        Ok((total, out.transpose(0, 1)?))
    }
}

impl Module for OtttSequential {
    fn forward_graph(&self) -> Result<Option<nn::ForwardGraph<'_>>> {
        self.evaluation_graph()
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.sequence(x, None, None, 1)?.0)
    }
    fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        Ok(self.sequence(x, None, Some(s), 1)?.0)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.layers.parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.layers.named_parameters()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.layers.named_buffers()
    }
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        self.layers.named_children()
    }
    fn named_mode_states(&self) -> Vec<(String, bool)> {
        self.layers.named_mode_states()
    }
    fn load_mode_states(&mut self, s: &[(String, bool)]) -> Result<()> {
        self.layers.load_mode_states(s)
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.layers.rng_states()
    }
    fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        self.layers.load_rng_states(s)
    }
    fn validate_initialized(&self) -> Result<()> {
        self.layers.validate_initialized()
    }
    fn apply_dtype_preference(&self, d: DType) -> Result<()> {
        self.layers.apply_dtype_preference(d)
    }
    fn train(&mut self) {
        self.layers.train()
    }
    fn eval(&mut self) {
        self.layers.eval()
    }
    fn is_training(&self) -> bool {
        self.layers.is_training()
    }
}
