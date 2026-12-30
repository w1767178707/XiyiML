//! Runtime sequence exchange. Files store an ordinary graph per stage, never a
//! list of unrolled operations indexed by a requested sequence length.
use super::{
    GraphArchive, KEY, MAX_RANK, MAX_SLOTS, SafeTensors, dim, flag, invalid, number, safetensors,
};
use crate::{DType, Result, Tensor, nn::ForwardGraph};
use std::{collections::BTreeMap, path::Path};

#[derive(Debug)]
enum Axis {
    Any,
    Symbol(usize),
    Fixed(usize),
}
fn axes(fields: &[&str]) -> Result<Vec<Axis>> {
    if fields.len() > MAX_RANK {
        return Err(invalid("too many dimensions"));
    }
    fields
        .iter()
        .map(|&s| {
            Ok(if s == "?" {
                Axis::Any
            } else if let Some(i) = s.strip_prefix('$') {
                Axis::Symbol(super::slot(i, MAX_SLOTS)?)
            } else {
                Axis::Fixed(number(s)?)
            })
        })
        .collect()
}

#[derive(Debug)]
enum Input {
    Count,
    Condition,
    Data(Vec<Axis>),
}
#[derive(Debug, Clone, Copy)]
enum Steps {
    Scan,
    While,
    Argument(usize),
    Index,
    Fixed(usize),
}
#[derive(Debug, Clone, Copy)]
enum Test {
    Always,
    Never,
    Positive,
    Compare(fn(i64, i64) -> bool, i64),
}
impl Test {
    // The predicate is sampled after executing the body at zero-based i.
    // A comparison against n can first fail only at 0, n or n+1.
    fn bound(self) -> Option<usize> {
        match self {
            Self::Never => Some(1),
            Self::Compare(c, n) => [Some(0), Some(n), n.checked_add(1)]
                .into_iter()
                .flatten()
                .find(|&i| i >= 0 && !c(i, n))
                .and_then(|i| usize::try_from(i).ok()?.checked_add(1)),
            _ => None,
        }
    }

    fn parse(op: &str) -> Result<Self> {
        Ok(match op {
            "always" => Self::Always,
            "never" => Self::Never,
            "positive" => Self::Positive,
            _ => {
                let (op, n) = op
                    .split_once('=')
                    .ok_or_else(|| invalid("invalid loop test"))?;
                let cmp: fn(i64, i64) -> bool = match op {
                    "Less" => |a, b| a < b,
                    "LessOrEqual" => |a, b| a <= b,
                    "Greater" => |a, b| a > b,
                    "GreaterOrEqual" => |a, b| a >= b,
                    "Equal" => |a, b| a == b,
                    _ => return Err(invalid("unknown comparison")),
                };
                Self::Compare(cmp, number(n)?)
            }
        })
    }
}

/// A reusable ONNX Loop or Scan, including chained or nested recurrent bodies.
/// Each elementary stage is decoded once as an ordinary [GraphArchive].
#[derive(Debug)]
pub struct SequenceArchive {
    programs: Vec<GraphArchive>,
    plan: Plan,
    dtype: DType,
    inputs: Vec<Input>,
    limit: Option<usize>,
    budget: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
enum Initial {
    // The last prefix result is a scalar floating comparison mask.
    Predicate,
    Argument(usize),
    Fixed(bool),
}

#[derive(Debug)]
struct Plan {
    before: usize,
    step: Stage,
    after: Stage,
    states: usize,
    steps: Steps,
    initial: Initial,
    test: Test,
    streams: Vec<(usize, bool)>,
    history: Vec<(usize, bool, Vec<Axis>)>,
}

#[derive(Debug)]
enum Stage {
    Graph(usize),
    Nested(Box<Plan>),
}

impl Plan {
    // A fixed inner program may itself contain fixed subprograms. A direct
    // dependency on the current iteration needs a device counter instead.
    fn recordable(&self) -> bool {
        let fixed = |s: &Stage| match s {
            Stage::Graph(_) => true,
            Stage::Nested(p) => !matches!(p.steps, Steps::Index) && p.recordable(),
        };
        !matches!(self.initial, Initial::Predicate)
            && !matches!(self.test, Test::Positive)
            && !matches!(self.steps, Steps::While)
            && fixed(&self.step)
            && fixed(&self.after)
            && (!matches!(self.steps, Steps::Index)
                || (self.history.is_empty()
                    && matches!(self.step, Stage::Graph(_))
                    && matches!(self.after, Stage::Graph(_))))
    }

    // Variable inner history would change the output shape between replays.
    fn predicated_child(&self) -> bool {
        (matches!(self.test, Test::Positive)
            || matches!(
                (self.initial, self.test),
                (Initial::Predicate, Test::Always)
            ))
            && matches!(
                self.steps,
                Steps::While | Steps::Argument(_) | Steps::Fixed(_) | Steps::Index
            )
            && self.history.is_empty()
            && matches!(self.step, Stage::Graph(_))
            && matches!(self.after, Stage::Graph(_))
    }

    fn active(&self, controls: &[usize]) -> bool {
        match self.initial {
            // The prefix may still disable this invocation at run time.
            Initial::Predicate => true,
            Initial::Fixed(v) => v,
            Initial::Argument(i) => controls[i] != 0,
        }
    }
}

impl Stage {
    fn first(&self) -> usize {
        match self {
            Self::Graph(i) => *i,
            Self::Nested(plan) => plan.before,
        }
    }
    fn last(&self) -> usize {
        match self {
            Self::Graph(i) => *i,
            Self::Nested(plan) => plan.after.last(),
        }
    }
}

/// One recurrent body with its control inputs resolved.
/// Stream axes and history entries use (axis, reverse), with history rank
/// referring to the value *before* inserting the sequence dimension.
#[derive(Debug)]
pub struct SequenceBlock<'a, T> {
    /// For a nested body, the ordinal of the first graph in the body.
    pub stage: usize,
    pub states: &'a [T],
    pub captures: &'a [T],
    pub streams: &'a [T],
    pub stream_axes: &'a [(usize, bool)],
    pub history: &'a [(usize, bool, usize)],
    /// Maximum iterations, already clamped by remaining budgets.
    pub steps: usize,
    /// The last output after states and histories is a scalar exit test.
    /// Continue only if strictly positive.
    pub predicate: bool,
    /// Reaching the bound with a live predicate must return an error.
    pub check_limit: bool,
}

/// A guarded or indexed inner Loop without a history. The parent's stage is
/// its prefix, yielding recurrent states followed by immutable captures.
#[derive(Debug, Clone, Copy)]
pub struct SequenceChild {
    /// Index of the child body, yielding next states and optionally a scalar predicate.
    pub stage: usize,
    /// Index of the suffix consuming final states followed by captures.
    pub after: usize,
    pub states: usize,
    /// Per-invocation bound. Zero bypasses only the recurrent body.
    pub steps: usize,
    /// A true predicate at the bound signals an exhausted safety limit.
    pub check_limit: bool,
}

// Sum min(i, cap) over the executed outer iterations, starting at zero.
// Compute in u128 so the triangular number cannot overflow a machine word.
fn indexed_work(outer: usize, cap: usize) -> u128 {
    let k = cap.min(outer.saturating_sub(1)) as u128;
    k * outer as u128 - k * (k + 1) / 2
}

impl SequenceChild {
    /// Actual work of an index-controlled child after the parent exits.
    pub fn indexed_steps(self, outer: usize) -> Result<usize> {
        indexed_work(outer, self.steps)
            .try_into()
            .map_err(|_| invalid("indexed step count overflow"))
    }
}

/// Completed iterations and final state tensors followed by stacked histories.
#[derive(Debug)]
pub struct SequenceResult<T> {
    pub steps: usize,
    pub values: Vec<T>,
}

/// Device implementation of a sequence's ordinary graph stages.
/// Bind [SequenceArchive::all_stages] once in order. Intermediate states and
/// histories can remain on the device. A backend can override [Self::run_block]
/// to perform the recurrent steps and exit tests on the device as well.
pub trait SequenceBackend {
    type Value: Clone;
    /// Number of bound graphs, in depth-first order. Three for a single loop.
    fn stage_count(&self) -> usize {
        3
    }
    fn upload(&self, tensor: &Tensor) -> Result<Self::Value>;
    fn evaluate(&self, stage: usize, inputs: &[&Self::Value]) -> Result<Vec<Self::Value>>;
    fn shape(value: &Self::Value) -> &[usize];
    fn select(value: &Self::Value, axis: usize, index: usize) -> Result<Self::Value>;
    fn stack(values: &[Self::Value], axis: usize) -> Result<Self::Value>;
    fn positive(value: &Self::Value) -> Result<bool>;
    /// Return None before any externally visible change to use the portable
    /// step-by-step implementation. Never silently truncate a live loop.
    fn run_block(
        &self,
        _block: SequenceBlock<'_, Self::Value>,
    ) -> Result<Option<SequenceResult<Self::Value>>> {
        Ok(None)
    }
    /// Record a deterministic parent loop once. The callback builds one
    /// child execution from resident inputs, optionally including the current
    /// parent index. Its second result counts child steps across all replays.
    /// Decline before submitting if this backend cannot record nested work.
    fn run_nested(
        &self,
        _parent: SequenceBlock<'_, Self::Value>,
        _indexed: bool,
        _record: impl FnOnce(&[&Self::Value], Option<&Self::Value>) -> Result<(Vec<Self::Value>, usize)>,
    ) -> Result<Option<SequenceResult<Self::Value>>>
    where
        Self: Sized,
    {
        Ok(None)
    }
    /// A data-dependent parent can be recorded in multiple guarded batches.
    /// The deterministic child reports work per parent iteration. Charge only
    /// iterations that actually ran, including partial final batches.
    fn run_guarded_nested(
        &self,
        _parent: SequenceBlock<'_, Self::Value>,
        _budget: Option<usize>,
        _record: impl FnMut(&[&Self::Value]) -> Result<(Vec<Self::Value>, usize)>,
    ) -> Result<Option<SequenceResult<Self::Value>>>
    where
        Self: Sized,
    {
        Ok(None)
    }
    /// Replay fixed or guarded parent steps with a data-dependent inner
    /// loop. Return the parent result and the total executed child steps.
    fn run_predicated_child(
        &self,
        _parent: SequenceBlock<'_, Self::Value>,
        _child: SequenceChild,
    ) -> Result<Option<(SequenceResult<Self::Value>, usize)>> {
        Ok(None)
    }
    /// A scalar after the child prefix's states and captures enables each
    /// invocation independently. The child may also emit an exit predicate
    /// after its states. Count only iterations actually executed.
    fn run_conditional_child(
        &self,
        _parent: SequenceBlock<'_, Self::Value>,
        _child: SequenceChild,
        _indexed: bool,
    ) -> Result<Option<(SequenceResult<Self::Value>, usize)>> {
        Ok(None)
    }
    /// The inner Loop has an exit predicate and is also bounded by the
    /// parent's absolute zero-based index. Charge only executed iterations.
    fn run_predicated_indexed(
        &self,
        _parent: SequenceBlock<'_, Self::Value>,
        _child: SequenceChild,
    ) -> Result<Option<(SequenceResult<Self::Value>, usize)>> {
        Ok(None)
    }
    /// Run a data-dependent parent with an index-controlled child. The
    /// child has no data predicate. Its trip count is min(i, child.steps)
    /// for the absolute parent index i, even across guarded batches.
    fn run_guarded_indexed(
        &self,
        _parent: SequenceBlock<'_, Self::Value>,
        _child: SequenceChild,
    ) -> Result<Option<SequenceResult<Self::Value>>> {
        Ok(None)
    }
    /// Record a child whose trip count is min(parent_index, maximum). The
    /// parent can start at zero. Preserve all initial states in that case.
    fn run_indexed(
        &self,
        _stage: usize,
        _state: &[Self::Value],
        _captures: &[Self::Value],
        _index: &Self::Value,
        _maximum: usize,
    ) -> Result<Vec<Self::Value>> {
        Err(invalid(
            "device loop index is not supported by this backend",
        ))
    }
    /// Called for each iteration scheduled by the portable implementation.
    fn host_step(&self) -> Result<()> {
        Ok(())
    }
}

struct Cpu<'a>(Vec<(ForwardGraph<'a>, Vec<usize>)>);
impl SequenceBackend for Cpu<'_> {
    type Value = Tensor;
    fn stage_count(&self) -> usize {
        self.0.len()
    }
    fn upload(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.clone())
    }
    fn evaluate(&self, stage: usize, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
        let (graph, counts) = &self.0[stage];
        graph.run_multi(inputs, counts)
    }
    fn shape(x: &Tensor) -> &[usize] {
        x.shape_ref()
    }
    fn select(x: &Tensor, axis: usize, i: usize) -> Result<Tensor> {
        x.select(axis as isize, i as isize)
    }
    fn stack(values: &[Tensor], axis: usize) -> Result<Tensor> {
        Tensor::stack(values, axis)
    }
    fn positive(x: &Tensor) -> Result<bool> {
        Ok(x.item()? > 0.)
    }
}

// Sections are consumed in preorder. A nested stage is always a finite
// subtree, never a reference to another stage or to its caller.
struct Decoder<'a> {
    sections: std::str::Split<'a, &'static str>,
    archive: SafeTensors,
    programs: Vec<GraphArchive>,
    inputs: Vec<Input>,
    used: Vec<bool>,
    dtype: DType,
    nested: bool,
}

impl Decoder<'_> {
    fn graph(&mut self, prefix: &str, text: &str) -> Result<usize> {
        let mut part = SafeTensors::default();
        part.metadata.insert(KEY.into(), text.to_owned());
        self.archive.tensors.retain(|k, v| {
            if let Some(name) = k.strip_prefix(prefix) {
                part.tensors.insert(name.into(), v.clone());
                false
            } else {
                true
            }
        });
        let index = self.programs.len();
        self.programs.push(GraphArchive::decode(part)?);
        Ok(index)
    }

    fn child(&mut self, prefix: &str, depth: usize, outer_loop: bool) -> Result<Stage> {
        let text = self
            .sections
            .next()
            .ok_or_else(|| invalid("missing sequence stage"))?;
        if self.nested && text.starts_with("xiyi-seq-v2 ") {
            Ok(Stage::Nested(Box::new(
                self.plan(text, prefix, depth, outer_loop)?,
            )))
        } else {
            Ok(Stage::Graph(self.graph(prefix, text)?))
        }
    }

    fn control(&mut self, token: &str, is_count: bool) -> Result<Option<usize>> {
        let valid = |arg: &Input| {
            matches!(
                (arg, is_count),
                (Input::Count, true) | (Input::Condition, false)
            )
        };
        let index = if self.nested && token.starts_with('@') {
            super::slot(&token[1..], self.inputs.len())?
        } else if !self.nested && token == "*" {
            self.inputs
                .iter()
                .position(valid)
                .ok_or_else(|| invalid("missing scalar input"))?
        } else {
            return Ok(None);
        };
        if !valid(&self.inputs[index]) {
            return Err(invalid("invalid control type"));
        }
        self.used[index] = true;
        Ok(Some(index))
    }

    fn plan(&mut self, spec: &str, prefix: &str, depth: usize, outer_loop: bool) -> Result<Plan> {
        if depth > 16 {
            return Err(invalid("sequence nesting exceeds limit"));
        }
        let mut lines = spec.lines();
        let fields = lines
            .next()
            .unwrap_or_default()
            .split_ascii_whitespace()
            .collect::<Vec<_>>();
        let [version, ty, n, count, active, condition] = fields.as_slice() else {
            return Err(invalid("invalid sequence header"));
        };
        if depth == 0 {
            self.nested = match *version {
                "xiyi-seq-v2" => true,
                "xiyi-seq-v1" => false,
                _ => return Err(invalid("expected runtime sequence")),
            };
        }
        let dtype = match *ty {
            "f32" => DType::F32,
            "f64" => DType::F64,
            _ => return Err(invalid("invalid sequence dtype")),
        };
        if depth == 0 {
            self.dtype = dtype;
            if self.archive.tensors.values().any(|x| x.dtype() != dtype) {
                return Err(invalid("incorrect sequence weight dtype"));
            }
        } else if dtype != self.dtype || *version != "xiyi-seq-v2" {
            return Err(invalid("inconsistent sequence types"));
        }
        let states = super::slot(n, MAX_SLOTS)?;
        let test = Test::parse(condition)?;
        let mut streams = vec![];
        let mut history = vec![];
        for line in lines {
            let parts = line.split_ascii_whitespace().collect::<Vec<_>>();
            match parts.as_slice() {
                ["input", spec @ ..] if depth == 0 => self.inputs.push(Input::Data(axes(spec)?)),
                ["count"] if depth == 0 => self.inputs.push(Input::Count),
                ["bool"] if depth == 0 => self.inputs.push(Input::Condition),
                ["stream", axis, reverse] => streams.push((dim(axis)?, flag(reverse)?)),
                ["history", axis, reverse, spec @ ..]
                    if spec.len() < MAX_RANK && dim(axis)? <= spec.len() =>
                {
                    history.push((dim(axis)?, flag(reverse)?, axes(spec)?));
                }
                _ => return Err(invalid("malformed sequence input or history")),
            }
            if self.inputs.len() + streams.len() + history.len() > MAX_SLOTS {
                return Err(invalid("too many sequence ports"));
            }
        }
        if depth == 0 {
            self.used = self
                .inputs
                .iter()
                .map(|x| matches!(x, Input::Data(_)))
                .collect();
        }
        let steps = match self.control(count, true)? {
            Some(i) => Steps::Argument(i),
            None => match *count {
                "scan" => Steps::Scan,
                "while" => Steps::While,
                "index" if outer_loop => Steps::Index,
                n => Steps::Fixed(trips(number(n)?)?),
            },
        };
        let initial = match self.control(active, false)? {
            Some(i) => Initial::Argument(i),
            None if *active == "predicate" => Initial::Predicate,
            None => Initial::Fixed(flag(active)?),
        };
        let scan = matches!(steps, Steps::Scan);
        if scan == streams.is_empty()
            || (scan && (!matches!(initial, Initial::Fixed(true)) || !matches!(test, Test::Always)))
            || (!scan && history.iter().any(|(axis, back, _)| *axis != 0 || *back))
            || states + streams.len() == 0
            || states + history.len() == 0
        {
            return Err(invalid("invalid sequence controls"));
        }
        let text = self
            .sections
            .next()
            .ok_or_else(|| invalid("missing sequence prefix"))?;
        let before = self.graph(&format!("{prefix}before."), text)?;
        let step = self.child(&format!("{prefix}step."), depth + 1, !scan)?;
        let after = self.child(&format!("{prefix}after."), depth + 1, outer_loop)?;
        let n = self.programs[before]
            .outputs
            .len()
            .checked_sub(usize::from(matches!(initial, Initial::Predicate)))
            .ok_or_else(|| invalid("missing initial predicate"))?;
        if n < states + streams.len()
            || self.programs[step.first()].inputs != n
            || self.programs[step.last()].outputs.len()
                != states + history.len() + usize::from(matches!(test, Test::Positive))
            || self.programs[after.first()].inputs != n + history.len() - streams.len()
        {
            return Err(invalid("inconsistent sequence stage arity"));
        }
        Ok(Plan {
            before,
            step,
            after,
            states,
            steps,
            initial,
            test,
            streams,
            history,
        })
    }
}

struct Execution<'a, B: SequenceBackend> {
    model: &'a SequenceArchive,
    backend: &'a B,
    controls: Vec<usize>,
    budget: Option<usize>,
}

impl SequenceArchive {
    /// Read a runtime sequence created by tools/xiyi_onnx.py with --sequence.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let mut archive = safetensors::load(path)?;
        let program = archive
            .metadata
            .remove(KEY)
            .ok_or_else(|| invalid("missing sequence metadata"))?;
        if !program.is_ascii() {
            return Err(invalid("expected an ASCII sequence"));
        }
        let mut parts = program.split("\n---\n");
        let spec = parts.next().unwrap();
        let mut decoder = Decoder {
            sections: parts,
            archive,
            programs: vec![],
            inputs: vec![],
            used: vec![],
            dtype: DType::F32,
            nested: false,
        };
        let plan = decoder.plan(spec, "", 0, false)?;
        if decoder.sections.next().is_some()
            || !decoder.archive.tensors.is_empty()
            || decoder.used.contains(&false)
            || decoder.programs[0].inputs
                != decoder
                    .inputs
                    .iter()
                    .filter(|v| matches!(v, Input::Data(_)))
                    .count()
        {
            return Err(invalid("invalid sequence inputs, weights or stages"));
        }
        Ok(Self {
            programs: decoder.programs,
            inputs: decoder.inputs,
            dtype: decoder.dtype,
            plan,
            limit: None,
            budget: None,
        })
    }

    /// Guard execution without truncating a live sequence. Required for Loop
    /// without an ONNX trip count. Also useful for limiting untrusted inputs.
    pub fn with_max_steps(mut self, n: usize) -> Self {
        self.limit = Some(n);
        self
    }

    /// Additionally bound the total number of iterations across all loops.
    pub fn with_step_budget(mut self, n: usize) -> Self {
        self.budget = Some(n);
        self
    }

    /// The three entry graphs. Use [Self::all_stages] to bind nested models.
    pub fn stages(&self) -> [&GraphArchive; 3] {
        [
            &self.programs[0],
            &self.programs[self.plan.step.first()],
            &self.programs[self.plan.after.first()],
        ]
    }

    /// Floating-point precision shared by all data ports and weights.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Bind all stages in this order and report their number in [SequenceBackend::stage_count].
    pub fn all_stages(&self) -> &[GraphArchive] {
        &self.programs
    }

    /// Execute on CPU, preserving the original input order including scalar
    /// I64 and Bool control arguments. Use no_grad for inference-only calls.
    pub fn forward_multi(&self, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
        let cpu = Cpu(self
            .all_stages()
            .iter()
            .map(|p| {
                let g = p.graph();
                let uses = g.consumers();
                (g, uses)
            })
            .collect());
        self.forward_with(inputs, &cpu)
    }

    /// Execute the same state transitions on a prebound device backend.
    pub fn forward_with<B: SequenceBackend>(
        &self,
        inputs: &[&Tensor],
        backend: &B,
    ) -> Result<Vec<B::Value>> {
        if inputs.len() != self.inputs.len() {
            return Err(invalid("incorrect sequence input count"));
        }
        let mut symbols = BTreeMap::new();
        let mut values = vec![];
        if backend.stage_count() != self.programs.len() {
            return Err(invalid("bind all sequence stages first"));
        }
        let mut controls = vec![0; inputs.len()];
        for (i, (spec, &v)) in self.inputs.iter().zip(inputs).enumerate() {
            match spec {
                Input::Count if v.dtype() == DType::I64 && v.ndim() == 0 => {
                    controls[i] = trips(v.data_i64()?[0])?
                }
                Input::Condition if v.dtype() == DType::Bool && v.ndim() == 0 => {
                    controls[i] = usize::from(v.data_bool()?[0])
                }
                Input::Data(dims) if v.dtype() == self.dtype && v.ndim() == dims.len() => {
                    for (axis, &size) in dims.iter().zip(v.shape_ref()) {
                        let want = match axis {
                            Axis::Fixed(d) => *d,
                            Axis::Any => size,
                            Axis::Symbol(k) => *symbols.entry(k).or_insert(size),
                        };
                        if want != size {
                            return Err(invalid("input dimension mismatch"));
                        }
                    }
                    values.push(backend.upload(v)?);
                }
                _ => return Err(invalid("invalid sequence argument")),
            }
        }
        let mut exec = Execution {
            model: self,
            backend,
            controls,
            budget: self.budget,
        };
        exec.run(&self.plan, &values.iter().collect::<Vec<_>>(), None)
    }
}

impl<B: SequenceBackend> Execution<'_, B> {
    fn predicated_child(&self, child: &Plan, repeats: usize) -> Result<SequenceChild> {
        // Validate the same contract as the portable scheduler even when
        // the initial condition disables every invocation of this loop.
        if matches!(child.steps, Steps::While)
            && self.model.limit.is_none()
            && self.budget.is_none()
        {
            return Err(invalid("while-style Loop requires a step limit or budget"));
        }
        let bound = if !child.active(&self.controls) {
            Some(0)
        } else {
            match child.steps {
                Steps::Argument(i) => Some(self.controls[i]),
                Steps::Fixed(n) => Some(n),
                Steps::While => None,
                _ => return Err(invalid("unsupported predicated child controls")),
            }
        };
        // A conditional invocation can use no steps. Give its counter
        // room for one step even at zero remaining child budget so a
        // disabled child can succeed. Charge actual work after the run.
        let available = self.budget.map(|n| {
            if matches!(child.initial, Initial::Predicate) {
                (n - repeats).max(1)
            } else {
                (n - repeats).saturating_sub(repeats - 1)
            }
        });
        let steps = bound
            .into_iter()
            .chain(self.model.limit)
            .chain(available)
            .min()
            .ok_or_else(|| invalid("while-style Loop requires a step limit or budget"))?;
        let check_limit = bound.is_none_or(|n| n > steps);
        if steps == 0 && check_limit {
            return Err(invalid("child loop exceeds step limit or total budget"));
        }
        Ok(SequenceChild {
            stage: child.step.first(),
            after: child.after.first(),
            states: child.states,
            steps,
            check_limit,
        })
    }

    fn indexed_body(
        &self,
        plan: &Plan,
        inputs: &[&B::Value],
        counter: &B::Value,
        repeats: usize,
        budget: usize,
    ) -> Result<(Vec<B::Value>, usize)> {
        let (Stage::Graph(stage), Stage::Graph(after)) = (&plan.step, &plan.after) else {
            return Err(invalid("indexed body needs elementary stages"));
        };
        let cap = if plan.active(&self.controls) {
            (repeats - 1).min(plan.test.bound().unwrap_or(usize::MAX))
        } else {
            0
        };
        if self.model.limit.is_some_and(|limit| cap > limit) {
            return Err(invalid("indexed loop exceeds step limit"));
        }
        let work = indexed_work(repeats, cap);
        if work > budget as u128 {
            return Err(invalid("indexed loop exceeds total step budget"));
        }
        let mut state = self.backend.evaluate(plan.before, inputs)?;
        if state.len() != self.model.programs[plan.before].outputs.len() {
            return Err(invalid("incorrect indexed prefix output count"));
        }
        let captured = state.split_off(plan.states);
        if cap != 0 {
            state = self
                .backend
                .run_indexed(*stage, &state, &captured, counter, cap)?;
        }
        let args = state.iter().chain(&captured).collect::<Vec<_>>();
        Ok((self.backend.evaluate(*after, &args)?, work as usize))
    }

    fn nested_body(
        &self,
        plan: &Plan,
        inputs: &[&B::Value],
        counter: Option<&B::Value>,
        repeats: usize,
    ) -> Result<(Vec<B::Value>, usize)> {
        let budget = self.budget.unwrap_or(usize::MAX) - repeats;
        if let Some(index) = counter {
            return self.indexed_body(plan, inputs, index, repeats, budget);
        }
        // Only charge an executed block. Check capacity before recording
        // any repeated inner work, also for multi-level nesting.
        let share = budget / repeats;
        let mut child = Execution {
            model: self.model,
            backend: self.backend,
            controls: self.controls.clone(),
            budget: Some(share),
        };
        let out = child.run(plan, inputs, None)?;
        let used = share - child.budget.unwrap();
        Ok((out, used * repeats))
    }

    fn eval(
        &mut self,
        stage: &Stage,
        values: &[&B::Value],
        index: Option<usize>,
    ) -> Result<Vec<B::Value>> {
        match stage {
            Stage::Graph(i) => self.backend.evaluate(*i, values),
            Stage::Nested(plan) => self.run(plan, values, index),
        }
    }

    fn run(
        &mut self,
        plan: &Plan,
        values: &[&B::Value],
        index: Option<usize>,
    ) -> Result<Vec<B::Value>> {
        let mut steps = match plan.steps {
            Steps::Argument(i) => Some(self.controls[i]),
            Steps::Fixed(n) => Some(n),
            Steps::Index => Some(index.ok_or_else(|| invalid("missing loop counter"))?),
            Steps::While if self.model.limit.is_none() && self.budget.is_none() => {
                return Err(invalid("while-style Loop requires a step limit or budget"));
            }
            _ => None,
        };
        let mut active = plan.active(&self.controls);
        let mut state = self.backend.evaluate(plan.before, values)?;
        if state.len() != self.model.programs[plan.before].outputs.len() {
            return Err(invalid("incorrect prefix output count"));
        }
        if matches!(plan.initial, Initial::Predicate) {
            let gate = state.pop().expect("validated initial predicate");
            if !B::shape(&gate).is_empty() {
                return Err(invalid("expected scalar initial predicate"));
            }
            active = B::positive(&gate)?;
        }
        let captured = state.split_off(plan.states + plan.streams.len());
        let streams = state.split_off(plan.states);
        for (x, &(axis, _)) in streams.iter().zip(&plan.streams) {
            let size = *B::shape(x)
                .get(axis)
                .ok_or_else(|| invalid("Scan axis outside input rank"))?;
            if steps.replace(size).is_some_and(|n| n != size) {
                return Err(invalid("unequal Scan lengths"));
            }
        }
        // Record parent and descendants together only when inner trip
        // counts can be resolved without a host read during recording.
        let recordable = match &plan.step {
            Stage::Graph(_) => true,
            Stage::Nested(child) => child.predicated_child() || child.recordable(),
        };
        if active && steps != Some(0) && recordable {
            let bound = steps.into_iter().chain(plan.test.bound()).min();
            let limit = self.model.limit.into_iter().chain(self.budget).min();
            let count = bound
                .into_iter()
                .chain(limit)
                .min()
                .expect("while requires limit");
            let check_limit = bound.is_none_or(|n| n > count);
            let predicate = matches!(plan.test, Test::Positive);
            if count == 0 || (check_limit && !predicate) {
                return Err(invalid("sequence exceeds step limit or total budget"));
            }
            let histories = plan
                .history
                .iter()
                .map(|(axis, rev, dims)| (*axis, *rev, dims.len()))
                .collect::<Vec<_>>();
            let spec = SequenceBlock {
                stage: plan.step.first(),
                states: &state,
                captures: &captured,
                streams: &streams,
                stream_axes: &plan.streams,
                history: &histories,
                steps: count,
                predicate,
                check_limit,
            };
            let mut child_steps = 0;
            let scheduled = match &plan.step {
                Stage::Graph(_) => self.backend.run_block(spec)?,
                Stage::Nested(child) if child.predicated_child() => {
                    // A guarded parent can stop after its first step. Do
                    // not reserve budget for invocations that may never run.
                    let indexed = matches!(child.steps, Steps::Index);
                    let inner = if indexed {
                        // The first invocation executes zero child steps.
                        // Later invocations never exceed the parent's limit.
                        SequenceChild {
                            stage: child.step.first(),
                            after: child.after.first(),
                            states: child.states,
                            steps: if child.active(&self.controls) {
                                count - 1
                            } else {
                                0
                            },
                            check_limit: false,
                        }
                    } else {
                        self.predicated_child(child, if predicate { 1 } else { count })?
                    };
                    let result = if matches!(child.initial, Initial::Predicate) {
                        self.backend.run_conditional_child(spec, inner, indexed)?
                    } else if indexed {
                        self.backend.run_predicated_indexed(spec, inner)?
                    } else {
                        self.backend.run_predicated_child(spec, inner)?
                    };
                    result.map(|(result, used)| {
                        child_steps = used;
                        result
                    })
                }
                Stage::Nested(child) if predicate && matches!(child.steps, Steps::Index) => {
                    // Reserve exactly the largest affordable prefix. A
                    // predicate may terminate well before the nominal bound.
                    let cap = if child.active(&self.controls) {
                        child.test.bound().unwrap_or(count - 1).min(count - 1)
                    } else {
                        0
                    };
                    let mut spec = spec;
                    if let Some(budget) = self.budget {
                        let (mut lo, mut hi) = (1, count);
                        while lo < hi {
                            let mid = lo + (hi - lo).div_ceil(2);
                            if indexed_work(mid, cap) <= (budget - mid) as u128 {
                                lo = mid;
                            } else {
                                hi = mid - 1;
                            }
                        }
                        spec.steps = lo;
                        spec.check_limit |= lo < count;
                    }
                    let inner = SequenceChild {
                        stage: child.step.first(),
                        after: child.after.first(),
                        states: child.states,
                        steps: cap.min(spec.steps - 1),
                        check_limit: false,
                    };
                    let result = self.backend.run_guarded_indexed(spec, inner)?;
                    if let Some(block) = &result {
                        child_steps = inner.indexed_steps(block.steps)?;
                    }
                    result
                }
                Stage::Nested(child) if predicate => {
                    let mut cost = None;
                    let result = self
                        .backend
                        .run_guarded_nested(spec, self.budget, |inputs| {
                            let (output, used) = self.nested_body(child, inputs, None, 1)?;
                            if cost.replace(used).is_some_and(|prior| prior != used) {
                                return Err(invalid("guarded child changed trip count"));
                            }
                            Ok((output, used))
                        })?;
                    if let Some(block) = &result {
                        child_steps = cost
                            .and_then(|n| n.checked_mul(block.steps))
                            .ok_or_else(|| invalid("invalid guarded child work"))?;
                    }
                    result
                }
                Stage::Nested(child) => {
                    let indexed = matches!(child.steps, Steps::Index);
                    self.backend.run_nested(spec, indexed, |inputs, index| {
                        if indexed != index.is_some() {
                            return Err(invalid("missing or unexpected device index"));
                        }
                        let (output, used) = self.nested_body(child, inputs, index, count)?;
                        child_steps = used;
                        Ok((output, used))
                    })?
                }
            };
            if let Some(block) = scheduled {
                if !(1..=count).contains(&block.steps)
                    || (!predicate && block.steps != count)
                    || block.values.len() != plan.states + histories.len()
                {
                    return Err(invalid("invalid sequence block result"));
                }
                for (a, b) in state.iter().zip(&block.values) {
                    let (a, b) = (B::shape(a), B::shape(b));
                    if a.len() != b.len() || (!streams.is_empty() && a != b) {
                        return Err(invalid("incompatible block state"));
                    }
                }
                for ((axis, _, rank), value) in histories.iter().zip(&block.values[plan.states..]) {
                    let shape = B::shape(value);
                    if shape.len() != rank + 1 || shape.get(*axis) != Some(&block.steps) {
                        return Err(invalid("incorrect stacked history shape"));
                    }
                }
                if let Some(n) = self.budget.as_mut() {
                    *n = n
                        .checked_sub(block.steps)
                        .and_then(|k| k.checked_sub(child_steps))
                        .ok_or_else(|| invalid("sequence exceeded total step budget"))?;
                }
                return self.eval(
                    &plan.after,
                    &block.values.iter().chain(&captured).collect::<Vec<_>>(),
                    index,
                );
            }
        }
        let mut history = vec![Vec::new(); plan.history.len()];
        let mut frames = Vec::with_capacity(streams.len());
        let mut i = 0;
        while active && steps.is_none_or(|n| i < n) {
            if self.model.limit.is_some_and(|n| i >= n) {
                return Err(invalid("sequence still active at step limit"));
            }
            if let Some(n) = self.budget.as_mut() {
                *n = n
                    .checked_sub(1)
                    .ok_or_else(|| invalid("sequence exceeded total step budget"))?;
            }
            self.backend.host_step()?;
            frames.clear();
            for (x, &(axis, back)) in streams.iter().zip(&plan.streams) {
                let pos = if back {
                    steps.expect("Scan length") - 1 - i
                } else {
                    i
                };
                frames.push(B::select(x, axis, pos)?);
            }
            let args = state
                .iter()
                .chain(&frames)
                .chain(&captured)
                .collect::<Vec<_>>();
            let mut next = self.eval(&plan.step, &args, Some(i))?;
            if next.len() != self.model.programs[plan.step.last()].outputs.len() {
                return Err(invalid("incorrect step output count"));
            }
            active = match plan.test {
                Test::Always => true,
                Test::Never => false,
                Test::Compare(c, n) => c(i as i64, n),
                Test::Positive => {
                    let p = next.pop().expect("validated predicate");
                    if !B::shape(&p).is_empty() {
                        return Err(invalid("expected scalar predicate"));
                    }
                    B::positive(&p)?
                }
            };
            for (a, b) in state.iter().zip(&next) {
                let (a, b) = (B::shape(a), B::shape(b));
                if a.len() != b.len() || (!streams.is_empty() && a != b) {
                    return Err(invalid("incompatible recurrent state"));
                }
            }
            for ((series, value), (_, _, spec)) in history
                .iter_mut()
                .zip(next.drain(plan.states..))
                .zip(&plan.history)
            {
                if B::shape(&value).len() != spec.len()
                    || series
                        .first()
                        .is_some_and(|x| B::shape(x) != B::shape(&value))
                {
                    return Err(invalid("inconsistent history shapes"));
                }
                series.push(value);
            }
            state = next;
            i += 1;
        }
        for (series, (axis, reverse, dims)) in history.iter_mut().zip(&plan.history) {
            let y = if series.is_empty() {
                // No body value exists from which to infer symbolic dimensions.
                // Preserve literal sizes and follow ORT's zero-size convention.
                let mut shape = dims
                    .iter()
                    .map(|d| match d {
                        Axis::Fixed(n) => *n,
                        Axis::Symbol(_) | Axis::Any => 0,
                    })
                    .collect::<Vec<_>>();
                shape.insert(*axis, 0);
                self.backend
                    .upload(&Tensor::full(&shape, 0., self.model.dtype)?)?
            } else {
                if *reverse {
                    series.reverse()
                }
                B::stack(series, *axis)?
            };
            state.push(y);
        }
        self.eval(
            &plan.after,
            &state.iter().chain(&captured).collect::<Vec<_>>(),
            index,
        )
    }
}

fn trips(n: i64) -> Result<usize> {
    usize::try_from(n).map_err(|_| invalid("invalid loop count"))
}
