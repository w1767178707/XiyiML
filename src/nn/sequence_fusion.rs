//! Post-training BatchNorm folding for named Sequential trees.
use super::{
    BatchNorm1d, BatchNorm2d, Conv2d, Linear, Module, OwnedLayer, Sequential, fuse_conv_bn_eval,
    fuse_linear_bn_eval,
};
use crate::{DType, Error, Result, Tensor, amp, func::FunctionalState};
use std::{any::Any, cell::Cell, collections::BTreeSet};

/// Choose registered affine/BatchNorm pair members or entire Sequential subtrees.
#[derive(Clone, Debug, Default)]
pub struct SequentialFusionConfig {
    /// None walks the whole tree. An empty list selects nothing.
    pub paths: Option<Vec<String>>,
    /// Allow multichannel Linear + BatchNorm1d folding with a checked `[N, F]` contract.
    pub linear_rank2: bool,
}
impl SequentialFusionConfig {
    pub fn only(mut self, paths: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.paths = Some(paths.into_iter().map(Into::into).collect());
        self
    }
    /// Declare `[N, F]` at each selected multichannel Linear/BatchNorm1d boundary.
    /// The converted module checks that rank on every forward.
    pub fn linear_rank2(mut self) -> Self {
        self.linear_rank2 = true;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalFusionKind {
    Conv2dBatchNorm2d,
    LinearBatchNorm1d,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedEvalPair {
    pub affine: String,
    pub batch_norm: String,
    pub kind: EvalFusionKind,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SequentialFusionReport {
    pub fused: Vec<FusedEvalPair>,
    pub already_fused: Vec<FusedEvalPair>,
    /// Selected multichannel Linear pairs left intact until the caller declares `[N, F]`.
    pub requires_linear_rank2: Vec<FusedEvalPair>,
    /// Other unmodified leaves, including opaque custom modules.
    pub preserved: Vec<String>,
}

// Keep the BatchNorm registration so indices, selected output taps and validation
// at this boundary survive. The affine now produces the normalized output.
#[derive(Debug)]
struct FoldedBatchNorm {
    kind: EvalFusionKind,
    channels: usize,
    training: bool,
    dtype: Cell<DType>,
}
impl Module for FoldedBatchNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if self.training {
            return Err(Error::InvalidArgument(
                "folded BatchNorm is for eval inference".into(),
            ));
        }
        let dtype = self.dtype.get();
        if x.dtype() != dtype
            && !(dtype == DType::F32
                && amp::is_autocast_enabled()
                && matches!(x.dtype(), DType::BF16 | DType::F16))
        {
            return Err(Error::InvalidArgument(
                "folded BatchNorm requires a matching activation dtype".into(),
            ));
        }
        let s = x.shape();
        let valid_rank = match self.kind {
            EvalFusionKind::Conv2dBatchNorm2d => s.len() == 4,
            EvalFusionKind::LinearBatchNorm1d => {
                s.len() == 2 || (s.len() == 3 && self.channels == 1)
            }
        };
        if !valid_rank || s[1] != self.channels {
            return Err(Error::InvalidShape(format!(
                "activation {s:?} violates folded {:?} rank or channel contract",
                self.kind
            )));
        }
        Ok(x.clone())
    }
    fn forward_with_state(&self, x: &Tensor, _: &FunctionalState<'_>) -> Result<Tensor> {
        self.forward(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn apply_dtype_preference(&self, dtype: DType) -> Result<()> {
        self.dtype.set(dtype);
        Ok(())
    }
    fn train(&mut self) {
        self.training = true;
    }
    fn eval(&mut self) {
        self.training = false;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

enum Candidate<'a> {
    Conv(&'a Conv2d, &'a BatchNorm2d),
    Linear(&'a Linear, &'a BatchNorm1d),
    Fused(&'a FoldedBatchNorm),
}
impl<'a> Candidate<'a> {
    fn detect(first: &'a dyn Any, second: &'a dyn Any) -> Option<Self> {
        if let Some(c) = first.downcast_ref::<Conv2d>()
            && let Some(bn) = second.downcast_ref::<BatchNorm2d>()
        {
            return Some(Self::Conv(c, bn));
        }
        if let Some(l) = first.downcast_ref::<Linear>()
            && let Some(bn) = second.downcast_ref::<BatchNorm1d>()
        {
            return Some(Self::Linear(l, bn));
        }
        let folded = second.downcast_ref::<FoldedBatchNorm>()?;
        let compatible = match folded.kind {
            EvalFusionKind::Conv2dBatchNorm2d => first.is::<Conv2d>(),
            EvalFusionKind::LinearBatchNorm1d => first.is::<Linear>(),
        };
        compatible.then_some(Self::Fused(folded))
    }
    fn kind(&self) -> EvalFusionKind {
        match self {
            Self::Conv(..) => EvalFusionKind::Conv2dBatchNorm2d,
            Self::Linear(..) => EvalFusionKind::LinearBatchNorm1d,
            Self::Fused(f) => f.kind,
        }
    }
    fn stage(
        self,
        pair: FusedEvalPair,
        config: &SequentialFusionConfig,
        report: &mut SequentialFusionReport,
    ) -> Result<Option<Change>> {
        let at_pair = |e| {
            Error::InvalidArgument(format!(
                "cannot fuse {} and {}: {e}",
                pair.affine, pair.batch_norm
            ))
        };
        let (affine, channels, dtype): (Box<dyn OwnedLayer>, usize, DType) = match self {
            Self::Fused(_) => {
                report.already_fused.push(pair);
                return Ok(None);
            }
            Self::Linear(_, bn) if bn.num_features() > 1 && !config.linear_rank2 => {
                report.requires_linear_rank2.push(pair);
                return Ok(None);
            }
            Self::Linear(l, bn) => (
                Box::new(fuse_linear_bn_eval(l, bn).map_err(at_pair)?),
                bn.num_features(),
                bn.running_var.dtype(),
            ),
            Self::Conv(c, bn) => (
                Box::new(fuse_conv_bn_eval(c, bn).map_err(at_pair)?),
                bn.num_features(),
                bn.running_var.dtype(),
            ),
        };
        let guard = FoldedBatchNorm {
            kind: pair.kind,
            channels,
            training: false,
            dtype: Cell::new(dtype),
        };
        report.fused.push(pair);
        Ok(Some(Change::Pair(affine, guard)))
    }
}

enum Change {
    Pair(Box<dyn OwnedLayer>, FoldedBatchNorm),
    Subtree(Vec<(usize, Change)>),
}

/// Fold adjacent Conv2d/BatchNorm2d and Linear/BatchNorm1d sibling pairs in
/// an eval Sequential. Folded affine parameters are independent snapshots.
/// Either member name selects the complete pair. A named subtree selects
/// eligible siblings at every level inside it. Custom containers are opaque.
///
/// Multichannel BatchNorm1d on rank-three activations scales axis 1 while
/// Linear transforms the last axis. Such pairs remain intact by default.
/// Opt into a checked two-dimensional contract via
/// [`SequentialFusionConfig::linear_rank2`]. A singleton BatchNorm can safely
/// fold for its full supported input domain. Folding supports F32/F64 and may
/// change floating-point rounding.
///
/// The BatchNorm name remains a checked identity. Its output tap includes the
/// rank, dtype and eval checks. An affine-only output tap returns folded affine
/// activations before those checks. Use the fused model for eval inference and load
/// its checkpoints into an identically fused architecture. Selected pairs are
/// staged before any replacement. Unmatched explicit paths are errors.
pub fn fuse_sequential_eval(
    model: &mut Sequential,
    config: &SequentialFusionConfig,
) -> Result<SequentialFusionReport> {
    let (plan, report) = plan_sequential(model, config)?;
    apply(model, plan);
    Ok(report)
}

/// Preview exactly the same candidates and validation as [`fuse_sequential_eval`].
/// The temporary folded tensors are discarded; the original model and its handles stay intact.
pub fn preview_sequential_fusion(
    model: &Sequential,
    config: &SequentialFusionConfig,
) -> Result<SequentialFusionReport> {
    Ok(plan_sequential(model, config)?.1)
}

type FusionPlan = Vec<(usize, Change)>;
fn plan_sequential(
    model: &Sequential,
    config: &SequentialFusionConfig,
) -> Result<(FusionPlan, SequentialFusionReport)> {
    if model.is_training() {
        return Err(Error::InvalidArgument(
            "Sequential fusion requires an eval model".into(),
        ));
    }
    let mut pending = BTreeSet::new();
    for path in config.paths.iter().flatten() {
        if path.split('.').any(str::is_empty) || !pending.insert(path.as_str()) {
            return Err(Error::InvalidArgument(format!(
                "empty or duplicate fusion path {path:?}"
            )));
        }
    }
    let mut report = SequentialFusionReport::default();
    let plan = prepare(
        model,
        "",
        config.paths.is_none(),
        true,
        config,
        &mut pending,
        &mut report,
    )?;
    if !pending.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "unregistered fusion paths: {pending:?}"
        )));
    }
    Ok((plan, report))
}

fn prepare(
    model: &Sequential,
    prefix: &str,
    inherited: bool,
    ancestors_eval: bool,
    config: &SequentialFusionConfig,
    pending: &mut BTreeSet<&str>,
    report: &mut SequentialFusionReport,
) -> Result<Vec<(usize, Change)>> {
    let mut plan = Vec::new();
    let eval = ancestors_eval && !model.is_training();
    let mut i = 0;
    while i < model.layers.len() {
        let (name, first) = &model.layers[i];
        let first = first.as_ref() as &dyn Any;
        let path = format!("{prefix}{name}");
        let explicit = pending.remove(path.as_str());
        let selected = explicit || inherited;
        if let Some(seq) = first.downcast_ref::<Sequential>() {
            let children = prepare(
                seq,
                &format!("{path}."),
                selected,
                eval,
                config,
                pending,
                report,
            )?;
            if !children.is_empty() {
                plan.push((i, Change::Subtree(children)));
            }
        } else if let Some((bn_name, next)) = model.layers.get(i + 1)
            && let Some(candidate) = Candidate::detect(first, next.as_ref() as &dyn Any)
        {
            let bn_path = format!("{prefix}{bn_name}");
            let select_bn = pending.remove(bn_path.as_str());
            if selected || select_bn {
                let pair = FusedEvalPair {
                    affine: path,
                    batch_norm: bn_path,
                    kind: candidate.kind(),
                };
                if !eval || next.is_training() {
                    return Err(Error::InvalidArgument(format!(
                        "fusion requires eval mode at {}",
                        pair.batch_norm
                    )));
                }
                if let Some(change) = candidate.stage(pair, config, report)? {
                    plan.push((i, change));
                }
            } else {
                report.preserved.extend([path, bn_path]);
            }
            i += 1;
        } else if explicit {
            return Err(Error::InvalidArgument(format!(
                "no adjacent fusion pair at {path}"
            )));
        } else {
            report.preserved.push(path);
        }
        i += 1;
    }
    Ok(plan)
}

fn apply(model: &mut Sequential, plan: Vec<(usize, Change)>) {
    for (i, change) in plan {
        match change {
            Change::Pair(affine, guard) => {
                model.layers[i].1 = affine;
                model.layers[i + 1].1 = Box::new(guard);
            }
            Change::Subtree(children) => {
                let seq = (model.layers[i].1.as_mut() as &mut dyn Any)
                    .downcast_mut::<Sequential>()
                    .expect("validated fusion subtree");
                apply(seq, children);
            }
        }
    }
}
