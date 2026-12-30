//! Explicit collective boundary. Only per-channel statistics cross the host.
use super::*;
use crate::cable::CableTensor;
use xiyiml::DType;
use xiyiml::nn::{CpuProcessGroup, Module, SyncBatchNorm};

/// A single synchronized forward sample. All training ranks must call the
/// forward and its VJP in matching order, outside captured command sequences.
#[derive(Debug)]
pub struct SyncBatch<T = GpuTensor> {
    output: T,
    normalized: T,
    inverse: T,
    gamma: Option<T>,
    group: Option<CpuProcessGroup>,
    count: Option<f64>,
}

#[derive(Debug)]
pub struct SyncBatchGrad<T = GpuTensor> {
    pub input: T,
    /// Local affine gradients. Sum or average them with other model gradients.
    pub affine: Option<(T, T)>,
}

pub type SyncBatch64 = SyncBatch<GpuTensor64>;
pub type SyncBatchGrad64 = SyncBatchGrad<GpuTensor64>;

fn reduce(group: Option<&CpuProcessGroup>, tag: &str, v: Vec<f64>) -> Result<Vec<f64>> {
    match group {
        Some(g) => g.all_reduce_sum_tagged(tag, &v),
        None => Ok(v),
    }
}

// A malformed local input must not leave healthy peers waiting for sums.
// Separate precision tags prevent accidentally mixing F32 and F64 streams.
fn agree<T>(group: Option<&CpuProcessGroup>, tag: &str, local: Result<T>) -> Result<T> {
    if let Some(g) = group
        && g.all_reduce_sum_tagged(tag, &[f64::from(local.is_err())])?[0] != 0.
        && local.is_ok()
    {
        return Err(invalid("another rank rejected the SyncBatchNorm inputs"));
    }
    local
}

mod single {
    use super::*;
    type Value = GpuTensor;
    type Real = f32;
    const DTYPE: DType = DType::F32;
    include!("sync_batch/ops.rs");
}
mod double {
    use super::*;
    type Value = GpuTensor64;
    type Real = f64;
    const DTYPE: DType = DType::F64;
    include!("sync_batch/ops.rs");
}
