//! Double precision device objectives for [crate::ModelRunner::step_with_loss_f64]
//! and [crate::ModelAdam::step_with_loss_f64]. Gradients follow output order.
pub use super::{CtcOptions, Reduction, TripletDistanceOptions, TripletMarginOptions};
use super::{Programs, run};
use crate::cable::CableTensor;
use crate::*;
type Real = f64;
type GpuTensor = crate::GpuTensor64;
pub type Objective = (GpuTensor, Vec<GpuTensor>);
fn programs(gpu: &Gpu) -> &Programs {
    &gpu.0.losses64
}
fn packed(dims: [u32; 6], a: Real, b: Real) -> [u32; 10] {
    let mut out = [0; 10];
    out[..6].copy_from_slice(&dims);
    out[6..].copy_from_slice(bytemuck::cast_slice(&[a, b]));
    out
}
fn check(gpu: &Gpu, tensors: &[&GpuTensor]) -> Result<()> {
    for x in tensors {
        x.check(gpu)?;
        if x.tokens.is_some() {
            return Err(invalid("loss inputs must be floating tensors"));
        }
    }
    Ok(())
}
mod point {
    include!("point.rs");
}
mod ctc {
    include!("ctc.rs");
}
mod distances {
    include!("distances.rs");
}
mod adaptive {
    include!("adaptive.rs");
}
pub use adaptive::*;
pub use distances::*;
mod classes;
pub use classes::*;
pub use ctc::*;
pub use point::*;
fn reduce(x: GpuTensor, reduction: Reduction) -> Result<GpuTensor> {
    match reduction {
        Reduction::None => Ok(x),
        Reduction::Sum => x.sum(),
        Reduction::Mean => x.mean(),
        Reduction::BatchMean => x.sum()?.scale(scale(&x, reduction)),
    }
}

fn scale(x: &GpuTensor, reduction: Reduction) -> Real {
    match reduction {
        Reduction::None | Reduction::Sum => 1.,
        Reduction::Mean => 1. / x.numel() as Real,
        Reduction::BatchMean => 1. / x.shape.first().copied().unwrap_or(1) as Real,
    }
}
