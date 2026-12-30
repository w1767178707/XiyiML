//! GPU-resident objectives for training with **step_with_loss**. See [double] for F64.
//!
//! Every objective returns (loss, output gradients) in argument order. Targets,
//! sample weights and class weights are constants unless an explicit target
//! VJP is requested via [temporal_cross_entropy_soft_targets_vjp].
//! With `Reduction::None` the
//! gradients are those of the **sum** of the unreduced loss. Training steps
//! require a scalar, so choose a scalar reduction or call `loss.sum()`.
//!
//! ```no_run
//! # use xiyiml_gpu::{Accelerated, Gpu, GpuTensor};
//! # fn train(gpu: &Gpu, trainer: &mut Accelerated<'_>, input: &GpuTensor) -> xiyiml::Result<()> {
//! use xiyiml_gpu::losses::{ClassOptions, ClassTargets, cross_entropy};
//! let labels = ClassTargets::new(gpu, &[4, -100, 1], 5, Some(-100))?;
//! let options = ClassOptions { label_smoothing: 0.1, ..Default::default() };
//! trainer.step_with_loss(&[input], 0.01, |out| cross_entropy(&out[0], &labels, &options))?;
//! # Ok(())
//! # }
//! ```
//!
//! All computations stay on the device, including weighted denominators,
//! hidden distance gradients and CTC alignment. Integer labels are validated at
//! upload. Invalid BCE probabilities or negative Gaussian variances produce
//! NaN on the device without a synchronizing host readback.

use super::*;
use std::sync::OnceLock;
pub use xiyiml::loss::{CtcOptions, Reduction, TripletDistanceOptions, TripletMarginOptions};

macro_rules! loss_source {
    ($file:literal) => {{
        if GpuTensor::DOUBLE {
            concat!(include_str!("../hh_real64.wgsl"),"\n",include_str!("../cable/math64.wgsl"),"\n",
                "fn loss_pow(x:Real,y:Real)->Real{return pow64(x,y);}\nfn loss_exp(x:Real)->Real{return real_exp(x);}\nfn loss_log(x:Real)->Real{return log64(x);}\nfn loss_log1p(x:Real)->Real{return log1p64(x);}\n",
                include_str!($file))
        }else{
            concat!("alias Real=f32;\nfn loss_pow(x:Real,y:Real)->Real{return pow(x,y);}\nfn loss_exp(x:Real)->Real{return exp(x);}\nfn loss_log(x:Real)->Real{return log(x);}\n",
                "fn loss_log1p(x:Real)->Real{if abs(x)<0.001 { return x*(1.0-x*(0.5-x/3.0)); } return log(1.0+x);}\n",
                include_str!($file))
        }
    }};
}
mod adaptive;
mod classes;
mod ctc;
mod distances;
pub mod double;
mod point;
mod spike;
use crate::cable::CableTensor;
type Real = f32;
fn programs(gpu: &Gpu) -> &Programs {
    &gpu.0.losses
}
fn packed(dims: [u32; 6], a: Real, b: Real) -> [u32; 10] {
    let mut out = [0; 10];
    out[..6].copy_from_slice(&dims);
    out[6] = a.to_bits();
    out[7] = b.to_bits();
    out
}
pub use adaptive::*;
pub use classes::*;
pub use ctc::*;
pub use distances::*;
pub use point::*;
pub use spike::{kernel_dot_product, spike_similar_loss};

pub type Objective = (GpuTensor, Vec<GpuTensor>);

type Kernel = OnceLock<[ComputePipeline; 1]>;
#[derive(Default, Debug)]
pub(crate) struct Programs {
    point: Kernel,
    classes: Kernel,
    weights: Kernel,
    adaptive: Kernel,
    margins: Kernel,
    distances: Kernel,
    triplet: Kernel,
    ctc: Kernel,
}

fn check(gpu: &Gpu, tensors: &[&GpuTensor]) -> Result<()> {
    for x in tensors {
        gpu.check(x)?;
        if x.tokens.is_some() {
            return Err(invalid("loss inputs must be F32 tensors"));
        }
    }
    Ok(())
}

fn reduce(x: GpuTensor, reduction: Reduction) -> Result<GpuTensor> {
    match reduction {
        Reduction::None => Ok(x),
        Reduction::Sum => x.sum(),
        Reduction::Mean => x.mean(),
        Reduction::BatchMean => x.sum()?.scale(scale(&x, reduction)),
    }
}

fn scale(x: &GpuTensor, reduction: Reduction) -> f32 {
    match reduction {
        Reduction::None | Reduction::Sum => 1.,
        Reduction::Mean => 1. / x.numel() as f32,
        Reduction::BatchMean => 1. / x.shape.first().copied().unwrap_or(1) as f32,
    }
}

fn run(
    gpu: &Gpu,
    kernel: &Kernel,
    source: &'static str,
    invocations: usize,
    params: &[u32],
    buffers: &[&Buffer],
) -> Result<()> {
    let k = gpu.cached_program(kernel, ["loss"], &[], source)?;
    let blocks = (invocations as u32).div_ceil(256);
    gpu.record(|enc| {
        gpu.dispatch(
            enc,
            &k[0],
            params,
            buffers,
            [blocks.min(65535), blocks.div_ceil(65535)],
        )
    })
}
