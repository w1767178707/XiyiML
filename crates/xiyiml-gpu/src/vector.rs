//! Shared tensor API for single- and double-precision vector operations.
use super::*;
use crate::cable::CableTensor;

const ENTRIES: [&str; 5] = [
    "vector",
    "vector_grad",
    "distance_grad",
    "sample",
    "advance_rng",
];
mod single {
    use super::*;
    type Real = f32;
    type DeviceTensor = GpuTensor;
    fn kernels(gpu: &Gpu) -> Result<&[ComputePipeline; 5]> {
        gpu.cached_program(
            &gpu.0.vector,
            ENTRIES,
            &[],
            concat!(
                "alias Real=f32;\n",
                "fn vector_pow(x:Real,p:Real)->Real{return pow(x,p);}\n",
                "fn vector_log(x:Real)->Real{return log(x);}\n",
                "const UNIFORM_MAX:Real=0x1.fffffep-1;\n",
                include_str!("splitmix.wgsl"),
                "\n",
                include_str!("vector.wgsl")
            ),
        )
    }
    include!("vector_ops.rs");
}
mod double {
    use super::*;
    type Real = f64;
    type DeviceTensor = GpuTensor64;
    fn kernels(gpu: &Gpu) -> Result<&[ComputePipeline; 5]> {
        gpu.cached_program(
            &gpu.0.vector64,
            ENTRIES,
            &[],
            concat!(
                include_str!("hh_real64.wgsl"),
                "\n",
                include_str!("cable/math64.wgsl"),
                "\n",
                "fn vector_pow(x:Real,p:Real)->Real{return pow64(x,p);}\n",
                "fn vector_log(x:Real)->Real{return log64(x);}\n",
                "const UNIFORM_MAX:Real=0.99999999999999988898;\n",
                include_str!("splitmix.wgsl"),
                "\n",
                include_str!("vector.wgsl")
            ),
        )
    }
    include!("vector_ops.rs");
}
pub use double::GumbelSample as GumbelSample64;
pub use single::GumbelSample;
