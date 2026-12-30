//! Gate equations, layouts and BPTT are shared across precisions. Each binding
//! selects the appropriate matrix kernels, RNG mask representation and shader.
use super::*;

pub(crate) const F32_SOURCE: &str = concat!(
    include_str!("../hh_real.wgsl"),
    "\nfn decode_row(x:Real)->u32{return bitcast<u32>(x);}\n",
    "fn recurrent_tanh(x:Real)->Real{return tanh(x);}\n",
    include_str!("../recurrent.wgsl")
);

pub trait RecurrentOps: CableTensor {
    type Mask: Clone + std::fmt::Debug;
    fn project(&self, w: &Self, b: Option<&Self>) -> Result<Self>;
    fn mask(
        &self,
        probability: f64,
        batch: Option<usize>,
        stream: &Buffer,
        saved: &mut Option<Self::Mask>,
        reverse: bool,
    ) -> Result<Self>;
    fn transpose(&self, a: usize, b: usize) -> Result<Self>;
    fn narrow(&self, axis: usize, start: usize, len: usize) -> Result<Self>;
    fn concat(&self, y: &Self, axis: usize) -> Result<Self>;
    fn add(&self, y: &Self) -> Result<Self>;
    fn matrix_product(&self, y: &Self, ta: bool, tb: bool) -> Result<Self>;
    fn sum_dim(&self, d: isize, keep: bool) -> Result<Self>;
}

macro_rules! matrix_ops {
    () => {
        fn transpose(&self, a: usize, b: usize) -> Result<Self> {
            self.transpose(a, b)
        }
        fn narrow(&self, d: usize, a: usize, n: usize) -> Result<Self> {
            self.narrow(d, a, n)
        }
        fn concat(&self, y: &Self, d: usize) -> Result<Self> {
            self.concat(y, d)
        }
        fn add(&self, y: &Self) -> Result<Self> {
            self.add(y)
        }
        fn matrix_product(&self, y: &Self, a: bool, b: bool) -> Result<Self> {
            self.matrix_product(y, a, b)
        }
        fn sum_dim(&self, d: isize, k: bool) -> Result<Self> {
            self.sum_dim(d, k)
        }
    };
}
impl RecurrentOps for GpuTensor {
    type Mask = Buffer;
    fn project(&self, w: &Self, b: Option<&Self>) -> Result<Self> {
        self.linear(w, b)
    }
    fn mask(
        &self,
        p: f64,
        batch: Option<usize>,
        stream: &Buffer,
        saved: &mut Option<Buffer>,
        reverse: bool,
    ) -> Result<Self> {
        Distribution::interlayer(self, p, batch, stream, saved, reverse)
    }
    matrix_ops!();
}
impl RecurrentOps for GpuTensor64 {
    type Mask = Self;
    fn project(&self, w: &Self, b: Option<&Self>) -> Result<Self> {
        self.recurrent_projection(w, b)
    }
    fn mask(
        &self,
        p: f64,
        batch: Option<usize>,
        stream: &Buffer,
        saved: &mut Option<Self>,
        reverse: bool,
    ) -> Result<Self> {
        if reverse {
            return self.mul(
                saved
                    .as_ref()
                    .ok_or_else(|| invalid("missing F64 recurrent dropout mask"))?,
            );
        }
        let (out, slope) = self.recurrent_dropout(p, batch, stream)?;
        *saved = Some(slope);
        Ok(out)
    }
    matrix_ops!();
}

pub(super) fn kernels(gpu: &Gpu, packed: bool, double: bool) -> Result<&[ComputePipeline; 2]> {
    let index = usize::from(packed);
    if !double {
        return Ok(&gpu.0.recurrent[index]);
    }
    gpu.cached_program(
        &gpu.0.recurrent64[index],
        ["scan", "bptt"],
        &[("PACKED", index as f64)],
        concat!(
            include_str!("../hh_real64.wgsl"),
            "\n",
            include_str!("../cable/math64.wgsl"),
            "\nfn decode_row(x:Real)->u32{return u32(x);}\n",
            "fn recurrent_tanh(x:Real)->Real{return tanh64(x);}\n",
            include_str!("../recurrent.wgsl")
        ),
    )
}
