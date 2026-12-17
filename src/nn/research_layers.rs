//! Additional composable layers, built from safe differentiable CPU operations.
use super::{Module, checked_elements, functional};
use crate::{
    Error, Result, Tensor,
    random::{Rng, RngState},
};
use std::cell::RefCell;

#[derive(Clone, Copy, Debug)]
pub struct CosineSimilarity {
    pub dim: isize,
    pub eps: f64,
}
impl Default for CosineSimilarity {
    fn default() -> Self {
        Self { dim: 1, eps: 1e-8 }
    }
}
impl CosineSimilarity {
    pub fn forward_pair(&self, x: &Tensor, y: &Tensor) -> Result<Tensor> {
        functional::cosine_similarity(x, y, self.dim, self.eps)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PairwiseDistance {
    pub p: f64,
    pub eps: f64,
    pub keepdim: bool,
}
impl Default for PairwiseDistance {
    fn default() -> Self {
        Self {
            p: 2.0,
            eps: 1e-6,
            keepdim: false,
        }
    }
}
impl PairwiseDistance {
    pub fn forward_pair(&self, x: &Tensor, y: &Tensor) -> Result<Tensor> {
        functional::pairwise_distance(x, y, self.p, self.eps, self.keepdim)
    }
}

#[derive(Debug)]
pub struct Bilinear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    in1: usize,
    in2: usize,
    out: usize,
}
impl Bilinear {
    fn from_weight(weight: &Tensor, bias: Option<&Tensor>) -> Result<Self> {
        let dims = weight.shape();
        let &[out, in1, in2] = dims.as_slice() else {
            return Err(Error::InvalidShape(
                "bilinear requires [out, in1, in2] weight".into(),
            ));
        };
        Ok(Self {
            weight: weight.clone(),
            bias: bias.cloned(),
            in1,
            in2,
            out,
        })
    }
    pub fn new(in1: usize, in2: usize, out: usize, bias: bool, rng: &mut Rng) -> Result<Self> {
        if in1 == 0 || in2 == 0 || out == 0 {
            return Err(Error::InvalidArgument(
                "bilinear dimensions must be positive".into(),
            ));
        }
        let count = checked_elements(&[out, in1, in2])?;
        let bound = 1.0 / (in1 as f64).sqrt();
        let weight = Tensor::parameter(
            (0..count)
                .map(|_| (2.0 * rng.uniform() - 1.0) * bound)
                .collect(),
            vec![out, in1, in2],
        )?;
        let bias = if bias {
            Some(Tensor::parameter(
                (0..out)
                    .map(|_| (2.0 * rng.uniform() - 1.0) * bound)
                    .collect(),
                vec![out],
            )?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            in1,
            in2,
            out,
        })
    }
    pub fn forward_pair(&self, x: &Tensor, y: &Tensor) -> Result<Tensor> {
        let xs = x.shape();
        let ys = y.shape();
        if xs.is_empty()
            || ys.is_empty()
            || xs[..xs.len() - 1] != ys[..ys.len() - 1]
            || xs[xs.len() - 1] != self.in1
            || ys[ys.len() - 1] != self.in2
            || x.dtype() != y.dtype()
            || x.dtype() != self.weight.dtype()
            || !x.dtype().is_floating()
            || self.weight.shape() != [self.out, self.in1, self.in2]
            || self
                .bias
                .as_ref()
                .is_some_and(|b| b.shape() != [self.out] || b.dtype() != x.dtype())
        {
            return Err(Error::InvalidShape(
                "bilinear inputs/parameters have incompatible shapes or dtypes".into(),
            ));
        }
        if matches!(x.dtype(), crate::DType::F32 | crate::DType::F64)
            && self.in1 != 0
            && self.in2 != 0
            && self.out != 0
            && x.numel() != 0
        {
            let (a, b, o) = (self.in1, self.in2, self.out);
            let rows = x.numel() / a;
            let mut shape = xs;
            *shape.last_mut().unwrap() = o;
            let left = x.reshape(&[rows, a, 1])?;
            // Contract the larger axis with GEMM. The remaining batched product
            // keeps the temporary at rows * in1 * min(in2, out) elements.
            let result = if b <= o {
                let xy = crate::amp::disabled(|| left.matmul(&y.reshape(&[rows, 1, b])?))?;
                crate::cpu::linear::affine(
                    &xy.reshape(&[rows, a * b])?,
                    &self.weight.reshape(&[o, a * b])?,
                    self.bias.as_ref(),
                    None,
                )?
            } else {
                let projected = crate::cpu::linear::affine(
                    &y.reshape(&[rows, b])?,
                    &self.weight.reshape(&[o * a, b])?,
                    None,
                    None,
                )?;
                let result =
                    crate::amp::disabled(|| projected.reshape(&[rows, o, a])?.matmul(&left))?
                        .reshape(&[rows, o])?;
                match &self.bias {
                    Some(bias) => result.add(bias)?,
                    None => result,
                }
            };
            return result.reshape(&shape);
        }
        let output = Tensor::einsum(
            "...i,oij,...j->...o",
            &[x.clone(), self.weight.clone(), y.clone()],
        )?;
        if let Some(b) = &self.bias {
            output.add(b)
        } else {
            Ok(output)
        }
    }
}
/// Bilinear map using a caller-owned `[out,in1,in2]` table.
pub fn bilinear(x: &Tensor, y: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    Bilinear::from_weight(weight, bias)?.forward_pair(x, y)
}
impl Module for Bilinear {
    /// Self-bilinear composition; requires equal input feature dimensions.
    /// Use `forward_pair` for two independent inputs or unequal dimensions.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_pair(x, x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut result = vec![("weight".into(), self.weight.clone())];
        if let Some(b) = &self.bias {
            result.push(("bias".into(), b.clone()));
        }
        result
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LocalResponseNorm {
    size: usize,
    alpha: f64,
    beta: f64,
    k: f64,
}
impl LocalResponseNorm {
    pub fn config(&self) -> (usize, f64, f64, f64) {
        (self.size, self.alpha, self.beta, self.k)
    }

    pub fn new(size: usize, alpha: f64, beta: f64, k: f64) -> Result<Self> {
        if size == 0
            || !alpha.is_finite()
            || alpha < 0.0
            || !beta.is_finite()
            || !k.is_finite()
            || k <= 0.0
        {
            return Err(Error::InvalidArgument("local response norm needs positive size/k and finite nonnegative alpha, finite beta".into()));
        }
        Ok(Self {
            size,
            alpha,
            beta,
            k,
        })
    }
}
impl Module for LocalResponseNorm {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if input.ndim() < 3 || !input.dtype().is_floating() {
            return Err(Error::InvalidShape(
                "local response norm expects floating [N,C,spatial...]".into(),
            ));
        }
        let shape = input.shape();
        if input.numel() == 0 {
            return Ok(input.copy());
        }
        let channels = shape[1];
        let square = input.square()?;
        let mut outputs = Vec::with_capacity(channels);
        let before = self.size / 2;
        let after = self.size - before;
        for channel in 0..channels {
            let start = channel.saturating_sub(before);
            let end = channel.saturating_add(after).min(channels);
            let sum = square.narrow(1, start, end - start)?.sum_axis(1, true)?;
            outputs.push(
                input.narrow(1, channel, 1)?.div(
                    &sum.scale(self.alpha / self.size as f64)?
                        .add_scalar(self.k)?
                        .powf(self.beta)?,
                )?,
            );
        }
        Tensor::concat(&outputs, 1)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}

#[derive(Debug)]
pub struct RRelu {
    lower: f64,
    upper: f64,
    rng: RefCell<Rng>,
    training: bool,
}
impl RRelu {
    pub fn bounds(&self) -> (f64, f64) {
        (self.lower, self.upper)
    }

    pub fn new(lower: f64, upper: f64, seed: u64) -> Result<Self> {
        if !lower.is_finite() || !upper.is_finite() || lower < 0.0 || lower > upper {
            return Err(Error::InvalidArgument(
                "RReLU bounds must be finite, ordered and nonnegative".into(),
            ));
        }
        Ok(Self {
            lower,
            upper,
            rng: RefCell::new(Rng::new(seed)),
            training: true,
        })
    }
}
impl Module for RRelu {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        functional::rrelu(
            input,
            self.lower,
            self.upper,
            self.training,
            &mut self.rng.borrow_mut(),
        )
    }
    fn forward_with_state(
        &self,
        input: &Tensor,
        state: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        functional::with_layer_rng(state, self.training && input.numel() > 0, |rng| {
            functional::rrelu(input, self.lower, self.upper, self.training, rng)
        })
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        vec![("rng".into(), self.rng.borrow().state_dict())]
    }
    fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        self.validate_rng_states(s)?;
        self.rng.borrow_mut().load_state_dict(&s[0].1)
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

#[derive(Clone, Copy, Debug, Default)]
pub struct Softsign;
impl Module for Softsign {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        functional::softsign(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Tanhshrink;
impl Module for Tanhshrink {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        functional::tanhshrink(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Softmin {
    pub dim: isize,
}
impl Softmin {
    pub fn new(dim: isize) -> Self {
        Self { dim }
    }
}
impl Module for Softmin {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        functional::softmin(x, self.dim)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
