//! Stochastic fractional pooling with explicit portable RNG and fixed selections.
use super::{Module, checked_elements};
use crate::{
    DType, Error, Result, Tensor,
    random::{Rng, RngState},
};
use std::cell::RefCell;

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

/// Fractional-pooling spatial output. Ratios are strictly between zero and one;
/// dimensions are computed by truncating `input_size * ratio`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FractionalPoolOutput<const D: usize> {
    Size([usize; D]),
    Ratio([f64; D]),
}
impl<const D: usize> FractionalPoolOutput<D> {
    fn validate(&self) -> Result<()> {
        if let Self::Ratio(ratios) = self
            && ratios
                .iter()
                .any(|r| !r.is_finite() || *r <= 0. || *r >= 1.)
        {
            return Err(invalid(
                "fractional pooling ratios must be finite and in (0,1)",
            ));
        }
        Ok(())
    }
    /// Resolve the spatial output size and check the native 2D/3D window limit.
    pub fn dimensions(&self, input: &[usize; D], kernel: &[usize; D]) -> Result<[usize; D]> {
        self.validate()?;
        if !matches!(D, 2 | 3) || kernel.contains(&0) {
            return Err(invalid(
                "fractional pooling requires a positive 2D or 3D kernel",
            ));
        }
        let output = match self {
            Self::Size(size) => *size,
            Self::Ratio(ratios) => {
                std::array::from_fn(|i| (input[i] as f64 * ratios[i]).floor() as usize)
            }
        };
        for i in 0..D {
            // PyTorch CPU's 3D kernel uses strict <, whereas its 2D kernel uses <=.
            let extent = output[i] as u128 + kernel[i] as u128 - 1;
            if kernel[i] > input[i]
                || extent > input[i] as u128
                || D == 3 && extent == input[i] as u128
            {
                return Err(invalid(
                    "fractional pooling output plus kernel exceeds the native spatial limit",
                ));
            }
        }
        Ok(output)
    }
}

struct Geometry<const D: usize> {
    batch: usize,
    channels: usize,
    spatial: [usize; D],
    output: [usize; D],
    output_shape: Vec<usize>,
    input_plane: usize,
    output_plane: usize,
    output_elements: usize,
    kernel_elements: usize,
}
fn geometry<const D: usize>(
    input: &Tensor,
    kernel: &[usize; D],
    output: FractionalPoolOutput<D>,
) -> Result<Geometry<D>> {
    let shape = input.shape();
    if !(D == 2 || D == 3)
        || !(shape.len() == D + 1 || shape.len() == D + 2)
        || !input.dtype().is_floating()
        || kernel.contains(&0)
        || shape[1..].contains(&0)
    {
        return Err(invalid(
            "fractional pooling requires floating [C,spatial...] or [N,C,spatial...], positive kernel and nonempty non-batch dimensions",
        ));
    }
    let unbatched = shape.len() == D + 1;
    let offset = usize::from(!unbatched);
    let channels = shape[offset];
    let batch = if unbatched { 1 } else { shape[0] };
    let spatial = std::array::from_fn(|i| shape[offset + 1 + i]);
    let output = output.dimensions(&spatial, kernel)?;
    let mut output_shape = shape[..offset + 1].to_vec();
    output_shape.extend(output);
    Ok(Geometry {
        batch,
        channels,
        spatial,
        output,
        input_plane: checked_elements(&spatial)?,
        output_plane: checked_elements(&output)?,
        output_elements: checked_elements(&output_shape)?,
        kernel_elements: checked_elements(kernel)?,
        output_shape,
    })
}

fn round_scalar(value: f64, dtype: DType) -> Result<f64> {
    match dtype {
        DType::F64 => Ok(value),
        DType::F32 => Ok(f64::from(value as f32)),
        _ => Tensor::new_with_dtype(vec![value], vec![], dtype)?.item(),
    }
}
fn intervals(
    sample: f64,
    input: usize,
    output: usize,
    kernel: usize,
    dtype: DType,
) -> Result<Vec<usize>> {
    if output == 0 {
        return Ok(Vec::new());
    }
    let mut sequence = vec![input - kernel; output];
    if output > 1 {
        let alpha = round_scalar(
            round_scalar((input - kernel) as f64, dtype)?
                / round_scalar((output - 1) as f64, dtype)?,
            dtype,
        )?;
        let base = round_scalar(sample * alpha, dtype)?;
        for (i, start) in sequence.iter_mut().enumerate().take(output - 1) {
            let shifted = round_scalar(round_scalar(i as f64, dtype)? + sample, dtype)?;
            let point = round_scalar(shifted * alpha, dtype)?;
            if !point.is_finite() || !base.is_finite() || point < base {
                return Err(invalid(
                    "fractional interval is outside the input dtype's finite range",
                ));
            }
            *start = (point.trunc() - base.trunc()) as usize;
            if *start > input - kernel {
                return Err(invalid(
                    "rounded fractional interval falls outside the input",
                ));
            }
        }
    }
    Ok(sequence)
}
fn coordinates<const D: usize>(mut value: usize, shape: &[usize; D]) -> [usize; D] {
    let mut point = [0; D];
    for i in (0..D).rev() {
        point[i] = value % shape[i];
        value /= shape[i];
    }
    point
}
fn compute<const D: usize>(
    input: &Tensor,
    kernel: [usize; D],
    output: FractionalPoolOutput<D>,
    samples: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let g = geometry(input, &kernel, output)?;
    let sample_shape = samples.shape();
    if samples.dtype() != input.dtype()
        || sample_shape.len() != 3
        || sample_shape[0] < g.batch
        || sample_shape[1] != g.channels
        || sample_shape[2] != D
    {
        return Err(invalid(
            "fractional random samples require input dtype and [N>=batch,C,spatial_rank] shape",
        ));
    }
    let sample_values = samples.data();
    if sample_values
        .iter()
        .any(|x| !x.is_finite() || *x < 0. || *x >= 1.)
    {
        return Err(invalid(
            "fractional random samples must be finite and in [0,1)",
        ));
    }
    let mut selected = Vec::with_capacity(g.output_elements);
    let mut indices = Vec::with_capacity(g.output_elements);
    // Empty logical output does not allocate interval sequences or enumerate
    // potentially enormous zero-element leading dimensions.
    if g.output_elements > 0 {
        let work = g
            .output_elements
            .checked_mul(g.kernel_elements)
            .ok_or_else(|| invalid("fractional pooling work size overflows"))?;
        if work > 100_000_000 {
            return Err(invalid(
                "fractional pooling exceeds 100M window comparisons",
            ));
        }
        let values = input.data();
        for plane in 0..g.batch * g.channels {
            let mut starts = Vec::with_capacity(D);
            for axis in 0..D {
                // Native 2D stores random samples W,H; native 3D stores T,H,W.
                let sample_axis = if D == 2 { 1 - axis } else { axis };
                starts.push(intervals(
                    sample_values[plane * D + sample_axis],
                    g.spatial[axis],
                    g.output[axis],
                    kernel[axis],
                    input.dtype(),
                )?);
            }
            for out in 0..g.output_plane {
                let point = coordinates(out, &g.output);
                let mut maximum = f64::NEG_INFINITY;
                let mut selected_index = 0;
                for window in 0..g.kernel_elements {
                    let k = coordinates(window, &kernel);
                    let mut local = 0;
                    for axis in 0..D {
                        local = local * g.spatial[axis] + starts[axis][point[axis]] + k[axis];
                    }
                    let value = values[plane * g.input_plane + local];
                    // First equal maximum, last NaN, matching CPU native.
                    if window == 0 || value > maximum || value.is_nan() {
                        maximum = value;
                        selected_index = local;
                    }
                }
                selected.push(plane * g.input_plane + selected_index);
                indices.push(selected_index as i64);
            }
        }
    }
    // The selected indices are discrete metadata. Reusing gather gives exact
    // fixed-selection adjoints and higher-order composition without custom VJPs.
    let values = input
        .flatten()?
        .index_select(0, &selected)?
        .reshape(&g.output_shape)?;
    Ok((values, Tensor::from_i64(indices, g.output_shape)?))
}

/// Fixed-sample fractional max pool. Samples use native W,H ordering, carry no
/// gradient, and must be finite values in [0,1) with matching floating dtype.
pub fn fractional_max_pool2d(
    input: &Tensor,
    kernel: [usize; 2],
    output: FractionalPoolOutput<2>,
    samples: &Tensor,
) -> Result<(Tensor, Tensor)> {
    compute(input, kernel, output, samples)
}
/// Fixed-sample 3D pooling; samples use T,H,W ordering. The native strict 3D
/// output+kernel-1 < input bound is retained. At most 100M comparisons per call.
pub fn fractional_max_pool3d(
    input: &Tensor,
    kernel: [usize; 3],
    output: FractionalPoolOutput<3>,
    samples: &Tensor,
) -> Result<(Tensor, Tensor)> {
    compute(input, kernel, output, samples)
}

#[derive(Debug)]
struct FractionalPool<const D: usize> {
    kernel: [usize; D],
    output: FractionalPoolOutput<D>,
    rng: RefCell<Rng>,
    training: bool,
}
impl<const D: usize> FractionalPool<D> {
    fn new(kernel: [usize; D], output: FractionalPoolOutput<D>, seed: u64) -> Result<Self> {
        if kernel.contains(&0) {
            return Err(invalid("fractional pooling kernel must be positive"));
        }
        checked_elements(&kernel)?;
        output.validate()?;
        Ok(Self {
            kernel,
            output,
            rng: RefCell::new(Rng::new(seed)),
            training: true,
        })
    }
    fn forward_with_indices(&self, input: &Tensor) -> Result<(Tensor, Tensor)> {
        let g = geometry(input, &self.kernel, self.output)?;
        let count = checked_elements(&[g.batch, g.channels, D])?;
        let mut rng = self.rng.borrow().clone();
        // Avoid rounding a generated sample to 1 in the low-precision dtype.
        let below_one = match input.dtype() {
            DType::F16 => 1. - 2f64.powi(-11),
            DType::BF16 => 1. - 2f64.powi(-8),
            DType::F32 => 1. - 2f64.powi(-24),
            _ => 1.,
        };
        let samples = Tensor::new_with_dtype(
            (0..count).map(|_| rng.uniform().min(below_one)).collect(),
            vec![g.batch, g.channels, D],
            input.dtype(),
        )?;
        let result = compute(input, self.kernel, self.output, &samples)?;
        *self.rng.borrow_mut() = rng;
        Ok(result)
    }
}
macro_rules! fractional_layer {
    ($name:ident,$d:literal) => {
        /// Seeded fractional pooling. Both train and eval advance the explicit
        /// RNG, as in PyTorch; fixed samples are supplied to a separate method.
        /// A failed forward leaves RNG state unchanged. Half intervals use the
        /// input dtype's arithmetic; invalid rounded intervals are rejected.
        #[derive(Debug)]
        pub struct $name {
            inner: FractionalPool<$d>,
        }
        impl $name {
            pub fn new(
                kernel: [usize; $d],
                output: FractionalPoolOutput<$d>,
                seed: u64,
            ) -> Result<Self> {
                Ok(Self {
                    inner: FractionalPool::new(kernel, output, seed)?,
                })
            }
            pub fn forward_with_indices(&self, input: &Tensor) -> Result<(Tensor, Tensor)> {
                self.inner.forward_with_indices(input)
            }
            pub fn kernel_size(&self) -> [usize; $d] {
                self.inner.kernel
            }
            pub fn output_spec(&self) -> FractionalPoolOutput<$d> {
                self.inner.output
            }
            pub fn forward_with_samples(
                &self,
                input: &Tensor,
                samples: &Tensor,
            ) -> Result<(Tensor, Tensor)> {
                compute(input, self.inner.kernel, self.inner.output, samples)
            }
        }
        impl Module for $name {
            fn forward(&self, input: &Tensor) -> Result<Tensor> {
                Ok(self.forward_with_indices(input)?.0)
            }
            fn parameters(&self) -> Vec<Tensor> {
                Vec::new()
            }
            fn rng_states(&self) -> Vec<(String, RngState)> {
                vec![("rng".into(), self.inner.rng.borrow().state_dict())]
            }
            fn load_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
                self.validate_rng_states(states)?;
                self.inner.rng.borrow_mut().load_state_dict(&states[0].1)
            }
            fn train(&mut self) {
                self.inner.training = true;
            }
            fn eval(&mut self) {
                self.inner.training = false;
            }
            fn is_training(&self) -> bool {
                self.inner.training
            }
        }
    };
}
fractional_layer!(FractionalMaxPool2d, 2);
fractional_layer!(FractionalMaxPool3d, 3);

/// Shuffle channel groups of `[N,C,...]` without changing any input values.
/// Supports every storage dtype, noncontiguous inputs and empty tensors.
pub fn channel_shuffle(input: &Tensor, groups: usize) -> Result<Tensor> {
    let shape = input.shape();
    if shape.len() < 3 || groups == 0 || !shape[1].is_multiple_of(groups) {
        return Err(invalid(
            "channel shuffle requires rank >= 3 and positive groups dividing C",
        ));
    }
    if input.numel() == 0 {
        return Ok(input.clone());
    }
    let spatial = checked_elements(&shape[2..])?;
    input
        .reshape(&[shape[0], groups, shape[1] / groups, spatial])?
        .transpose(1, 2)?
        .reshape(&shape)
}
#[derive(Clone, Copy, Debug)]
pub struct ChannelShuffle {
    groups: usize,
}
impl ChannelShuffle {
    pub fn groups(&self) -> usize {
        self.groups
    }

    pub fn new(groups: usize) -> Result<Self> {
        if groups == 0 {
            return Err(invalid("channel shuffle groups must be positive"));
        }
        Ok(Self { groups })
    }
}
impl Module for ChannelShuffle {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        channel_shuffle(input, self.groups)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
