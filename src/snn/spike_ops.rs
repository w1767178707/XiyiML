//! Spike quantization, binary sequences and event-driven linear and convolution layers.
mod conv;
use super::storage_scalar;
pub use crate::quantization::{FakeQuantize, QuantizationParams, QuantizedDType, fake_quantize};
use crate::{
    DType, Error, Result, Tensor, amp, func, is_grad_enabled,
    nn::{self, Module},
};
pub use conv::{
    SpikeConv, SpikeConv1d, SpikeConv2d, SpikeConv3d, spike_conv1d, spike_conv2d, spike_conv3d,
};

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}
fn ste(x: &Tensor, f: impl Fn(f64) -> f64) -> Result<Tensor> {
    if !x.dtype().is_floating() {
        return Err(invalid(
            "straight-through quantization requires floating input",
        ));
    }
    let dtype = x.dtype();
    let mut data = x.data();
    for v in &mut data {
        *v = f(*v);
        if !dtype.can_represent_finite(*v) {
            return Err(invalid("quantization result is nonfinite or exceeds dtype"));
        }
    }
    Tensor::operation_with_graph(
        data,
        x.shape(),
        vec![x.clone()],
        |g| Ok(vec![g.to_vec()]),
        |g| Ok(vec![g.clone()]),
    )
}
pub fn round(x: &Tensor) -> Result<Tensor> {
    ste(x, f64::round_ties_even)
}
pub fn ceil(x: &Tensor) -> Result<Tensor> {
    ste(x, f64::ceil)
}
pub fn floor(x: &Tensor) -> Result<Tensor> {
    ste(x, f64::floor)
}
pub fn clamp(x: &Tensor, min: f64, max: f64) -> Result<Tensor> {
    if !x.dtype().is_floating() || min > max {
        return Err(invalid("expected floating activations and ordered bounds"));
    }
    x.clamp(
        storage_scalar(min, x.dtype()),
        storage_scalar(max, x.dtype()),
    )
}
pub fn step_quantize(x: &Tensor, step: f64) -> Result<Tensor> {
    let step = if x.dtype() == DType::F64 {
        step
    } else {
        f64::from(step as f32)
    };
    if !step.is_finite() || step <= 0. {
        return Err(invalid("quantization step must be finite and positive"));
    }
    let dtype = x.dtype();
    ste(x, |v| {
        storage_scalar(v / step, dtype).round_ties_even() * step
    })
}
/// Uniform levels on `[0,1]`, without implicit saturation.
pub fn k_bit_quantize(x: &Tensor, bits: u8) -> Result<Tensor> {
    let max = match x.dtype() {
        DType::F64 => 53,
        DType::F32 => 24,
        DType::F16 => 11,
        DType::BF16 => 8,
        _ => 0,
    };
    if bits == 0 || bits > max {
        return Err(invalid("bit count exceeds floating precision or is zero"));
    }
    let levels = ((1u64 << bits) - 1) as f64;
    let dtype = x.dtype();
    ste(x, |v| {
        storage_scalar(v * levels, dtype).round_ties_even() / levels
    })
}
pub use super::quantize::clamp_by_linear;

/// Detached row-major bitstream. The first element occupies the least significant bit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedSpikes {
    bytes: Vec<u8>,
    shape: Vec<usize>,
    dtype: DType,
}
impl PackedSpikes {
    pub fn pack(x: &Tensor) -> Result<Self> {
        fn encode<T: Copy + PartialEq + From<u8>>(values: &[T]) -> Result<Vec<u8>> {
            let mut bytes = Vec::with_capacity(values.len().div_ceil(8));
            let mut bad = false;
            let mut push = |chunk: &[T; 8]| {
                let mut byte = 0;
                for (i, &value) in chunk.iter().enumerate() {
                    let spike = value == T::from(1);
                    bad |= (value != T::from(0)) & !spike;
                    byte |= u8::from(spike) << i;
                }
                bytes.push(byte);
            };
            let (chunks, tail) = values.as_chunks::<8>();
            chunks.iter().for_each(&mut push);
            if !tail.is_empty() {
                let mut last = [T::from(0); 8];
                last[..tail.len()].copy_from_slice(tail);
                push(&last);
            }
            if bad {
                return Err(invalid("spike packing requires binary data"));
            }
            Ok(bytes)
        }
        let bytes = match x.dtype() {
            DType::F32 | DType::F64 => x.cpu_read(encode, encode)??,
            _ => encode(&x.data())?,
        };
        Self::from_bytes(bytes, x.shape(), x.dtype())
    }
    pub fn from_bytes(bytes: Vec<u8>, shape: Vec<usize>, dtype: DType) -> Result<Self> {
        if shape.len() > 32 {
            return Err(invalid("spike rank exceeds tensor rank limit"));
        }
        let n = shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .filter(|&n| n <= isize::MAX as usize / 8)
            .ok_or_else(|| invalid("spike shape overflow"))?;
        if bytes.len() != n.div_ceil(8)
            || (!n.is_multiple_of(8) && bytes[bytes.len() - 1] >> (n % 8) != 0)
        {
            return Err(invalid("invalid spike bitstream length or nonzero padding"));
        }
        Ok(Self {
            bytes,
            shape,
            dtype,
        })
    }
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn count(&self) -> usize {
        let (words, tail) = self.bytes.as_chunks::<8>();
        words
            .iter()
            .map(|&word| u64::from_ne_bytes(word).count_ones() as usize)
            .sum::<usize>()
            + tail.iter().map(|b| b.count_ones() as usize).sum::<usize>()
    }
    fn events(&self) -> impl Iterator<Item = usize> + '_ {
        self.bytes.iter().enumerate().flat_map(|(byte, &bits)| {
            let mut bits = bits;
            std::iter::from_fn(move || {
                if bits == 0 {
                    return None;
                }
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                Some(byte * 8 + i)
            })
        })
    }
    pub fn unpack(&self) -> Result<Tensor> {
        self.unpack_as(self.dtype)
    }
    fn unpack_as(&self, dtype: DType) -> Result<Tensor> {
        fn expand<T: From<u8>>(bytes: &[u8], size: usize) -> Vec<T> {
            let mut data = Vec::with_capacity(bytes.len() * 8);
            for &byte in bytes {
                data.extend(std::array::from_fn::<_, 8, _>(|i| T::from((byte >> i) & 1)));
            }
            data.truncate(size);
            data
        }
        let n = self.shape.iter().product();
        if dtype == DType::F32 {
            return Tensor::from_f32_values(expand(&self.bytes, n), self.shape.clone());
        }
        Tensor::new_with_dtype(expand(&self.bytes, n), self.shape.clone(), dtype)
    }
    /// Project packed spikes in the weight dtype, preserving weight and bias gradients.
    pub fn linear(&self, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
        linear(Source::Bits(self), w, b)
    }
}

#[derive(Clone, Copy)]
enum Source<'a> {
    Input(&'a Tensor),
    Bits(&'a PackedSpikes),
}
impl Source<'_> {
    fn materialize(self, dtype: DType) -> Result<Tensor> {
        match self {
            Self::Input(x) => Ok(x.clone()),
            Self::Bits(x) => x.unpack_as(dtype),
        }
    }
}

fn geometry(input: &[usize], w: &Tensor, b: Option<&Tensor>) -> Result<(usize, usize, Vec<usize>)> {
    let size = w.shape();
    if size.len() != 2
        || size.contains(&0)
        || !w.dtype().is_floating()
        || input.last() != Some(&size[1])
        || b.is_some_and(|t| t.shape() != [size[0]] || t.dtype() != w.dtype())
    {
        return Err(invalid(
            "expected [...,in] spikes, floating [out,in] weights and optional matching [out] bias",
        ));
    }
    let mut shape = input.to_vec();
    *shape.last_mut().unwrap() = size[0];
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .filter(|&n| n <= isize::MAX as usize / 8)
        .ok_or_else(|| invalid("spike linear shape overflow"))?;
    Ok((size[1], size[0], shape))
}
fn add_bias(data: &mut [f64], bias: Option<&[f64]>, dtype: DType) {
    if let Some(b) = bias {
        for row in data.chunks_exact_mut(b.len()) {
            for (v, &offset) in row.iter_mut().zip(b) {
                *v = storage_scalar(*v, dtype) + offset;
            }
        }
    }
}

fn binary(x: &Tensor) -> Result<Vec<f64>> {
    let data = x.data();
    if data
        .iter()
        .fold(false, |bad, &v| bad | ((v != 0.) & (v != 1.)))
    {
        return Err(invalid("expected binary spikes"));
    }
    Ok(data)
}

fn stream_events<T: Copy + Into<f64>>(
    weights: &[T],
    bits: &PackedSpikes,
    rows: usize,
    k: usize,
    n: usize,
) -> Option<Vec<f64>> {
    if weights.iter().any(|&v| !v.into().is_finite()) {
        return None;
    }
    let mut out = vec![0.; rows * n];
    for event in bits.events() {
        let start = event / k * n;
        let column = event % k;
        for (dst, filter) in out[start..start + n]
            .iter_mut()
            .zip(weights.chunks_exact(k))
        {
            *dst += filter[column].into();
        }
    }
    Some(out)
}

fn project_rows<T: Copy + Into<f64>>(
    weights: &[T],
    k: usize,
    n: usize,
    events: &[usize],
    offsets: &[usize],
) -> Option<Vec<f64>> {
    if weights
        .iter()
        .fold(false, |bad, &v| bad | !v.into().is_finite())
    {
        return None;
    }
    let mut out = vec![0.; (offsets.len() - 1) * n];
    // Transpose a small panel only when columns are reused. Each output still
    // accumulates spikes in input order with the original F64 precision.
    const LANES: usize = 8;
    let mut tail = 0;
    if n >= LANES && events.len() / k >= 4 && k <= 262_144 {
        let mut columns = vec![[0.; LANES]; k];
        for block in weights.chunks_exact(k * LANES) {
            for (i, filter) in block.chunks_exact(k).enumerate() {
                for (column, &w) in columns.iter_mut().zip(filter) {
                    column[i] = w.into();
                }
            }
            for (output, bounds) in out.chunks_exact_mut(n).zip(offsets.windows(2)) {
                let mut sum = [0.; LANES];
                for &i in &events[bounds[0]..bounds[1]] {
                    for (y, &w) in sum.iter_mut().zip(&columns[i]) {
                        *y += w;
                    }
                }
                output[tail..tail + LANES].copy_from_slice(&sum);
            }
            tail += LANES;
        }
    }
    if tail < n {
        let filters = &weights[tail * k..];
        for (output, bounds) in out.chunks_exact_mut(n).zip(offsets.windows(2)) {
            let active = &events[bounds[0]..bounds[1]];
            if active.is_empty() {
                continue;
            }
            for (dst, row) in output[tail..].iter_mut().zip(filters.chunks_exact(k)) {
                *dst = active.iter().fold(0., |acc, &i| acc + row[i].into());
            }
        }
    }
    Some(out)
}

// Unlike dW, dX includes every silent site. Reuse each contiguous weight row
// across four samples without changing the reduction order of any element.
fn input_gradient(g: &[f64], weights: &[f64], k: usize, n: usize) -> Vec<f64> {
    let rows = g.len() / n;
    let mut dx = vec![0.; rows * k];
    let compute = |g: &[f64], dx: &mut [f64]| {
        for (seed, tile) in g.chunks(4 * n).zip(dx.chunks_mut(4 * k)) {
            if tile.len() < 4 * k {
                for (row, dst) in seed.chunks_exact(n).zip(tile.chunks_exact_mut(k)) {
                    for (&v, filter) in row.iter().zip(weights.chunks_exact(k)) {
                        for (x, &w) in dst.iter_mut().zip(filter) {
                            *x += v * w;
                        }
                    }
                }
                continue;
            }
            let (a, tail) = tile.split_at_mut(k);
            let (b, tail) = tail.split_at_mut(k);
            let (c, d) = tail.split_at_mut(k);
            for (j, filter) in weights.chunks_exact(k).enumerate() {
                let (u, v, s, t) = (seed[j], seed[n + j], seed[2 * n + j], seed[3 * n + j]);
                for i in 0..k {
                    let w = filter[i];
                    a[i] += u * w;
                    b[i] += v * w;
                    c[i] += s * w;
                    d[i] += t * w;
                }
            }
        }
    };
    // Avoid spawning scoped workers for small projections. Each worker owns
    // independent rows, so no reduction across threads is necessary.
    let jobs = (g.len().saturating_mul(k) / 1_048_576).min(rows / 4).min(8);
    if jobs < 2 || crate::cpu::num_threads() < 2 {
        compute(g, &mut dx);
    } else {
        let workers = jobs.min(crate::cpu::num_threads());
        let group = rows.div_ceil(workers).next_multiple_of(4);
        std::thread::scope(|scope| {
            let mut chunks = g.chunks(group * n).zip(dx.chunks_mut(group * k));
            let (first, out) = chunks.next().expect("nonempty batch");
            for (seed, dst) in chunks {
                scope.spawn(move || compute(seed, dst));
            }
            compute(first, out);
        });
    }
    dx
}

/// Sparse projection with a dense input derivative, including at silent units.
pub fn spike_linear(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    linear(Source::Input(x), w, b)
}

fn linear(source: Source<'_>, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    let fallback = || func::linear(&source.materialize(w.dtype())?, w, b);
    let (input, packed, shape, data) = match source {
        Source::Input(x) => (Some(x), None, x.shape(), binary(x)?),
        Source::Bits(x) => (None, Some(x), x.shape.clone(), Vec::new()),
    };
    let (k, n, shape) = geometry(&shape, w, b)?;
    if input.is_some_and(|x| x.dtype() != w.dtype())
        || amp::is_autocast_enabled()
        || !matches!(w.dtype(), DType::F32 | DType::F64)
        || shape.contains(&0)
    {
        return fallback();
    }
    let rows = shape.iter().product::<usize>() / n;
    let (want_x, want_w, want_b) = (
        input.is_some_and(Tensor::requires_grad),
        w.requires_grad(),
        b.is_some_and(Tensor::requires_grad),
    );
    let training = is_grad_enabled() && (want_x || want_w || want_b);
    // Narrow projections never reuse a packed panel. Stream bits without an event list.
    if let Some(bits) = packed
        && !training
        && n < 8
    {
        let Some(mut out) = w.cpu_read(
            |weight| stream_events(weight, bits, rows, k, n),
            |weight| stream_events(weight, bits, rows, k, n),
        )?
        else {
            return fallback();
        };
        add_bias(&mut out, b.map(Tensor::data).as_deref(), w.dtype());
        return Tensor::new_with_dtype(out, shape, w.dtype());
    }
    let mut events = Vec::new();
    let mut offsets = Vec::with_capacity(rows + 1);
    offsets.push(0);
    if let Some(bits) = packed {
        for event in bits.events() {
            offsets.resize(event / k + 1, events.len());
            events.push(event % k);
        }
        offsets.resize(rows + 1, events.len());
    } else {
        for row in data.chunks_exact(k) {
            events.extend(
                row.iter()
                    .enumerate()
                    .filter_map(|(i, &v)| (v == 1.).then_some(i)),
            );
            offsets.push(events.len());
        }
    }
    drop(data);
    let Some(mut out) = w.cpu_read(
        |weight| project_rows(weight, k, n, &events, &offsets),
        |weight| project_rows(weight, k, n, &events, &offsets),
    )?
    else {
        return fallback();
    };
    add_bias(&mut out, b.map(Tensor::data).as_deref(), w.dtype());
    if !training {
        return Tensor::new_with_dtype(out, shape, w.dtype());
    }
    let weight = if want_x { w.data() } else { Vec::new() };
    let bias = b.is_some();
    let has_input = input.is_some();
    let (input, packed, weights) = (input.cloned(), packed.cloned(), w.clone());
    let mut parents = Vec::with_capacity(3);
    parents.extend(input.iter().cloned());
    parents.push(w.clone());
    parents.extend(b.cloned());
    Tensor::operation_with_optional_vjp(
        out,
        shape,
        w.dtype(),
        parents,
        move |g| {
            let dx = want_x.then(|| input_gradient(g, &weight, k, n));
            let mut dw = want_w.then(|| vec![0.; n * k]);
            let mut db = want_b.then(|| vec![0.; n]);
            if let Some(dw) = &mut dw {
                for (j, row) in dw.chunks_exact_mut(k).enumerate() {
                    for (seed, bounds) in g.chunks_exact(n).zip(offsets.windows(2)) {
                        let v = seed[j];
                        let active = &events[bounds[0]..bounds[1]];
                        if v.is_finite() {
                            for &i in active {
                                row[i] += v;
                            }
                        } else {
                            // The dense VJP includes 0 * Inf and 0 * NaN at silent sites.
                            for (i, dst) in row.iter_mut().enumerate() {
                                *dst += v * f64::from(active.binary_search(&i).is_ok());
                            }
                        }
                    }
                }
            }
            if let Some(db) = &mut db {
                for row in g.chunks_exact(n) {
                    for (a, &v) in db.iter_mut().zip(row) {
                        *a += v;
                    }
                }
            }
            let mut result = Vec::with_capacity(3);
            if has_input {
                result.push(dx);
            }
            result.push(dw);
            if bias {
                result.push(db);
            }
            Ok(result)
        },
        move |g| {
            let g = g.reshape(&[rows, n])?;
            let mut result = Vec::with_capacity(3);
            if let Some(input) = &input {
                result.push(
                    want_x
                        .then(|| g.matmul(&weights)?.reshape(&input.shape()))
                        .transpose()?,
                );
            }
            result.push(
                want_w
                    .then(|| {
                        let x = match &packed {
                            Some(bits) => bits.unpack_as(weights.dtype())?,
                            None => input.as_ref().unwrap().clone(),
                        };
                        g.transpose(0, 1)?.matmul(&x.reshape(&[rows, k])?)
                    })
                    .transpose()?,
            );
            if bias {
                result.push(want_b.then(|| g.sum_dim(0, false)).transpose()?);
            }
            Ok(result)
        },
    )
}

#[derive(Debug)]
pub struct SpikeLinear(pub nn::Linear);
impl Module for SpikeLinear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        spike_linear(x, &self.0.weight, self.0.bias.as_ref())
    }
    fn forward_with_state(&self, x: &Tensor, state: &func::FunctionalState<'_>) -> Result<Tensor> {
        let w = state.get("weight")?;
        if w.shape() != self.0.weight.shape() {
            return Err(invalid("spike linear weight shape changed"));
        }
        let bias = self
            .0
            .bias
            .as_ref()
            .map(|_| state.get("bias"))
            .transpose()?;
        spike_linear(x, w, bias)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.0.parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.0.named_parameters()
    }
}
