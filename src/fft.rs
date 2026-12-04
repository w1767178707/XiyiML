//! Differentiable CPU Fourier transforms, using split real/imaginary tensors.
//!
//! This is an explicit complex wrapper over real floating tensors, not a new Tensor
//! dtype. Power-of-two transforms use radix two; other lengths use Bluestein's
//! convolution algorithm. Both paths have linear adjoints for higher AD. Half
//! storage uses the reference floating intermediates, without native half FFT kernels.
use crate::{DType, Error, Result, Tensor};
use std::collections::HashSet;

mod complex_ops;

#[derive(Clone, Debug)]
pub struct ComplexTensor {
    real: Tensor,
    imag: Tensor,
}
impl ComplexTensor {
    pub fn new(real: Tensor, imag: Tensor) -> Result<Self> {
        if !real.dtype().is_floating()
            || real.dtype() != imag.dtype()
            || real.shape() != imag.shape()
        {
            return Err(Error::InvalidArgument(
                "complex components need matching floating shapes and dtypes".into(),
            ));
        }
        Ok(Self { real, imag })
    }
    pub fn from_real(real: &Tensor) -> Result<Self> {
        Self::new(real.clone(), real.zeros_like()?)
    }
    pub fn real(&self) -> &Tensor {
        &self.real
    }
    pub fn imag(&self) -> &Tensor {
        &self.imag
    }
    pub fn shape(&self) -> Vec<usize> {
        self.real.shape()
    }
    pub fn dtype(&self) -> DType {
        self.real.dtype()
    }
    pub fn conj(&self) -> Result<Self> {
        Self::new(self.real.clone(), self.imag.neg()?)
    }
    pub fn add(&self, other: &Self) -> Result<Self> {
        self.check_dtype(other)?;
        Self::new(self.real.add(&other.real)?, self.imag.add(&other.imag)?)
    }
    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.check_dtype(other)?;
        Self::new(self.real.sub(&other.real)?, self.imag.sub(&other.imag)?)
    }
    pub fn mul(&self, other: &Self) -> Result<Self> {
        self.check_dtype(other)?;
        Self::new(
            self.real
                .mul(&other.real)?
                .sub(&self.imag.mul(&other.imag)?)?,
            self.real
                .mul(&other.imag)?
                .add(&self.imag.mul(&other.real)?)?,
        )
    }
    pub fn div(&self, other: &Self) -> Result<Self> {
        self.check_dtype(other)?;
        let scales = other
            .real
            .data()
            .iter()
            .zip(other.imag.data())
            .map(|(a, b)| {
                let scale = a.abs().max(b.abs());
                if scale == 0.0 { 1.0 } else { scale }
            })
            .collect();
        let scales = Tensor::new_with_dtype(scales, other.shape(), other.dtype())?;
        let br = other.real.div(&scales)?;
        let bi = other.imag.div(&scales)?;
        let ar = self.real.div(&scales)?;
        let ai = self.imag.div(&scales)?;
        let denominator = br.square()?.add(&bi.square()?)?;
        Self::new(
            ar.mul(&br)?.add(&ai.mul(&bi)?)?.div(&denominator)?,
            ai.mul(&br)?.sub(&ar.mul(&bi)?)?.div(&denominator)?,
        )
    }
    pub fn scale(&self, scale: f64) -> Result<Self> {
        Self::new(self.real.scale(scale)?, self.imag.scale(scale)?)
    }
    pub fn abs_square(&self) -> Result<Tensor> {
        self.real.square()?.add(&self.imag.square()?)
    }
    pub fn abs(&self) -> Result<Tensor> {
        let real = self.real.data();
        let imag = self.imag.data();
        let norm: Vec<_> = real.iter().zip(&imag).map(|(&a, &b)| a.hypot(b)).collect();
        if !crate::tensor::is_grad_enabled()
            || !(self.real.requires_grad() || self.imag.requires_grad())
        {
            return Tensor::new_with_dtype(norm, self.shape(), self.dtype());
        }
        let dr: Vec<_> = real
            .iter()
            .zip(&norm)
            .map(|(&v, &n)| if n == 0.0 { 0.0 } else { v / n })
            .collect();
        let di: Vec<_> = imag
            .iter()
            .zip(&norm)
            .map(|(&v, &n)| if n == 0.0 { 0.0 } else { v / n })
            .collect();
        let nonzero = Tensor::new_with_dtype(
            norm.iter().map(|&n| f64::from(n != 0.0)).collect(),
            self.shape(),
            self.dtype(),
        )?;
        let zero = nonzero.neg()?.add_scalar(1.0)?;
        let input = self.clone();
        Tensor::operation_with_dtype(
            norm,
            self.shape(),
            self.dtype(),
            vec![self.real.clone(), self.imag.clone()],
            move |g| {
                Ok(vec![
                    g.iter().zip(&dr).map(|(g, d)| g * d).collect(),
                    g.iter().zip(&di).map(|(g, d)| g * d).collect(),
                ])
            },
        )
        .map(|out| {
            out.with_graph_backward(move |g| {
                let denominator = input.abs()?.add(&zero)?;
                let scale = g.div(&denominator)?.mul(&nonzero)?;
                Ok(vec![scale.mul(&input.real)?, scale.mul(&input.imag)?])
            })
        })
    }
    pub fn exp(&self) -> Result<Self> {
        let magnitude = self.real.exp()?;
        Self::new(
            magnitude.mul(&self.imag.cos()?)?,
            magnitude.mul(&self.imag.sin()?)?,
        )
    }
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        self.check_dtype(other)?;
        Self::new(
            self.real
                .matmul(&other.real)?
                .sub(&self.imag.matmul(&other.imag)?)?,
            self.real
                .matmul(&other.imag)?
                .add(&self.imag.matmul(&other.real)?)?,
        )
    }
    pub fn sum(&self) -> Result<Self> {
        Self::new(self.real.sum()?, self.imag.sum()?)
    }
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        Self::new(self.real.reshape(shape)?, self.imag.reshape(shape)?)
    }
    pub fn detach(&self) -> Self {
        Self {
            real: self.real.detach(),
            imag: self.imag.detach(),
        }
    }
    fn check_dtype(&self, other: &Self) -> Result<()> {
        if self.dtype() != other.dtype() {
            return Err(Error::InvalidArgument(
                "complex operation requires matching dtypes".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FftNorm {
    /// Forward is unnormalized, inverse divides by the transform length.
    #[default]
    Backward,
    /// Forward divides by the transform length, inverse is unnormalized.
    Forward,
    Ortho,
}
impl FftNorm {
    fn scale(self, n: usize, inverse: bool) -> f64 {
        match self {
            Self::Backward if inverse => 1.0 / n as f64,
            Self::Forward if !inverse => 1.0 / n as f64,
            Self::Ortho => 1.0 / (n as f64).sqrt(),
            _ => 1.0,
        }
    }
    fn swapped(self) -> Self {
        match self {
            Self::Backward => Self::Forward,
            Self::Forward => Self::Backward,
            Self::Ortho => Self::Ortho,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct C {
    re: f64,
    im: f64,
}
impl C {
    fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }
    fn sub(self, other: Self) -> Self {
        Self {
            re: self.re - other.re,
            im: self.im - other.im,
        }
    }
    fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }
    fn scale(self, scale: f64) -> Self {
        Self {
            re: self.re * scale,
            im: self.im * scale,
        }
    }
    fn phase(angle: f64) -> Self {
        Self {
            re: angle.cos(),
            im: angle.sin(),
        }
    }
}
fn radix_two(values: &mut [C], inverse: bool) {
    let n = values.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            values.swap(i, j);
        }
    }
    let mut width = 2;
    while width <= n {
        let root = C::phase(
            if inverse {
                std::f64::consts::TAU
            } else {
                -std::f64::consts::TAU
            } / width as f64,
        );
        for block in values.chunks_exact_mut(width) {
            let mut phase = C { re: 1.0, im: 0.0 };
            for k in 0..width / 2 {
                let left = block[k];
                let right = block[k + width / 2].mul(phase);
                block[k] = left.add(right);
                block[k + width / 2] = left.sub(right);
                phase = phase.mul(root);
            }
        }
        if width == n {
            break;
        }
        width *= 2;
    }
}
fn line_fft(values: &mut [C], inverse: bool) -> Result<()> {
    let n = values.len();
    if n.is_power_of_two() {
        radix_two(values, inverse);
        return Ok(());
    }
    let double = n
        .checked_mul(2)
        .ok_or_else(|| Error::InvalidShape("FFT length overflow".into()))?;
    let size = double
        .checked_sub(1)
        .and_then(usize::checked_next_power_of_two)
        .filter(|&m| m <= isize::MAX as usize / size_of::<C>())
        .ok_or_else(|| Error::InvalidShape("Bluestein workspace overflow".into()))?;
    let sign = if inverse { 1.0 } else { -1.0 };
    let chirp: Vec<_> = (0..n)
        .map(|i| {
            let square = (i as u128 * i as u128) % double as u128;
            C::phase(sign * std::f64::consts::PI * square as f64 / n as f64)
        })
        .collect();
    let mut a = vec![C::default(); size];
    let mut b = vec![C::default(); size];
    for i in 0..n {
        a[i] = values[i].mul(chirp[i]);
        let conjugate = C {
            re: chirp[i].re,
            im: -chirp[i].im,
        };
        b[i] = conjugate;
        if i != 0 {
            b[size - i] = conjugate;
        }
    }
    radix_two(&mut a, false);
    radix_two(&mut b, false);
    for (a, b) in a.iter_mut().zip(b) {
        *a = a.mul(b);
    }
    radix_two(&mut a, true);
    for i in 0..n {
        values[i] = a[i].mul(chirp[i]).scale(1.0 / size as f64);
    }
    Ok(())
}
fn axis(dim: isize, rank: usize) -> Result<usize> {
    let a = if dim < 0 { rank as isize + dim } else { dim };
    if a < 0 || a as usize >= rank {
        return Err(Error::InvalidShape("FFT axis outside tensor rank".into()));
    }
    Ok(a as usize)
}
fn resize(input: &Tensor, a: usize, n: usize) -> Result<Tensor> {
    if n == 0 {
        return Err(Error::InvalidShape(
            "FFT transform length must be positive".into(),
        ));
    }
    let old = input.shape()[a];
    if old == n {
        return Ok(input.clone());
    }
    if old >= n {
        return input.narrow(a, 0, n);
    }
    let mut shape = input.shape();
    shape[a] = n - old;
    Tensor::concat(
        &[input.clone(), Tensor::full(&shape, 0.0, input.dtype())?],
        a,
    )
}
fn raw_transform(
    real: &[f64],
    imag: &[f64],
    shape: &[usize],
    a: usize,
    inverse: bool,
    scale: f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut out_real = vec![0.0; real.len()];
    let mut out_imag = vec![0.0; real.len()];
    if real.is_empty() {
        return Ok((out_real, out_imag));
    }
    let n = shape[a];
    let inner: usize = shape[a + 1..].iter().product();
    let outer: usize = shape[..a].iter().product();
    let mut line = vec![C::default(); n];
    for o in 0..outer {
        for j in 0..inner {
            for (k, v) in line.iter_mut().enumerate() {
                let at = (o * n + k) * inner + j;
                *v = C {
                    re: real[at],
                    im: imag[at],
                };
            }
            line_fft(&mut line, inverse)?;
            for (k, v) in line.iter().enumerate() {
                let at = (o * n + k) * inner + j;
                out_real[at] = v.re * scale;
                out_imag[at] = v.im * scale;
            }
        }
    }
    Ok((out_real, out_imag))
}
fn transform(input: &ComplexTensor, a: usize, inverse: bool, scale: f64) -> Result<ComplexTensor> {
    let shape = input.shape();
    let (real, imag) = raw_transform(
        &input.real.data(),
        &input.imag.data(),
        &shape,
        a,
        inverse,
        scale,
    )?;
    let make = |data: Vec<f64>, imaginary_output: bool| {
        let numeric_shape = shape.clone();
        let graph_shape = shape.clone();
        Tensor::operation_with_dtype(
            data,
            shape.clone(),
            input.dtype(),
            vec![input.real.clone(), input.imag.clone()],
            move |g| {
                let zero = vec![0.0; g.len()];
                let (r, i) = if imaginary_output {
                    raw_transform(&zero, g, &numeric_shape, a, !inverse, scale)?
                } else {
                    raw_transform(g, &zero, &numeric_shape, a, !inverse, scale)?
                };
                Ok(vec![r, i])
            },
        )
        .map(|out| {
            out.with_graph_backward(move |g| {
                let zero = Tensor::full(&graph_shape, 0.0, g.dtype())?;
                let z = if imaginary_output {
                    ComplexTensor::new(zero, g.clone())?
                } else {
                    ComplexTensor::new(g.clone(), zero)?
                };
                let adjoint = transform(&z, a, !inverse, scale)?;
                Ok(vec![adjoint.real, adjoint.imag])
            })
        })
    };
    ComplexTensor::new(make(real, false)?, make(imag, true)?)
}
fn fft_impl(
    input: &ComplexTensor,
    n: Option<usize>,
    dim: isize,
    norm: FftNorm,
    inverse: bool,
) -> Result<ComplexTensor> {
    let a = axis(dim, input.real.ndim())?;
    let n = n.unwrap_or(input.shape()[a]);
    let resized = ComplexTensor::new(resize(&input.real, a, n)?, resize(&input.imag, a, n)?)?;
    transform(&resized, a, inverse, norm.scale(n, inverse))
}
pub fn fft(
    input: &ComplexTensor,
    n: Option<usize>,
    dim: isize,
    norm: FftNorm,
) -> Result<ComplexTensor> {
    fft_impl(input, n, dim, norm, false)
}
pub fn ifft(
    input: &ComplexTensor,
    n: Option<usize>,
    dim: isize,
    norm: FftNorm,
) -> Result<ComplexTensor> {
    fft_impl(input, n, dim, norm, true)
}
pub fn rfft(input: &Tensor, n: Option<usize>, dim: isize, norm: FftNorm) -> Result<ComplexTensor> {
    let a = axis(dim, input.ndim())?;
    let result = fft(&ComplexTensor::from_real(input)?, n, dim, norm)?;
    let count = result.shape()[a] / 2 + 1;
    ComplexTensor::new(
        result.real.narrow(a, 0, count)?,
        result.imag.narrow(a, 0, count)?,
    )
}
pub fn irfft(input: &ComplexTensor, n: Option<usize>, dim: isize, norm: FftNorm) -> Result<Tensor> {
    let a = axis(dim, input.real.ndim())?;
    let n = match n {
        Some(n) => n,
        None => input.shape()[a]
            .checked_sub(1)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| Error::InvalidShape("inverse real FFT length overflow".into()))?,
    };
    if n == 0 {
        return Err(Error::InvalidShape(
            "inverse real FFT needs a positive output length".into(),
        ));
    }
    let half = n / 2 + 1;
    let real = resize(&input.real, a, half)?;
    let imag = resize(&input.imag, a, half)?;
    // DC and even-length Nyquist imaginary components are ignored, including
    // nonfinite values. Multiplication by zero would incorrectly propagate NaN.
    let mut endpoint_shape = real.shape();
    endpoint_shape[a] = 1;
    let zero = Tensor::full(&endpoint_shape, 0.0, input.dtype())?;
    let interior = half - 1 - usize::from(n.is_multiple_of(2));
    let mut parts = vec![zero.clone(), imag.narrow(a, 1, interior)?];
    if n.is_multiple_of(2) {
        parts.push(zero);
    }
    let imag = Tensor::concat(&parts, a)?;
    let mirror: Vec<_> = (1..=(n - 1) / 2).rev().collect();
    let reflected_real = real.index_select(a as isize, &mirror)?;
    let reflected_imag = imag.index_select(a as isize, &mirror)?.neg()?;
    let full = ComplexTensor::new(
        Tensor::concat(&[real, reflected_real], a)?,
        Tensor::concat(&[imag, reflected_imag], a)?,
    )?;
    Ok(ifft(&full, None, dim, norm)?.real)
}

fn dimensions(rank: usize, sizes: Option<&[usize]>, dims: Option<&[isize]>) -> Result<Vec<usize>> {
    let dims = match dims {
        Some(dims) => dims.to_vec(),
        None => {
            let count = sizes.map_or(rank, <[usize]>::len);
            if count > rank {
                return Err(Error::InvalidShape("more FFT sizes than dimensions".into()));
            }
            (rank - count..rank).map(|a| a as isize).collect()
        }
    };
    if sizes.is_some_and(|s| s.len() != dims.len() || s.contains(&0)) {
        return Err(Error::InvalidShape(
            "FFT sizes must be positive and match dimensions".into(),
        ));
    }
    let axes = dims
        .iter()
        .map(|&d| axis(d, rank))
        .collect::<Result<Vec<_>>>()?;
    if axes.iter().collect::<HashSet<_>>().len() != axes.len() {
        return Err(Error::InvalidArgument(
            "FFT dimensions must be unique".into(),
        ));
    }
    Ok(axes)
}
fn fftn_impl(
    input: &ComplexTensor,
    sizes: Option<&[usize]>,
    dims: Option<&[isize]>,
    norm: FftNorm,
    inverse: bool,
) -> Result<ComplexTensor> {
    let axes = dimensions(input.real.ndim(), sizes, dims)?;
    let mut result = input.clone();
    for (index, &a) in axes.iter().enumerate() {
        result = fft_impl(&result, sizes.map(|s| s[index]), a as isize, norm, inverse)?;
    }
    Ok(result)
}
pub fn fftn(
    input: &ComplexTensor,
    sizes: Option<&[usize]>,
    dims: Option<&[isize]>,
    norm: FftNorm,
) -> Result<ComplexTensor> {
    fftn_impl(input, sizes, dims, norm, false)
}
pub fn ifftn(
    input: &ComplexTensor,
    sizes: Option<&[usize]>,
    dims: Option<&[isize]>,
    norm: FftNorm,
) -> Result<ComplexTensor> {
    fftn_impl(input, sizes, dims, norm, true)
}
pub fn fft2(
    input: &ComplexTensor,
    sizes: Option<&[usize]>,
    norm: FftNorm,
) -> Result<ComplexTensor> {
    fftn(input, sizes, Some(&[-2, -1]), norm)
}
pub fn ifft2(
    input: &ComplexTensor,
    sizes: Option<&[usize]>,
    norm: FftNorm,
) -> Result<ComplexTensor> {
    ifftn(input, sizes, Some(&[-2, -1]), norm)
}
pub fn rfftn(
    input: &Tensor,
    sizes: Option<&[usize]>,
    dims: Option<&[isize]>,
    norm: FftNorm,
) -> Result<ComplexTensor> {
    let axes = dimensions(input.ndim(), sizes, dims)?;
    let Some((&last, others)) = axes.split_last() else {
        return Err(Error::InvalidArgument(
            "real FFT needs at least one dimension".into(),
        ));
    };
    let mut result = rfft(input, sizes.map(|s| s[s.len() - 1]), last as isize, norm)?;
    for (i, &a) in others.iter().enumerate() {
        result = fft(&result, sizes.map(|s| s[i]), a as isize, norm)?;
    }
    Ok(result)
}
pub fn irfftn(
    input: &ComplexTensor,
    sizes: Option<&[usize]>,
    dims: Option<&[isize]>,
    norm: FftNorm,
) -> Result<Tensor> {
    let axes = dimensions(input.real.ndim(), sizes, dims)?;
    let Some((&last, others)) = axes.split_last() else {
        return Err(Error::InvalidArgument(
            "inverse real FFT needs at least one dimension".into(),
        ));
    };
    let mut result = input.clone();
    for (i, &a) in others.iter().enumerate() {
        result = ifft(&result, sizes.map(|s| s[i]), a as isize, norm)?;
    }
    irfft(&result, sizes.map(|s| s[s.len() - 1]), last as isize, norm)
}
pub fn rfft2(input: &Tensor, sizes: Option<&[usize]>, norm: FftNorm) -> Result<ComplexTensor> {
    rfftn(input, sizes, Some(&[-2, -1]), norm)
}
pub fn irfft2(input: &ComplexTensor, sizes: Option<&[usize]>, norm: FftNorm) -> Result<Tensor> {
    irfftn(input, sizes, Some(&[-2, -1]), norm)
}
pub fn hfft(input: &ComplexTensor, n: Option<usize>, dim: isize, norm: FftNorm) -> Result<Tensor> {
    irfft(&input.conj()?, n, dim, norm.swapped())
}
pub fn ihfft(input: &Tensor, n: Option<usize>, dim: isize, norm: FftNorm) -> Result<ComplexTensor> {
    rfft(input, n, dim, norm.swapped())?.conj()
}
/// Multi-dimensional transform of a Hermitian signal, with its final selected
/// dimension stored one-sided. Omitted final length assumes an even signal.
pub fn hfftn(
    input: &ComplexTensor,
    sizes: Option<&[usize]>,
    dims: Option<&[isize]>,
    norm: FftNorm,
) -> Result<Tensor> {
    irfftn(&input.conj()?, sizes, dims, norm.swapped())
}
pub fn ihfftn(
    input: &Tensor,
    sizes: Option<&[usize]>,
    dims: Option<&[isize]>,
    norm: FftNorm,
) -> Result<ComplexTensor> {
    rfftn(input, sizes, dims, norm.swapped())?.conj()
}
pub fn hfft2(input: &ComplexTensor, sizes: Option<&[usize]>, norm: FftNorm) -> Result<Tensor> {
    hfftn(input, sizes, Some(&[-2, -1]), norm)
}
pub fn ihfft2(input: &Tensor, sizes: Option<&[usize]>, norm: FftNorm) -> Result<ComplexTensor> {
    ihfftn(input, sizes, Some(&[-2, -1]), norm)
}
pub fn fftfreq(n: usize, spacing: f64, dtype: DType) -> Result<Tensor> {
    frequencies(n, spacing, dtype, false)
}
pub fn rfftfreq(n: usize, spacing: f64, dtype: DType) -> Result<Tensor> {
    frequencies(n, spacing, dtype, true)
}
fn frequencies(n: usize, spacing: f64, dtype: DType, real: bool) -> Result<Tensor> {
    if n == 0 || !spacing.is_finite() || spacing == 0.0 || !dtype.is_floating() {
        return Err(Error::InvalidArgument(
            "FFT frequencies need positive n, finite nonzero spacing and floating dtype".into(),
        ));
    }
    let len = if real { n / 2 + 1 } else { n };
    if len > isize::MAX as usize / size_of::<f64>() {
        return Err(Error::InvalidShape(
            "FFT frequency output size overflows".into(),
        ));
    }
    let data = (0..len)
        .map(|i| {
            let k = if !real && i >= n.div_ceil(2) {
                i as f64 - n as f64
            } else {
                i as f64
            };
            k / n as f64 / spacing
        })
        .collect();
    Tensor::new_with_dtype(data, vec![len], dtype)
}
fn shift(input: &Tensor, dims: Option<&[isize]>, inverse: bool) -> Result<Tensor> {
    let axes = dimensions(input.ndim(), None, dims)?;
    let mut result = input.clone();
    for a in axes {
        let n = result.shape()[a];
        if n == 0 {
            continue;
        }
        let start = if inverse { n / 2 } else { n.div_ceil(2) };
        result = Tensor::concat(
            &[
                result.narrow(a, start, n - start)?,
                result.narrow(a, 0, start)?,
            ],
            a,
        )?;
    }
    Ok(result)
}
pub fn fftshift(input: &Tensor, dims: Option<&[isize]>) -> Result<Tensor> {
    shift(input, dims, false)
}
pub fn ifftshift(input: &Tensor, dims: Option<&[isize]>) -> Result<Tensor> {
    shift(input, dims, true)
}
