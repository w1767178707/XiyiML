//! Differentiable short-time Fourier transforms and real analysis windows.
//! Spectra use the explicit split [`ComplexTensor`] representation. Real windows
//! may require gradients; FFT, framing, overlap-add and envelope normalization
//! all preserve their derivative graphs. No numerical differentiation is used.
use crate::{
    DType, Error, Result, Tensor,
    fft::{self, ComplexTensor, FftNorm},
    nn::{PaddingMode, pad},
};

#[derive(Clone, Copy, Debug)]
pub struct StftOptions {
    pub n_fft: usize,
    pub hop_length: Option<usize>,
    pub win_length: Option<usize>,
    pub center: bool,
    pub pad_mode: PaddingMode,
    pub normalized: bool,
    pub onesided: bool,
}
impl StftOptions {
    pub fn new(n_fft: usize) -> Self {
        Self {
            n_fft,
            hop_length: None,
            win_length: None,
            center: true,
            pad_mode: PaddingMode::Reflect,
            normalized: false,
            onesided: true,
        }
    }
    fn lengths(&self, inverse: bool) -> Result<(usize, usize)> {
        let hop = self.hop_length.unwrap_or(self.n_fft / 4);
        let win = self.win_length.unwrap_or(self.n_fft);
        if self.n_fft == 0 || hop == 0 || win == 0 || win > self.n_fft || inverse && hop > win {
            return Err(Error::InvalidArgument("STFT requires positive n_fft/hop/win_length, win_length <= n_fft; ISTFT also requires hop <= win_length".into()));
        }
        size(&[self.n_fft])?;
        Ok((hop, win))
    }
    fn norm(&self) -> FftNorm {
        if self.normalized {
            FftNorm::Ortho
        } else {
            FftNorm::Backward
        }
    }
}
fn size(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d)
            .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
            .ok_or_else(|| Error::InvalidShape("signal tensor/workspace size overflow".into()))
    })
}
fn window_tensor(
    window: Option<&Tensor>,
    options: &StftOptions,
    dtype: DType,
    inverse: bool,
) -> Result<Tensor> {
    let (_, win) = options.lengths(inverse)?;
    let base = match window {
        Some(window) => {
            if window.shape() != [win]
                || window.dtype() != dtype
                || window.data().iter().any(|v| !v.is_finite())
            {
                return Err(Error::InvalidArgument("STFT window must be a finite real floating vector matching win_length and input dtype".into()));
            }
            window.clone()
        }
        None => Tensor::full(&[win], 1.0, dtype)?,
    };
    let left = (options.n_fft - win) / 2;
    let right = options.n_fft - win - left;
    if left == 0 && right == 0 {
        return Ok(base);
    }
    Tensor::concat(
        &[
            Tensor::full(&[left], 0.0, dtype)?,
            base,
            Tensor::full(&[right], 0.0, dtype)?,
        ],
        0,
    )
}
fn as_batch(input: &Tensor) -> Result<(Tensor, bool)> {
    if !input.dtype().is_floating() || !(input.ndim() == 1 || input.ndim() == 2) {
        return Err(Error::InvalidShape(
            "STFT input must be a real vector or batch matrix".into(),
        ));
    }
    if input.ndim() == 1 {
        Ok((input.unsqueeze(0)?, true))
    } else {
        Ok((input.clone(), false))
    }
}
fn frame(input: &Tensor, options: &StftOptions) -> Result<(Tensor, bool)> {
    let (hop, _) = options.lengths(false)?;
    let (mut input, unbatched) = as_batch(input)?;
    if options.center {
        let padding = isize::try_from(options.n_fft / 2)
            .map_err(|_| Error::InvalidShape("STFT padding overflow".into()))?;
        input = pad(&input, &[padding, padding], options.pad_mode)?;
    }
    let shape = input.shape();
    let (batch, length) = (shape[0], shape[1]);
    if length < options.n_fft {
        return Err(Error::InvalidShape(
            "STFT n_fft exceeds the padded signal length".into(),
        ));
    }
    let frames = 1 + (length - options.n_fft) / hop;
    let count = size(&[batch, frames, options.n_fft])?;
    let mut mapping = Vec::with_capacity(count);
    for b in 0..batch {
        for f in 0..frames {
            for k in 0..options.n_fft {
                mapping.push(b * length + f * hop + k);
            }
        }
    }
    Ok((
        input
            .flatten()?
            .index_select(0, &mapping)?
            .reshape(&[batch, frames, options.n_fft])?,
        unbatched,
    ))
}
fn spectrum(real: Tensor, imag: Tensor, unbatched: bool) -> Result<ComplexTensor> {
    let real = real.transpose_dim(-2, -1)?;
    let imag = imag.transpose_dim(-2, -1)?;
    if unbatched {
        ComplexTensor::new(real.squeeze(Some(0))?, imag.squeeze(Some(0))?)
    } else {
        ComplexTensor::new(real, imag)
    }
}
/// Real STFT output layout is `[frequency,frame]` or `[batch,frequency,frame]`.
/// Use an explicit window for reproducibility. `align_to_window` is not exposed.
pub fn stft(
    input: &Tensor,
    window: Option<&Tensor>,
    options: &StftOptions,
) -> Result<ComplexTensor> {
    let win = window_tensor(window, options, input.dtype(), false)?;
    let (frames, unbatched) = frame(input, options)?;
    let weighted = frames.mul(&win)?;
    let result = if options.onesided {
        fft::rfft(&weighted, None, -1, options.norm())?
    } else {
        fft::fft(
            &ComplexTensor::from_real(&weighted)?,
            None,
            -1,
            options.norm(),
        )?
    };
    spectrum(result.real().clone(), result.imag().clone(), unbatched)
}
/// Complex input STFT with a real window; requires `onesided=false`.
pub fn stft_complex(
    input: &ComplexTensor,
    window: Option<&Tensor>,
    options: &StftOptions,
) -> Result<ComplexTensor> {
    if options.onesided {
        return Err(Error::InvalidArgument(
            "complex STFT cannot be one-sided".into(),
        ));
    }
    let win = window_tensor(window, options, input.dtype(), false)?;
    let (real, unbatched) = frame(input.real(), options)?;
    let (imag, _) = frame(input.imag(), options)?;
    let result = fft::fft(
        &ComplexTensor::new(real.mul(&win)?, imag.mul(&win)?)?,
        None,
        -1,
        options.norm(),
    )?;
    spectrum(result.real().clone(), result.imag().clone(), unbatched)
}
fn overlap_add(frames: &Tensor, hop: usize, total: usize) -> Result<Tensor> {
    let shape = frames.shape();
    let (batch, count, n) = (shape[0], shape[1], shape[2]);
    let output_size = size(&[batch, total])?;
    let mut map = Vec::with_capacity(frames.numel());
    for b in 0..batch {
        for f in 0..count {
            for k in 0..n {
                map.push((b * total + f * hop + k) as i64);
            }
        }
    }
    let index = Tensor::from_i64(map, vec![frames.numel()])?;
    Tensor::full(&[output_size], 0.0, frames.dtype())?
        .scatter_add(0, &index, &frames.flatten()?)?
        .reshape(&[batch, total])
}
fn inverse(
    input: &ComplexTensor,
    window: Option<&Tensor>,
    options: &StftOptions,
    length: Option<usize>,
    complex: bool,
) -> Result<ComplexTensor> {
    let (hop, _) = options.lengths(true)?;
    if length == Some(0)
        || !(input.shape().len() == 2 || input.shape().len() == 3)
        || complex && options.onesided
    {
        return Err(Error::InvalidArgument("ISTFT needs a nonempty spectrum, positive length, and full spectrum for complex output".into()));
    }
    let unbatched = input.shape().len() == 2;
    let real = if unbatched {
        input.real().unsqueeze(0)?
    } else {
        input.real().clone()
    };
    let imag = if unbatched {
        input.imag().unsqueeze(0)?
    } else {
        input.imag().clone()
    };
    let shape = real.shape();
    let (batch, bins, frames) = (shape[0], shape[1], shape[2]);
    let expected = if options.onesided {
        options.n_fft / 2 + 1
    } else {
        options.n_fft
    };
    if bins != expected || frames == 0 {
        return Err(Error::InvalidShape(
            "ISTFT frequency/frame count mismatch".into(),
        ));
    }
    let win = window_tensor(window, options, input.dtype(), true)?;
    let z = ComplexTensor::new(real.transpose(1, 2)?, imag.transpose(1, 2)?)?;
    let values = if options.onesided {
        ComplexTensor::from_real(&fft::irfft(&z, Some(options.n_fft), -1, options.norm())?)?
    } else if complex {
        fft::ifft(&z, None, -1, options.norm())?
    } else {
        // Real ISTFT uses the Hermitian half even for a full input spectrum.
        let half = options.n_fft / 2 + 1;
        let half = ComplexTensor::new(z.real().narrow(2, 0, half)?, z.imag().narrow(2, 0, half)?)?;
        ComplexTensor::from_real(&fft::irfft(&half, Some(options.n_fft), -1, options.norm())?)?
    };
    let total = (frames - 1)
        .checked_mul(hop)
        .and_then(|v| v.checked_add(options.n_fft))
        .ok_or_else(|| Error::InvalidShape("ISTFT overlap length overflow".into()))?;
    size(&[batch, total])?;
    let envelope_frames =
        win.square()?
            .reshape(&[1, 1, options.n_fft])?
            .expand(&[1, frames, options.n_fft])?;
    let envelope = overlap_add(&envelope_frames, hop, total)?.squeeze(Some(0))?;
    let start = if options.center { options.n_fft / 2 } else { 0 };
    let end = match length {
        Some(len) => start
            .checked_add(len)
            .ok_or_else(|| Error::InvalidShape("ISTFT output length overflow".into()))?,
        None => total - if options.center { options.n_fft / 2 } else { 0 },
    };
    let kept = end.min(total).saturating_sub(start);
    if kept == 0 {
        return Err(Error::InvalidShape(
            "ISTFT has no output samples after centering".into(),
        ));
    }
    let denominator = envelope.narrow(0, start, kept)?;
    if denominator
        .data()
        .iter()
        .any(|v| !v.is_finite() || *v <= 1e-11)
    {
        return Err(Error::InvalidArgument(
            "ISTFT nonzero overlap-add (NOLA) condition failed".into(),
        ));
    }
    let reconstruct = |component: &Tensor| -> Result<Tensor> {
        let numerator = overlap_add(&component.mul(&win)?, hop, total)?.narrow(1, start, kept)?;
        let mut result = numerator.div(&denominator)?;
        if end > total {
            result = Tensor::concat(
                &[
                    result,
                    Tensor::full(&[batch, end - total], 0.0, input.dtype())?,
                ],
                1,
            )?;
        }
        if unbatched {
            result.squeeze(Some(0))
        } else {
            Ok(result)
        }
    };
    ComplexTensor::new(reconstruct(values.real())?, reconstruct(values.imag())?)
}
/// Real inverse with overlap envelope division. Fails when the retained envelope
/// is <=1e-11 (NOLA), including a Hann window at a non-centered left boundary.
/// Supply the original length to preserve odd lengths; extra tail is zero padded.
pub fn istft(
    input: &ComplexTensor,
    window: Option<&Tensor>,
    options: &StftOptions,
    length: Option<usize>,
) -> Result<Tensor> {
    Ok(inverse(input, window, options, length, false)?
        .real()
        .clone())
}
pub fn istft_complex(
    input: &ComplexTensor,
    window: Option<&Tensor>,
    options: &StftOptions,
    length: Option<usize>,
) -> Result<ComplexTensor> {
    inverse(input, window, options, length, true)
}

fn window(
    length: usize,
    periodic: bool,
    dtype: DType,
    coefficient: impl Fn(f64) -> f64,
) -> Result<Tensor> {
    if !dtype.is_floating() {
        return Err(Error::InvalidArgument(
            "analysis windows require floating dtype".into(),
        ));
    }
    size(&[length])?;
    let denominator = if periodic {
        length
    } else {
        length.saturating_sub(1)
    };
    let values = (0..length)
        .map(|i| {
            if length == 1 {
                1.0
            } else {
                coefficient(i as f64 / denominator as f64)
            }
        })
        .collect();
    Tensor::new_with_dtype(values, vec![length], dtype)
}
pub fn hann_window(length: usize, periodic: bool, dtype: DType) -> Result<Tensor> {
    window(length, periodic, dtype, |x| {
        0.5 - 0.5 * (std::f64::consts::TAU * x).cos()
    })
}
pub fn hamming_window(length: usize, periodic: bool, dtype: DType) -> Result<Tensor> {
    hamming_window_with_coefficients(length, periodic, 0.54, 0.46, dtype)
}
pub fn hamming_window_with_coefficients(
    length: usize,
    periodic: bool,
    alpha: f64,
    beta: f64,
    dtype: DType,
) -> Result<Tensor> {
    if !alpha.is_finite() || !beta.is_finite() {
        return Err(Error::InvalidArgument(
            "Hamming coefficients must be finite".into(),
        ));
    }
    window(length, periodic, dtype, |x| {
        alpha - beta * (std::f64::consts::TAU * x).cos()
    })
}
pub fn blackman_window(length: usize, periodic: bool, dtype: DType) -> Result<Tensor> {
    window(length, periodic, dtype, |x| {
        0.42 - 0.5 * (std::f64::consts::TAU * x).cos()
            + 0.08 * (2.0 * std::f64::consts::TAU * x).cos()
    })
}
pub fn bartlett_window(length: usize, periodic: bool, dtype: DType) -> Result<Tensor> {
    window(length, periodic, dtype, |x| 1.0 - (2.0 * x - 1.0).abs())
}
fn log_i0(x: f64) -> f64 {
    let x = x.abs();
    if x < 50.0 {
        let y = x * x / 4.0;
        let mut term = 1.0;
        let mut sum = 1.0;
        for k in 1..=1000 {
            term *= y / (k as f64).powi(2);
            sum += term;
            if term < sum * f64::EPSILON {
                break;
            }
        }
        sum.ln()
    } else {
        // Positive asymptotic expansion of I0; logarithmic form avoids overflow.
        let mut term = 1.0;
        let mut sum = 1.0;
        let mut previous = f64::INFINITY;
        for k in 1..=50 {
            let odd = (2 * k - 1) as f64;
            term *= odd * odd / (8.0 * x * k as f64);
            if term > previous {
                break;
            }
            sum += term;
            if term < sum * f64::EPSILON {
                break;
            }
            previous = term;
        }
        x - 0.5 * (std::f64::consts::TAU.ln() + x.ln()) + sum.ln()
    }
}
pub fn kaiser_window(length: usize, periodic: bool, beta: f64, dtype: DType) -> Result<Tensor> {
    if !beta.is_finite() {
        return Err(Error::InvalidArgument("Kaiser beta must be finite".into()));
    }
    let normalizer = log_i0(beta);
    window(length, periodic, dtype, |x| {
        (log_i0(beta * (1.0 - (2.0 * x - 1.0).powi(2)).max(0.0).sqrt()) - normalizer).exp()
    })
}
