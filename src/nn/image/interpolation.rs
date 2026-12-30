use super::{Error, InterpolationMode, Module, Result, Tensor, resample};

/// Interpolation configuration, also usable as a stateless module.
/// Supply exactly one of `size` and `scale_factor`. A single entry is shared
/// across all spatial axes. Each scaled size rounds down.
#[derive(Clone, Debug)]
pub struct InterpolationOptions {
    pub mode: InterpolationMode,
    pub size: Option<Vec<usize>>,
    pub scale_factor: Option<Vec<f64>>,
    /// Only accepted for linear, bilinear, trilinear, bicubic and Lanczos.
    pub align_corners: Option<bool>,
    /// Derive coordinates from the rounded output dimensions instead of the original factors.
    pub recompute_scale_factor: bool,
    pub antialias: bool,
}

impl Default for InterpolationOptions {
    fn default() -> Self {
        Self {
            mode: InterpolationMode::Nearest,
            size: None,
            scale_factor: None,
            align_corners: None,
            recompute_scale_factor: false,
            antialias: false,
        }
    }
}

impl InterpolationOptions {
    pub fn sized(mode: InterpolationMode, size: impl Into<Vec<usize>>) -> Self {
        Self {
            mode,
            size: Some(size.into()),
            ..Self::default()
        }
    }

    pub fn scaled(mode: InterpolationMode, scale_factor: impl Into<Vec<f64>>) -> Self {
        Self {
            mode,
            scale_factor: Some(scale_factor.into()),
            ..Self::default()
        }
    }
}

impl Module for InterpolationOptions {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        interpolate_with_options(input, self)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn forward_with_state(
        &self,
        input: &Tensor,
        _: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        self.forward(input)
    }
}

/// Resize a floating NCW, NCHW or NCDHW tensor with explicit dimensions or scale factors.
///
/// This follows PyTorch CPU's legacy nearest backward. When a nonintegral
/// scale rounds to the original or doubled size, the backward uses an exact
/// 1x or 2x map even if the forward used the supplied factor. To derive both
/// maps from the output size, set `recompute_scale_factor` to true.
pub fn interpolate_with_options(input: &Tensor, options: &InterpolationOptions) -> Result<Tensor> {
    let (size, factors) = options.resolve(&input.shape())?;
    resample(
        input,
        &size,
        options.mode,
        options.align_corners.unwrap_or(false),
        options.antialias,
        factors.as_deref(),
    )
}

impl InterpolationOptions {
    /// Resolve output extents and optional original coordinate scales for a given
    /// NC-spatial input. Recomputed scales are implicit in the output extents.
    pub fn resolve(&self, shape: &[usize]) -> Result<(Vec<usize>, Option<Vec<f64>>)> {
        use InterpolationMode::{Area, InterArea, Nearest, NearestExact};
        let mode = self.mode;
        if matches!(mode, Area | InterArea | Nearest | NearestExact) && self.align_corners.is_some()
        {
            return Err(Error::InvalidArgument(
                "align_corners is not applicable to this interpolation mode".into(),
            ));
        }
        if !(3..=5).contains(&shape.len()) {
            return Err(Error::InvalidShape(
                "expected NCW, NCHW or NCDHW input".into(),
            ));
        }
        let dims = shape.len() - 2;
        let mut sizes = [0; 3];
        let mut scales = [1.; 3];
        let size = &mut sizes[..dims];
        let scales = &mut scales[..dims];
        let factors = match (self.size.as_deref(), self.scale_factor.as_deref()) {
            (Some(values), None) => {
                if self.recompute_scale_factor {
                    return Err(Error::InvalidArgument(
                        "recompute_scale_factor requires scale_factor".into(),
                    ));
                }
                expand(values, size)?;
                None
            }
            (None, Some(values)) => {
                expand(values, scales)?;
                for i in 0..dims {
                    let factor = scales[i];
                    if !factor.is_finite() || factor <= 0. {
                        return Err(Error::InvalidArgument(
                            "scale factors must be positive and finite".into(),
                        ));
                    }
                    let output = (shape[i + 2] as f64 * factor).floor();
                    if output < 1. || output > isize::MAX as f64 {
                        return Err(Error::InvalidShape(
                            "scaled spatial size is out of range".into(),
                        ));
                    }
                    size[i] = output as usize;
                }
                (!self.recompute_scale_factor && !matches!(mode, Area)).then_some(&*scales)
            }
            _ => {
                return Err(Error::InvalidArgument(
                    "specify exactly one of size and scale_factor".into(),
                ));
            }
        };
        if size.contains(&0) {
            return Err(Error::InvalidShape(
                "interpolation dimensions must be positive".into(),
            ));
        }
        Ok((size.to_vec(), factors.map(<[f64]>::to_vec)))
    }
}

fn expand<T: Copy>(values: &[T], output: &mut [T]) -> Result<()> {
    if let [value] = values {
        output.fill(*value);
    } else if values.len() == output.len() {
        output.copy_from_slice(values);
    } else {
        return Err(Error::InvalidShape(
            "expected a scalar or one value per spatial dimension".into(),
        ));
    }
    Ok(())
}

/// Nearest only needs one source index per output. Keep the common path on
/// take_map instead of storing a separate sparse row allocation for each pixel.
pub(super) fn nearest(
    input: &Tensor,
    output: Vec<usize>,
    factors: Option<&[f64]>,
    exact: bool,
) -> Result<Tensor> {
    let shape = input.shape();
    let target = &output[2..];
    // PyTorch 2.16 uses the channels-last indexing rule for small 2-D images
    // and in all nearest backward kernels, regardless of floating dtype.
    let compact = (target.len() == 2 && target[0] + target[1] <= 128)
        || (target.len() > 1 && shape[1] > 3 && input.strides()[1] == 1);
    let axes = |legacy: bool| {
        target
            .iter()
            .enumerate()
            .map(|(axis, &out)| {
                let n = shape[2 + axis];
                let scale = factors.map_or_else(|| n as f64 / out as f64, |v| v[axis].recip());
                let use_double = !legacy && input.dtype() == crate::DType::F64;
                let scale = if use_double {
                    scale
                } else {
                    scale as f32 as f64
                };
                (0..out)
                    .map(|i| {
                        if legacy && !exact {
                            if n == out {
                                return i;
                            }
                            if 2 * n == out {
                                return i / 2;
                            }
                        }
                        let x = if exact { i as f64 + 0.5 } else { i as f64 };
                        // The final floor operates on a float even for F64 inputs.
                        ((x * scale) as f32 as usize).min(n - 1)
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let flatten = |axes: &[Vec<usize>]| {
        let mut map = (0..shape[0] * shape[1]).collect::<Vec<_>>();
        for (&n, indices) in shape[2..].iter().zip(axes) {
            let mut next = Vec::with_capacity(map.len() * indices.len());
            for base in map {
                next.extend(indices.iter().map(|i| base * n + i));
            }
            map = next;
        }
        map
    };
    let forward = axes(compact);
    if !compact && crate::is_grad_enabled() && input.requires_grad() {
        let backward = axes(true);
        if forward != backward {
            let data = input.data();
            let values = flatten(&forward).into_iter().map(|i| data[i]).collect();
            let edges = flatten(&backward)
                .into_iter()
                .map(|i| vec![(i, 1.)])
                .collect();
            return super::super::higher::linear_operation(input, values, output, edges);
        }
    }
    input.take_map(flatten(&forward), output)
}

pub(super) fn lanczos(distance: f64) -> f64 {
    if distance == 0. {
        return 1.;
    }
    if distance.abs() >= 3. {
        return 0.;
    }
    let x = distance * std::f64::consts::PI;
    (x.sin() / x) * ((x / 3.).sin() / (x / 3.))
}

/// Inter-area uses a two-pixel blend on *both* axes if either axis expands.
/// Its OpenCV-compatible coefficients have single precision even on F64 inputs.
pub(super) fn inter_area(
    source: usize,
    target: usize,
    factor: f64,
    growing: bool,
) -> Vec<Vec<(usize, f64)>> {
    let width = factor.recip();
    (0..target)
        .map(|i| {
            let left = i as f64 * width;
            let start = (left.floor() as usize).min(source - 1);
            if growing {
                if start == source - 1 {
                    return vec![(start, 1.)];
                }
                let overlap = ((i + 1) as f64 - (start + 1) as f64 * factor) as f32;
                let w = overlap.max(0.).fract();
                return vec![(start, (1.0 - w) as f64), (start + 1, w as f64)];
            }
            let right = (left + width).min(source as f64);
            let covered = width.min(source as f64 - left);
            (start..right.ceil() as usize)
                .filter_map(|j| {
                    let overlap = right.min((j + 1) as f64) - left.max(j as f64);
                    (overlap > 1e-3).then_some((j, (overlap / covered) as f32 as f64))
                })
                .collect()
        })
        .collect()
}
