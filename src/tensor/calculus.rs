//! Differentiable finite differences, sampled gradients and trapezoidal quadrature.
use super::*;

/// Spacing of the samples on one selected gradient axis.
#[derive(Clone, Debug)]
pub enum GradientSpacing {
    /// A finite nonzero constant; negative spacing reverses orientation.
    Scalar(f64),
    /// Finite, strictly monotonic 1D coordinates of the input dtype.
    /// Coordinates remain in the differentiation graph.
    Coordinates(Tensor),
}

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}
fn axis(dim: isize, rank: usize) -> Result<usize> {
    let a = if dim < 0 { rank as isize + dim } else { dim };
    if a < 0 || a as usize >= rank {
        return Err(Error::InvalidShape(
            "calculus axis outside tensor rank".into(),
        ));
    }
    Ok(a as usize)
}
fn floating(input: &Tensor) -> Result<()> {
    if !matches!(input.dtype(), DType::F32 | DType::F64) {
        return Err(invalid("gradient and quadrature require F32 or F64 input"));
    }
    Ok(())
}
fn along_axis(x: &Tensor, rank: usize, axis: usize) -> Result<Tensor> {
    let mut shape = vec![1; rank];
    shape[axis] = x.numel();
    x.reshape(&shape)
}

fn coordinate_gradient(input: &Tensor, x: &Tensor, axis: usize, order: usize) -> Result<Tensor> {
    let n = input.shape()[axis];
    if x.ndim() != 1 || x.numel() != n || x.dtype() != input.dtype() {
        return Err(invalid(
            "gradient coordinates must be 1D, match axis size and dtype",
        ));
    }
    let values = x.data();
    if values.iter().any(|v| !v.is_finite())
        || !(values.windows(2).all(|w| w[1] > w[0]) || values.windows(2).all(|w| w[1] < w[0]))
    {
        return Err(invalid(
            "gradient coordinates must be finite and strictly monotonic",
        ));
    }
    let d = x.diff(1, 0, None, None)?;
    let expanded = |t: &Tensor| along_axis(t, input.ndim(), axis);
    let y = |start, len| input.narrow(axis, start, len);
    let interior = if n == 2 {
        y(1, 0)?
    } else {
        let h1 = d.narrow(0, 0, n - 2)?;
        let h2 = d.narrow(0, 1, n - 2)?;
        let sum = h1.add(&h2)?;
        let a = h2.neg()?.div(&h1.mul(&sum)?)?;
        let b = h2.sub(&h1)?.div(&h1.mul(&h2)?)?;
        let c = h1.div(&h2.mul(&sum)?)?;
        y(0, n - 2)?
            .mul(&expanded(&a)?)?
            .add(&y(1, n - 2)?.mul(&expanded(&b)?)?)?
            .add(&y(2, n - 2)?.mul(&expanded(&c)?)?)?
    };
    let (first, last) = if order == 1 {
        (
            y(1, 1)?
                .sub(&y(0, 1)?)?
                .div(&expanded(&d.narrow(0, 0, 1)?)?)?,
            y(n - 1, 1)?
                .sub(&y(n - 2, 1)?)?
                .div(&expanded(&d.narrow(0, n - 2, 1)?)?)?,
        )
    } else {
        let h1 = d.narrow(0, 0, 1)?;
        let h2 = d.narrow(0, 1, 1)?;
        let sum = h1.add(&h2)?;
        let a = h1.scale(2.)?.add(&h2)?.neg()?.div(&h1.mul(&sum)?)?;
        let b = sum.div(&h1.mul(&h2)?)?;
        let c = h1.neg()?.div(&h2.mul(&sum)?)?;
        let first = y(0, 1)?
            .mul(&expanded(&a)?)?
            .add(&y(1, 1)?.mul(&expanded(&b)?)?)?
            .add(&y(2, 1)?.mul(&expanded(&c)?)?)?;
        let h1 = d.narrow(0, n - 3, 1)?;
        let h2 = d.narrow(0, n - 2, 1)?;
        let sum = h1.add(&h2)?;
        let a = h2.div(&h1.mul(&sum)?)?;
        let b = sum.neg()?.div(&h1.mul(&h2)?)?;
        let c = h2.scale(2.)?.add(&h1)?.div(&h2.mul(&sum)?)?;
        let last = y(n - 3, 1)?
            .mul(&expanded(&a)?)?
            .add(&y(n - 2, 1)?.mul(&expanded(&b)?)?)?
            .add(&y(n - 1, 1)?.mul(&expanded(&c)?)?)?;
        (first, last)
    };
    Tensor::concat(&[first, interior, last], axis)
}

fn scalar_gradient(input: &Tensor, h: f64, axis: usize, order: usize) -> Result<Tensor> {
    if !h.is_finite() || h == 0. {
        return Err(invalid(
            "gradient scalar spacing must be finite and nonzero",
        ));
    }
    let n = input.shape()[axis];
    let y = |start, len| input.narrow(axis, start, len);
    let interior = y(2, n - 2)?.sub(&y(0, n - 2)?)?.scale(0.5 / h)?;
    let (first, last) = if order == 1 {
        (
            y(1, 1)?.sub(&y(0, 1)?)?.scale(1. / h)?,
            y(n - 1, 1)?.sub(&y(n - 2, 1)?)?.scale(1. / h)?,
        )
    } else {
        (
            y(0, 1)?
                .scale(-1.5)?
                .add(&y(1, 1)?.scale(2.)?)?
                .sub(&y(2, 1)?.scale(0.5)?)?
                .scale(1. / h)?,
            y(n - 3, 1)?
                .scale(0.5)?
                .sub(&y(n - 2, 1)?.scale(2.)?)?
                .add(&y(n - 1, 1)?.scale(1.5)?)?
                .scale(1. / h)?,
        )
    };
    Tensor::concat(&[first, interior, last], axis)
}

fn intervals(input: &Tensor, x: Option<&Tensor>, dx: f64, dim: isize) -> Result<(Tensor, usize)> {
    floating(input)?;
    let a = axis(dim, input.ndim())?;
    let n = input.shape()[a];
    let count = n.saturating_sub(1);
    let pair_sum = input
        .narrow(a, usize::from(n > 0), count)?
        .add(&input.narrow(a, 0, count)?)?;
    if let Some(x) = x {
        if x.dtype() != input.dtype() || x.data().iter().any(|v| !v.is_finite()) {
            return Err(invalid(
                "quadrature coordinates must be finite and match input dtype",
            ));
        }
        let coordinates = if x.ndim() == 1 {
            if x.numel() != n {
                return Err(invalid(
                    "quadrature coordinate length must match integration axis",
                ));
            }
            along_axis(x, input.ndim(), a)?
        } else if x.ndim() > 1 && x.ndim() <= input.ndim() {
            let mut shape = vec![1; input.ndim() - x.ndim()];
            shape.extend(x.shape());
            x.reshape(&shape)?
        } else {
            return Err(invalid(
                "quadrature coordinates must have rank 1 through input rank",
            ));
        };
        let widths = coordinates.diff(1, a as isize, None, None)?;
        // Interval widths and adjacent ordinate sums broadcast after the
        // integration-axis differences, as in the PyTorch trapezoidal rule.
        Ok((pair_sum.mul(&widths)?.scale(0.5)?, a))
    } else {
        if !dx.is_finite() {
            return Err(invalid("quadrature dx must be finite"));
        }
        Ok((pair_sum.scale(dx * 0.5)?, a))
    }
}

impl Tensor {
    /// Repeated forward differences. Order zero preserves the input and ignores
    /// prepend/append. I64 subtraction wraps, and Bool differences are XOR.
    pub fn diff(
        &self,
        n: usize,
        dim: isize,
        prepend: Option<&Tensor>,
        append: Option<&Tensor>,
    ) -> Result<Self> {
        let _profile = crate::profiler::record_operation("diff", &[self]);
        if self.ndim() == 0 {
            return Err(invalid("diff requires at least one dimension"));
        }
        if n == 0 {
            return Ok(self.clone());
        }
        let a = axis(dim, self.ndim())?;
        let mut pieces = Vec::new();
        pieces.extend(prepend.cloned());
        pieces.push(self.clone());
        pieces.extend(append.cloned());
        let mut out = if pieces.len() == 1 {
            self.clone()
        } else {
            Self::concat(&pieces, a)?
        };
        // Empty batches may still have a huge logical difference axis. No
        // values or nonzero derivatives remain after an exhausted axis either.
        if out.numel() == 0 || n >= out.shape()[a] {
            let mut shape = out.shape();
            shape[a] = shape[a].saturating_sub(n);
            return out.take_map(Vec::new(), shape);
        }
        if out.dtype() == DType::F32
            && (!is_grad_enabled() || !out.requires_grad())
            && !crate::amp::is_autocast_enabled()
        {
            let mut remaining = n;
            let stride = out.shape_ref()[a + 1..].iter().product::<usize>();
            while remaining != 0 {
                let step = remaining.min(2);
                let mut shape = out.shape();
                let length = shape[a];
                shape[a] -= step;
                out = Self::cpu_f32_destination(shape, |dst| {
                    out.with_f32_data(|src| {
                        for (row, values) in src
                            .chunks_exact(length * stride)
                            .zip(dst.chunks_exact_mut((length - step) * stride))
                        {
                            let pairs = values.iter_mut().zip(row).zip(&row[stride..]);
                            if step == 2 {
                                // Keep both first differences rounded before subtracting.
                                for (((y, &l), &m), &r) in pairs.zip(&row[2 * stride..]) {
                                    *y = (r - m) - (m - l);
                                }
                            } else {
                                for ((y, &l), &r) in pairs {
                                    *y = r - l;
                                }
                            }
                        }
                    })
                })?;
                remaining -= step;
            }
            return Ok(out);
        }
        for _ in 0..n {
            let length = out.shape_ref()[a];
            let left = out.narrow(a, 0, length - 1)?;
            let right = out.narrow(a, 1, length - 1)?;
            out = if out.dtype() == DType::Bool {
                Self::from_bool(
                    left.data_bool()?
                        .iter()
                        .zip(right.data_bool()?)
                        .map(|(&a, b)| a != b)
                        .collect(),
                    left.shape(),
                )?
            } else {
                right.sub(&left)?
            };
        }
        Ok(out)
    }

    /// Estimate derivatives on selected axes, with first/second-order edges.
    /// Empty dims select all axes; empty spacing uses 1. A single Scalar applies
    /// to every selected axis; otherwise provide one spacing per axis in order.
    /// Explicit coordinates must be finite and strictly monotonic (a stricter
    /// validation than PyTorch's unchecked singular/nonmonotonic spacings).
    pub fn gradient(
        &self,
        spacing: &[GradientSpacing],
        dims: &[isize],
        edge_order: usize,
    ) -> Result<Vec<Self>> {
        let _profile = crate::profiler::record_operation("gradient", &[self]);
        floating(self)?;
        if !(1..=2).contains(&edge_order) {
            return Err(invalid("gradient edge_order must be 1 or 2"));
        }
        let axes = if dims.is_empty() {
            (0..self.ndim()).collect::<Vec<_>>()
        } else {
            dims.iter()
                .map(|&d| axis(d, self.ndim()))
                .collect::<Result<Vec<_>>>()?
        };
        if axes.iter().copied().collect::<HashSet<_>>().len() != axes.len() {
            return Err(invalid("gradient axes must be unique"));
        }
        let shared = spacing.len() == 1 && matches!(spacing[0], GradientSpacing::Scalar(_));
        if !spacing.is_empty() && !shared && spacing.len() != axes.len() {
            return Err(invalid("gradient requires one spacing per selected axis"));
        }
        for &a in &axes {
            if self.shape()[a] < edge_order + 1 {
                return Err(invalid("gradient axis is too short for edge_order"));
            }
        }
        axes.into_iter()
            .enumerate()
            .map(|(i, a)| match spacing.get(if shared { 0 } else { i }) {
                None => scalar_gradient(self, 1., a, edge_order),
                Some(GradientSpacing::Scalar(h)) => scalar_gradient(self, *h, a, edge_order),
                Some(GradientSpacing::Coordinates(x)) => {
                    coordinate_gradient(self, x, a, edge_order)
                }
            })
            .collect()
    }

    /// Integrate adjacent samples using a finite constant spacing (possibly zero
    /// or negative). Only F32/F64 are supported; empty axes integrate to zero.
    pub fn trapezoid(&self, dx: f64, dim: isize) -> Result<Self> {
        let _profile = crate::profiler::record_operation("trapezoid", &[self]);
        let (areas, axis) = intervals(self, None, dx, dim)?;
        areas.sum_axis(axis, false)
    }
    /// Integrate on explicit coordinates. Coordinates are differentiable and
    /// may decrease, repeat or be nonmonotonic; their values must be finite.
    /// Use a matching 1D vector or a tensor of rank 2 through the input rank.
    /// Higher-rank coordinates are padded with leading singleton axes, then
    /// their interval widths broadcast against the ordinate intervals. A 1D
    /// coordinate vector must match the integration-axis length, even if empty.
    pub fn trapezoid_x(&self, x: &Tensor, dim: isize) -> Result<Self> {
        let _profile = crate::profiler::record_operation("trapezoid", &[self, x]);
        let (areas, axis) = intervals(self, Some(x), 1., dim)?;
        areas.sum_axis(axis, false)
    }
    /// Prefix trapezoidal integrals; the integration axis has max(n-1,0) entries.
    pub fn cumulative_trapezoid(&self, dx: f64, dim: isize) -> Result<Self> {
        let _profile = crate::profiler::record_operation("cumulative_trapezoid", &[self]);
        let (areas, axis) = intervals(self, None, dx, dim)?;
        areas.cumsum(axis as isize)
    }
    /// Prefix integrals on explicit coordinates, with `trapezoid_x`'s rules.
    pub fn cumulative_trapezoid_x(&self, x: &Tensor, dim: isize) -> Result<Self> {
        let _profile = crate::profiler::record_operation("cumulative_trapezoid", &[self, x]);
        let (areas, axis) = intervals(self, Some(x), 1., dim)?;
        areas.cumsum(axis as isize)
    }
}
