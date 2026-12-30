use super::*;

#[derive(Clone, Copy)]
struct Axis {
    size: usize,
    stride: usize,
    shift: u32,
}

pub(super) fn axis(dim: isize, rank: usize) -> Result<usize> {
    let d = if dim < 0 { rank as isize + dim } else { dim };
    if d < 0 || d as usize >= rank {
        return Err(invalid("axis out of range"));
    }
    Ok(d as usize)
}

// Index calculations and all shape checks are independent of storage precision.
macro_rules! tensor_layout {
    ($tensor:ty) => {
        impl $tensor {
            pub fn unsqueeze(&self, dim: isize) -> Result<Self> {
                let mut shape = self.shape.clone();
                shape.insert(axis(dim, shape.len() + 1)?, 1);
                self.reshape(&shape)
            }

            pub fn squeeze(&self, dim: Option<isize>) -> Result<Self> {
                let mut shape = self.shape.clone();
                if let Some(dim) = dim {
                    let d = axis(dim, shape.len())?;
                    if shape[d] == 1 {
                        shape.remove(d);
                    }
                } else {
                    shape.retain(|&s| s != 1);
                }
                self.reshape(&shape)
            }

            fn selected(&self, dim: isize, index: isize) -> Result<(usize, usize)> {
                let d = axis(dim, self.shape.len())?;
                Ok((d, axis(index, self.shape[d])?))
            }

            pub fn select(&self, dim: isize, index: isize) -> Result<Self> {
                let (d, i) = self.selected(dim, index)?;
                self.narrow(d, i, 1)?.squeeze(Some(dim))
            }

            fn axes(&self, rank: usize) -> Result<Vec<Axis>> {
                if rank < self.shape.len() || rank > 8 {
                    return Err(invalid(
                        "GPU reindexing requires a rank between the input rank and eight",
                    ));
                }
                let mut stride = 1;
                let extra = rank - self.shape.len();
                let mut axes = vec![
                    Axis {
                        size: 1,
                        stride: 0,
                        shift: 0
                    };
                    rank
                ];
                for (a, &size) in axes[extra..].iter_mut().zip(&self.shape).rev() {
                    *a = Axis {
                        size,
                        stride,
                        shift: 0,
                    };
                    stride *= size;
                }
                Ok(axes)
            }

            fn reindex(&self, shape: &[usize], axes: &[Axis]) -> Result<Self> {
                self.gpu.bytes(shape)?;
                let mut p = [0; 40];
                let plan = p[8..].as_chunks_mut::<4>().0;
                let mut len = 0usize;
                for (a, &n) in axes.iter().zip(shape).rev() {
                    if n == 1 {
                        continue;
                    }
                    // Only the outer axis of a contiguous run may repeat.
                    if let Some(inner) = plan[..len].last_mut()
                        && inner[0] == inner[1]
                        && inner[1] * inner[2] == a.stride as u32
                        && inner[3] == a.shift
                        && matches!(a.shift, 0 | u32::MAX)
                    {
                        inner[0] *= n as u32;
                        inner[1] *= a.size as u32;
                    } else {
                        plan[len] = [n as u32, a.size as u32, a.stride as u32, a.shift];
                        len += 1;
                    }
                }
                let size = self.numel() as u32;
                if self.tokens.is_none() && (len == 0 || len == 1 && plan[0] == [size, size, 1, 0])
                {
                    return self.reshape(shape);
                }
                p[2] = len as u32;
                self.rearranged(shape, p)
            }

            // The reusable binding still executes each gather. Its output
            // lease keeps prior snapshots alive across writes to the input.
            pub(super) fn rearranged(&self, shape: &[usize], p: [u32; 40]) -> Result<Self> {
                if self.tokens.is_some()
                    || self.numel() > 65_536
                    || shape.iter().product::<usize>() > 65_536
                {
                    return self.layout_result(shape, p, None);
                }
                let out = self.gpu.0.point_ops.run(&self.gpu, &[self], &p, || {
                    self.layout_result(shape, p, None)
                })?;
                // Unit dimensions need no indexing instructions, so different
                // result shapes can share the same flattened gather.
                if out.shape() == shape {
                    Ok(out)
                } else {
                    out.reshape(shape)
                }
            }

            pub fn flip(&self, dims: &[isize]) -> Result<Self> {
                let mut axes = self.axes(self.shape.len())?;
                for &dim in dims {
                    let d = axis(dim, axes.len())?;
                    if axes[d].shift != 0 {
                        return Err(invalid("duplicate flip axis"));
                    }
                    axes[d].shift = u32::MAX;
                }
                if dims.is_empty() {
                    return Ok(self.clone());
                }
                self.reindex(&self.shape, &axes)
            }

            pub fn roll(&self, shifts: &[isize], dims: &[isize]) -> Result<Self> {
                self.roll_impl(shifts, dims, false)
            }

            pub(super) fn roll_impl(
                &self,
                shifts: &[isize],
                dims: &[isize],
                inverse: bool,
            ) -> Result<Self> {
                if dims.is_empty() {
                    if shifts.len() != 1 {
                        return Err(invalid("flattened roll needs one shift"));
                    }
                    return self
                        .reshape(&[self.numel()])?
                        .roll_impl(shifts, &[0], inverse)?
                        .reshape(&self.shape);
                }
                if shifts.len() != dims.len() {
                    return Err(invalid("roll shifts and axes must match"));
                }
                let mut axes = self.axes(self.shape.len())?;
                for (&delta, &dim) in shifts.iter().zip(dims) {
                    let d = axis(dim, axes.len())?;
                    let a = &mut axes[d];
                    let shift = delta.rem_euclid(a.size as isize) as usize;
                    let offset = if inverse { a.size - shift } else { shift };
                    a.shift = ((a.shift as usize + offset) % a.size) as u32;
                }
                if axes.iter().all(|a| a.shift == 0) {
                    return Ok(self.clone());
                }
                self.reindex(&self.shape, &axes)
            }

            pub fn rot90(&self, k: isize, dims: [isize; 2]) -> Result<Self> {
                let mut axes = self.axes(self.shape.len())?;
                let a = axis(dims[0], axes.len())?;
                let b = axis(dims[1], axes.len())?;
                if a == b {
                    return Err(invalid("rot90 dimensions must differ"));
                }
                let turns = k.rem_euclid(4);
                if turns == 0 {
                    return Ok(self.clone());
                }
                if turns >= 2 {
                    axes[a].shift = u32::MAX;
                }
                if turns <= 2 {
                    axes[b].shift = u32::MAX;
                }
                let mut shape = self.shape.clone();
                if turns != 2 {
                    axes.swap(a, b);
                    shape.swap(a, b);
                }
                self.reindex(&shape, &axes)
            }

            pub fn repeat(&self, repeats: &[usize]) -> Result<Self> {
                let axes = self.axes(repeats.len())?;
                let shape = axes
                    .iter()
                    .zip(repeats)
                    .map(|(a, &r)| {
                        a.size
                            .checked_mul(r)
                            .ok_or_else(|| invalid("repeat size overflow"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                if shape == self.shape {
                    return Ok(self.clone());
                }
                self.reindex(&shape, &axes)
            }

            pub fn tile(&self, dims: &[usize]) -> Result<Self> {
                let mut repeats = vec![1; self.shape.len().saturating_sub(dims.len())];
                repeats.extend_from_slice(dims);
                self.repeat(&repeats)
            }

            pub(super) fn repeat_vjp(&self, dy: &Self) -> Result<Self> {
                let axes = self.axes(dy.shape.len())?;
                self.gpu.segment(|| {
                    let mut out = dy.clone();
                    for (d, a) in axes.iter().enumerate() {
                        let n = out.shape[d] / a.size;
                        if n > 1 {
                            let mut shape = out.shape.clone();
                            shape[d] = a.size;
                            shape.insert(d, n);
                            out = out.reshape(&shape)?.sum_dim(d as isize, false)?;
                        }
                    }
                    out.reshape(&self.shape)
                })
            }

            /// Forward differences without prepending or appending boundary samples.
            pub fn diff(&self, order: usize, dim: isize) -> Result<Self> {
                self.differences(order, dim, false)
            }

            pub(super) fn differences(
                &self,
                order: usize,
                dim: isize,
                reverse: bool,
            ) -> Result<Self> {
                if self.shape.is_empty() {
                    return Err(invalid("diff requires a non-scalar tensor"));
                }
                if order == 0 {
                    return Ok(self.clone());
                }
                let d = axis(dim, self.shape.len())?;
                let mut shape = self.shape.clone();
                let mut p = [0; 40];
                p[1] = if reverse { 2 } else { 1 };
                p[3] = shape[d + 1..].iter().product::<usize>() as u32;
                let end = if reverse {
                    shape[d].checked_add(order)
                } else {
                    shape[d].checked_sub(order)
                };
                shape[d] = end.ok_or_else(|| invalid("invalid difference order"))?;
                self.gpu.bytes(&shape)?;
                shape[d] = self.shape[d];
                self.gpu.segment(|| {
                    let mut out = self.clone();
                    let mut remaining = order;
                    while remaining > 0 {
                        let step = if reverse { 1 } else { remaining.min(2) };
                        shape[d] = if reverse {
                            shape[d] + step
                        } else {
                            shape[d] - step
                        };
                        p[2] = shape[d] as u32;
                        p[4] = step as u32;
                        out = out.layout_result(&shape, p, None)?;
                        remaining -= step;
                    }
                    Ok(out)
                })
            }

            /// Repeat each slice a fixed number of times along one axis.
            pub fn repeat_interleave(&self, repeats: usize, dim: Option<isize>) -> Result<Self> {
                let Some(dim) = dim else {
                    return self
                        .reshape(&[self.numel()])?
                        .repeat_interleave(repeats, Some(0));
                };
                let d = axis(dim, self.shape.len())?;
                self.expand_slices(d, repeats, None, false)
            }

            pub(super) fn interleave_vjp(
                &self,
                grad: &Self,
                repeats: usize,
                dim: Option<isize>,
            ) -> Result<Self> {
                let d = if let Some(dim) = dim {
                    axis(dim, self.shape.len())?
                } else {
                    0
                };
                let mut shape = grad.shape.clone();
                shape[d] /= repeats;
                shape.insert(d + 1, repeats);
                grad.reshape(&shape)?
                    .sum_dim((d + 1) as isize, false)?
                    .reshape(&self.shape)
            }

            pub(super) fn expand_slices(
                &self,
                d: usize,
                repeats: usize,
                trim: Option<usize>,
                binary: bool,
            ) -> Result<Self> {
                let mut shape = self.shape.clone();
                let n = shape[d]
                    .checked_mul(repeats)
                    .ok_or_else(|| invalid("repeat size overflow"))?;
                shape[d] = trim.unwrap_or(n);
                if repeats == 0 || shape[d] > n || repeats > u32::MAX as usize {
                    return Err(invalid("invalid repeat count"));
                }
                if repeats == 1 && !binary && shape == self.shape {
                    return Ok(self.clone());
                }
                let mut p = [0; 40];
                p[1] = if binary { 4 } else { 3 };
                p[3] = shape[d + 1..].iter().product::<usize>() as u32;
                p[4] = repeats as u32;
                self.layout_result(&shape, p, None)
            }
        }
    };
}
tensor_layout!(GpuTensor);
tensor_layout!(GpuCableTensor64);

impl GpuTensor {
    pub(super) fn select_vjp(&self, dim: isize, index: isize, grad: &Self) -> Result<Self> {
        let (d, i) = self.selected(dim, index)?;
        grad.unsqueeze(dim)?.narrow_vjp(d, i, self.shape[d])
    }

    pub(super) fn layout_result(
        &self,
        shape: &[usize],
        mut p: [u32; 40],
        grad: Option<&Self>,
    ) -> Result<Self> {
        if self.tokens.is_some() {
            return Err(invalid("layout transform expects F32"));
        }
        if let Some(dy) = grad {
            self.gpu.check(dy)?;
            if dy.shape != self.shape || dy.tokens.is_some() {
                return Err(invalid("invalid layout gradient"));
            }
        }
        let output = self.gpu.allocate(shape)?;
        p[0] = output.numel() as u32;
        let blocks = p[0].div_ceil(256);
        self.gpu.record(|encoder| {
            self.gpu.dispatch(
                encoder,
                &self.gpu.0.layout,
                &p,
                &[
                    &self.buffer,
                    grad.map_or(&self.gpu.0.dummy, |v| &v.buffer),
                    &output.buffer,
                ],
                [blocks.min(65535), blocks.div_ceil(65535)],
            )?;
            Ok(output)
        })
    }
}
