//! Grouped matrix products on resident F32 or F64 tensors.
use super::*;
use crate::cable::CableTensor;

#[derive(Copy, Clone, PartialEq)]
enum Partition {
    Rows,
    Columns,
    Contraction,
    Batch,
}

fn layout<T: CableTensor>(a: &T, b: &T, ends: Option<&[usize]>) -> Result<(Partition, Vec<usize>)> {
    b.check(a.gpu())?;
    if a.token_info().is_some() || b.token_info().is_some() {
        return Err(invalid("grouped_mm requires floating inputs"));
    }
    let (partition, shape, extent, groups) = match (a.shape(), b.shape()) {
        (&[g, m, k], &[h, l, n]) if g == h && k == l && ends.is_none() => {
            return Ok((Partition::Batch, vec![g, m, n]));
        }
        (&[m, k], &[g, l, n]) if k == l => (Partition::Rows, vec![m, n], m, Some(g)),
        (&[g, m, k], &[l, n]) if k == l => (Partition::Columns, vec![m, n], n, Some(g)),
        (&[m, k], &[l, n]) => (
            Partition::Contraction,
            vec![ends.map_or(0, <[usize]>::len), m, n],
            k.min(l),
            None,
        ),
        _ => {
            return Err(invalid(
                "grouped_mm needs compatible matrices or matrix batches",
            ));
        }
    };
    let ends = ends.ok_or_else(|| invalid("grouped_mm needs group ends"))?;
    if ends.is_empty()
        || groups.is_some_and(|g| g != ends.len())
        || ends.last().unwrap() > &extent
        || !ends.is_sorted()
    {
        return Err(invalid(
            "grouped_mm needs one nondecreasing in-range end per group",
        ));
    }
    Ok((partition, shape))
}

macro_rules! grouped_products {
    ($tensor:ty) => {
        impl $tensor {
            /// Cumulative exclusive ends partition the rows (2D × 3D), columns
            /// (3D × 2D) or contraction axis (2D × 2D). The last form stacks one
            /// matrix per group. Repeated ends encode empty groups. Unassigned rows
            /// and columns are zero. Use None for two equally batched 3D matrices.
            pub fn grouped_mm(&self, b: &Self, ends: Option<&[usize]>) -> Result<Self> {
                let (partition, shape) = layout(self, b, ends)?;
                if partition == Partition::Batch {
                    return self.bmm(b);
                }
                let ends = ends.unwrap();
                let gpu = &self.gpu;
                gpu.segment(|| {
                    // Transpose the column-partitioned problem once to permit
                    // contiguous copies directly to the result, avoiding repeated concat.
                    let (a, b, shape) = if partition == Partition::Columns {
                        (
                            b.transpose(0, 1)?,
                            self.transpose(1, 2)?,
                            vec![shape[1], shape[0]],
                        )
                    } else {
                        (self.clone(), b.clone(), shape)
                    };
                    let out = Self::allocate(gpu, &shape)?;
                    let contraction = partition == Partition::Contraction;
                    if contraction && (ends[0] == 0 || ends.windows(2).any(|w| w[0] == w[1]))
                        || !contraction && ends.last().copied() != Some(shape[0])
                    {
                        gpu.record(|enc| {
                            enc.clear_buffer(out.buffer());
                            Ok(())
                        })?;
                    }
                    let mut start = 0;
                    for (group, &end) in ends.iter().enumerate() {
                        let len = end - start;
                        if len != 0 {
                            let (piece, offset) = if contraction {
                                let y =
                                    a.narrow(1, start, len)?.matmul(&b.narrow(0, start, len)?)?;
                                (y, group * shape[1] * shape[2])
                            } else {
                                let y = a
                                    .narrow(0, start, len)?
                                    .matmul(&b.select(0, group as isize)?)?;
                                (y, start * shape[1])
                            };
                            gpu.record(|enc| {
                                enc.copy_buffer_to_buffer(
                                    piece.buffer(),
                                    0,
                                    out.buffer(),
                                    offset as u64 * (piece.buffer().size() / piece.numel() as u64),
                                    piece.buffer().size(),
                                );
                                Ok(())
                            })?;
                        }
                        start = end;
                    }
                    if partition == Partition::Columns {
                        out.transpose(0, 1)
                    } else {
                        Ok(out)
                    }
                })
            }

            /// Gradients of grouped_mm for both operands, including zero gradients
            /// for empty groups and unused tails. No offset tensor upload is required.
            pub fn grouped_mm_vjp(
                &self,
                b: &Self,
                ends: Option<&[usize]>,
                grad: &Self,
            ) -> Result<(Self, Self)> {
                let (_, shape) = layout(self, b, ends)?;
                grad.check(self.gpu())?;
                if grad.tokens.is_some() || shape != grad.shape {
                    return Err(invalid("grouped_mm gradient must match the product"));
                }
                // The two transposed products naturally exchange row, column and
                // contraction partitioning. The 2D × 2D case may have unequal tails.
                let transposed = |x: &Self| x.transpose(x.shape.len() - 2, x.shape.len() - 1);
                let tail = |x: Self, axis: usize, len: usize| match x.shape[axis].cmp(&len) {
                    std::cmp::Ordering::Greater => x.narrow(axis, 0, len),
                    std::cmp::Ordering::Less => x.narrow_vjp(axis, 0, len),
                    std::cmp::Ordering::Equal => Ok(x),
                };
                self.gpu.segment(|| {
                    let da = grad.grouped_mm(&transposed(b)?, ends)?;
                    let db = transposed(self)?.grouped_mm(grad, ends)?;
                    Ok((tail(da, 1, self.shape[1])?, tail(db, 0, b.shape[0])?))
                })
            }
        }
    };
}

grouped_products!(GpuTensor);
grouped_products!(GpuTensor64);
