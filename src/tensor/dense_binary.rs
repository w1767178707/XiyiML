use super::*;

// Full-width and trailing-feature broadcasts can stream directly from storage.
fn rows<T: Copy + Into<f64>, U>(
    a: &[T],
    b: &[T],
    kind: u8,
    repeat: Option<usize>,
    mut values: Vec<U>,
    pack: impl Fn(f64) -> U,
) -> Vec<U> {
    values.clear();
    values.reserve(a.len());
    let op = |x: T, y: T| {
        let (x, y) = (x.into(), y.into());
        pack(match kind {
            0 => x + y,
            1 => x - y,
            2 => x * y,
            _ => x / y,
        })
    };
    if a.len() == b.len() {
        values.extend(a.iter().zip(b).map(|(&x, &y)| op(x, y)));
        return values;
    }
    if let Some(span) = repeat.or_else(|| (b.len() == 1).then_some(a.len())) {
        for (row, &scalar) in a.chunks_exact(span).zip(b) {
            values.extend(row.iter().map(|&x| op(x, scalar)));
        }
        return values;
    }
    for row in a.chunks_exact(b.len()) {
        values.extend(row.iter().zip(b).map(|(&x, &y)| op(x, y)));
    }
    values
}

impl Tensor {
    pub(super) fn dense_binary(
        &self,
        other: &Self,
        shape: Vec<usize>,
        kind: u8,
        repeat: Option<usize>,
    ) -> Result<Self> {
        let count = self.numel();
        let (cached, recycle) = Buffer::destination(self.dtype(), count);
        macro_rules! apply {
            ($kind:ident, $read:ident, $pack:expr) => {{
                let values = match cached {
                    Some(Buffer::$kind(v)) if v.capacity() == count => v,
                    _ => Vec::new(),
                };
                Buffer::$kind(
                    self.$read(|a| other.$read(|b| rows(a, b, kind, repeat, values, $pack))),
                )
            }};
        }
        let output = if self.dtype() == DType::F32 {
            apply!(F32, with_f32_data, |v| v as f32)
        } else {
            apply!(F64, with_f64_data, |v| v)
        };
        let output = Self::from_owned_buffer(output, shape, recycle)?;
        if !is_grad_enabled() || (!self.requires_grad() && !other.requires_grad()) {
            return Ok(output);
        }
        let lhs = self.clone();
        let rhs = other.clone();
        Ok(
            output.with_backward(vec![lhs.clone(), rhs.clone()], move |g| {
                let width = rhs.numel();
                let mut db = vec![0.; width];
                let mut da = g.to_vec();
                if let Some(span) = repeat {
                    // A channel mask or row-wise scale is constant over its
                    // spatial axes. Keep the reduction in logical row order.
                    rhs.with_f64_data(|b| {
                        for (grad, &y) in da.chunks_exact_mut(span).zip(b) {
                            if kind >= 2 {
                                let factor = if kind == 2 { y } else { y.recip() };
                                grad.iter_mut().for_each(|v| *v *= factor);
                            }
                        }
                        if rhs.requires_grad() {
                            lhs.with_f64_data(|a| {
                                for (((row, seed), &y), sum) in a
                                    .chunks_exact(span)
                                    .zip(g.chunks_exact(span))
                                    .zip(b)
                                    .zip(&mut db)
                                {
                                    for (&x, &v) in row.iter().zip(seed) {
                                        *sum += v * match kind {
                                            0 => 1.,
                                            1 => -1.,
                                            2 => x,
                                            _ => -x / (y * y),
                                        };
                                    }
                                }
                            })
                        }
                    });
                } else if kind < 2 {
                    if kind == 0 {
                        for row in g.chunks_exact(width) {
                            for (sum, &v) in db.iter_mut().zip(row) {
                                *sum += v;
                            }
                        }
                    } else {
                        for row in g.chunks_exact(width) {
                            for (sum, &v) in db.iter_mut().zip(row) {
                                *sum -= v;
                            }
                        }
                    }
                } else {
                    lhs.with_f64_data(|a| {
                        rhs.with_f64_data(|b| {
                            for (x, grad) in a.chunks_exact(width).zip(da.chunks_exact_mut(width)) {
                                for (((&x, &y), d), sum) in x.iter().zip(b).zip(grad).zip(&mut db) {
                                    if kind == 2 {
                                        *sum += *d * x;
                                        *d *= y;
                                    } else {
                                        *sum += *d * (-x / (y * y));
                                        *d *= y.recip();
                                    }
                                }
                            }
                        })
                    });
                }
                Ok(vec![first_gradient(da), db])
            }),
        )
    }
}
