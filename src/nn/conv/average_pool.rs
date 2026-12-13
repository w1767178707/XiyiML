use super::PoolWindows;
use crate::{DType, Result, Tensor, nn::higher};
use std::{ops::Range, rc::Rc};

struct Layout {
    xs: Vec<Range<usize>>,
    ys: Vec<Range<usize>>,
    width: usize,
    plane_size: usize,
    planes: usize,
    padded_divisor: Option<f64>,
    pairs: bool,
}

impl Layout {
    fn visit(&self, mut f: impl FnMut(usize, &Range<usize>, &Range<usize>, f64)) {
        for plane in 0..self.planes {
            for y in &self.ys {
                for x in &self.xs {
                    let divisor = self.padded_divisor.unwrap_or((y.len() * x.len()) as f64);
                    f(plane * self.plane_size, y, x, divisor);
                }
            }
        }
    }

    fn sums<T: Copy + Into<f64>, R>(
        &self,
        values: &[T],
        capacity: usize,
        emit: impl Fn(f64) -> R,
    ) -> Vec<R> {
        let mut output = Vec::with_capacity(capacity);
        if self.pairs {
            for plane in values.chunks_exact(self.plane_size) {
                for rows in plane.chunks_exact(2 * self.width) {
                    let (top, bottom) = rows.split_at(self.width);
                    for (a, b) in top.as_chunks::<2>().0.iter().zip(bottom.as_chunks::<2>().0) {
                        let sum = 0. + a[0].into() + a[1].into() + b[0].into() + b[1].into();
                        output.push(emit(sum / 4.));
                    }
                }
            }
            return output;
        }
        self.visit(|base, ys, xs, divisor| {
            let mut sum = 0.;
            for y in ys.clone() {
                let start = base + y * self.width + xs.start;
                for &value in &values[start..start + xs.len()] {
                    sum += value.into();
                }
            }
            output.push(emit(sum / divisor));
        });
        output
    }

    fn backward(&self, dx: &mut [f64], gradient: &[f64]) {
        let mut g = gradient.iter();
        if self.pairs {
            for plane in dx.chunks_exact_mut(self.plane_size) {
                for rows in plane.chunks_exact_mut(2 * self.width) {
                    let (top, bottom) = rows.split_at_mut(self.width);
                    for (a, b) in top
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip(bottom.as_chunks_mut::<2>().0)
                    {
                        let contribution = 0. + g.next().unwrap() * 0.25;
                        *a = [contribution; 2];
                        *b = [contribution; 2];
                    }
                }
            }
        } else {
            self.visit(|base, ys, xs, divisor| {
                let contribution = g.next().unwrap() * divisor.recip();
                for y in ys.clone() {
                    let start = base + y * self.width + xs.start;
                    for value in &mut dx[start..start + xs.len()] {
                        *value += contribution;
                    }
                }
            });
        }
    }
}

impl PoolWindows {
    pub(super) fn average(&self, input: &Tensor, include_pad: bool) -> Result<Tensor> {
        let size = input.numel();
        let (xs, ys, planes) = if self.count == 0 {
            (Vec::new(), Vec::new(), 0)
        } else {
            (
                self.ranges(1, self.width, self.output_width)?,
                self.ranges(0, self.height, self.output_height)?,
                self.count / self.output_height / self.output_width,
            )
        };
        let layout = Layout {
            xs,
            ys,
            planes,
            width: self.width,
            plane_size: size.checked_div(planes).unwrap_or(0),
            padded_divisor: include_pad.then_some(self.kernel[0] as f64 * self.kernel[1] as f64),
            pairs: planes != 0
                && self.kernel == [2; 2]
                && self.stride == [2; 2]
                && self.padding == [0; 2],
        };
        let record = crate::is_grad_enabled() && input.requires_grad();
        if !record && input.dtype() == DType::F32 {
            let output = input.with_f32_data(|v| layout.sums(v, self.count, |s| s as f32));
            return Tensor::from_f32_values(output, self.output_shape.clone());
        }
        let output = if input.dtype() == DType::F32 {
            input.with_f32_data(|v| layout.sums(v, self.count, |s| s))
        } else {
            input.with_f64_data(|v| layout.sums(v, self.count, |s| s))
        };
        if !record {
            return Tensor::new_with_dtype(output, self.output_shape.clone(), input.dtype());
        }
        let shape = input.shape();
        let layout = Rc::new(layout);
        let graph = layout.clone();
        Tensor::operation_with_graph(
            output,
            self.output_shape.clone(),
            vec![input.clone()],
            move |g| {
                let mut dx = vec![0.; size];
                layout.backward(&mut dx, g);
                Ok(vec![dx])
            },
            move |g| {
                let mut edges = Vec::with_capacity(g.numel());
                let width = graph.width;
                graph.visit(|base, ys, xs, divisor| {
                    let coefficient = divisor.recip();
                    edges.push(
                        ys.clone()
                            .flat_map(|y| {
                                xs.clone().map(move |x| (base + y * width + x, coefficient))
                            })
                            .collect(),
                    );
                });
                Ok(vec![higher::linear_adjoint(g, &edges, &shape)?])
            },
        )
    }
}
