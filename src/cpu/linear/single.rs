//! Single-precision contractions for same-dtype F32 affine layers.
use super::{WeightCache, row_groups};
use crate::{
    DType, Result, Tensor,
    cpu::{LinearPrecision, with_linear_precision},
};
use std::array;

const LANES: usize = 16;
const ROWS: usize = if cfg!(target_feature = "avx") { 4 } else { 2 };

#[inline(always)]
fn accumulate(sum: f32, a: f32, b: f32) -> f32 {
    if cfg!(target_feature = "fma") {
        a.mul_add(b, sum)
    } else {
        sum + a * b
    }
}

pub(super) struct Packed {
    panels: Vec<[f32; LANES]>,
    tail: Vec<f32>,
    inputs: usize,
    outputs: usize,
}

impl Packed {
    // Make panels from either [out,in] weights or a row-major [in,out] RHS.
    fn pack<const WEIGHT: bool>(right: &[f32], inputs: usize, outputs: usize) -> Self {
        let full = outputs / LANES * LANES;
        let mut panels = Vec::with_capacity((full / LANES) * inputs);
        if WEIGHT {
            super::pack_weight_panels(right, inputs, full, &mut panels);
        } else {
            super::pack_row_panels(right, outputs, full, &mut panels);
        }
        let mut tail = Vec::with_capacity((outputs - full) * inputs);
        if WEIGHT {
            tail.extend_from_slice(&right[full * inputs..]);
        } else {
            for column in full..outputs {
                tail.extend(right.chunks_exact(outputs).map(|row| row[column]));
            }
        }
        Self {
            panels,
            tail,
            inputs,
            outputs,
        }
    }
    pub(super) fn weight(weight: &Tensor, inputs: usize, outputs: usize) -> Self {
        weight.with_f32_data(|v| Self::pack::<true>(v, inputs, outputs))
    }
    fn tile<const R: usize>(&self, x: &[f32], y: &mut [f32]) {
        let k = self.inputs;
        let rows: [&[f32]; R] = array::from_fn(|i| &x[i * k..(i + 1) * k]);
        for (tile, panel) in self.panels.chunks_exact(k).enumerate() {
            let mut sums = [[0.; LANES]; R];
            for (p, weights) in panel.iter().enumerate() {
                for (sum, row) in sums.iter_mut().zip(rows.iter()) {
                    let value = row[p];
                    for (s, &w) in sum.iter_mut().zip(weights) {
                        *s = accumulate(*s, value, w);
                    }
                }
            }
            for (row, sum) in y.chunks_exact_mut(self.outputs).zip(&sums) {
                row[tile * LANES..(tile + 1) * LANES].copy_from_slice(sum);
            }
        }
        let full = self.outputs / LANES * LANES;
        for (row, y) in rows.iter().zip(y.chunks_exact_mut(self.outputs)) {
            for (v, w) in y[full..].iter_mut().zip(self.tail.chunks_exact(k)) {
                *v = row
                    .iter()
                    .zip(w)
                    .fold(0., |s, (&a, &b)| accumulate(s, a, b));
            }
        }
    }
    fn run(&self, x: &[f32], y: &mut [f32]) {
        row_groups(
            y,
            self.inputs,
            self.outputs,
            ROWS,
            4_194_304,
            |first, ys| {
                let m = ys.len() / self.outputs;
                let xs = &x[first * self.inputs..(first + m) * self.inputs];
                // Transposing each row tile groups its broadcasts alongside the
                // packed weights. LLVM can vectorize the fixed-size FMA loops
                // without bounds checks on the reduction index.
                let pack_left = cfg!(target_feature = "fma") && m >= ROWS && self.outputs >= LANES;
                let mut left = if pack_left {
                    vec![[0.; ROWS]; self.inputs]
                } else {
                    Vec::new()
                };
                for (xs, ys) in xs
                    .chunks(ROWS * self.inputs)
                    .zip(ys.chunks_mut(ROWS * self.outputs))
                {
                    if pack_left && xs.len() == ROWS * self.inputs {
                        for (i, row) in xs.chunks_exact(self.inputs).enumerate() {
                            for (a, &v) in left.iter_mut().zip(row) {
                                a[i] = v;
                            }
                        }
                        self.packed_tile(&left, ys);
                    } else if xs.len() == ROWS * self.inputs {
                        self.tile::<ROWS>(xs, ys);
                    } else {
                        for (x, y) in xs
                            .chunks_exact(self.inputs)
                            .zip(ys.chunks_exact_mut(self.outputs))
                        {
                            self.tile::<1>(x, y);
                        }
                    }
                }
            },
        );
    }
    fn packed_tile(&self, left: &[[f32; ROWS]], y: &mut [f32]) {
        for (j, panel) in self.panels.chunks_exact(self.inputs).enumerate() {
            let mut sums = [[0.; LANES]; ROWS];
            for (av, weights) in left.iter().zip(panel) {
                for (sum, &a) in sums.iter_mut().zip(av) {
                    for (v, &b) in sum.iter_mut().zip(weights) {
                        *v = accumulate(*v, a, b);
                    }
                }
            }
            for (row, sum) in y.chunks_exact_mut(self.outputs).zip(sums) {
                row[j * LANES..(j + 1) * LANES].copy_from_slice(&sum);
            }
        }
        let full = self.outputs / LANES * LANES;
        for (j, weights) in self.tail.chunks_exact(self.inputs).enumerate() {
            for (r, row) in y.chunks_exact_mut(self.outputs).enumerate() {
                row[full + j] = left
                    .iter()
                    .zip(weights)
                    .fold(0., |acc, (v, &w)| accumulate(acc, v[r], w));
            }
        }
    }
}

pub(super) fn forward(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    cache: Option<&WeightCache>,
    k: usize,
    n: usize,
    count: usize,
) -> Vec<f32> {
    let mut out = vec![0.; count];
    if count == 0 {
        return out;
    }
    x.with_f32_data(|x| {
        if let Some(cache) = cache {
            cache
                .single
                .packed(w, || Packed::weight(w, k, n))
                .run(x, &mut out);
        } else if x.len() == k {
            w.with_f32_data(|w| {
                super::matrix_vector(x, w, &mut out, accumulate);
            });
        } else {
            Packed::weight(w, k, n).run(x, &mut out);
        }
    });
    if let Some(b) = b {
        b.with_f32_data(|b| {
            for row in out.chunks_exact_mut(n) {
                for (v, &bias) in row.iter_mut().zip(b) {
                    *v += bias;
                }
            }
        });
    }
    out
}

pub(super) fn backward(
    g: &[f64],
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    k: usize,
    n: usize,
) -> Vec<Option<Vec<f64>>> {
    let rows = g.len() / n;
    let g: Vec<_> = g.iter().map(|&v| v as f32).collect();
    let widen = |data: Vec<f32>| data.into_iter().map(f64::from).collect();
    let dx = x.requires_grad().then(|| {
        w.with_f32_data(|w| {
            let mut dx = vec![0.; rows * k];
            if super::use_panels(rows, k, n) {
                Packed::pack::<false>(w, n, k).run(&g, &mut dx);
            } else {
                for (out, up) in dx.chunks_exact_mut(k).zip(g.chunks_exact(n)) {
                    for (&a, weights) in up.iter().zip(w.chunks_exact(k)) {
                        for (v, &weight) in out.iter_mut().zip(weights) {
                            *v = accumulate(*v, a, weight);
                        }
                    }
                }
            }
            widen(dx)
        })
    });
    let dw = w.requires_grad().then(|| {
        x.with_f32_data(|x| {
            if rows == 1 {
                // The engine stores leaf gradients as doubles. A rank-one
                // update can widen each rounded product straight into its slot.
                let mut dw = Vec::with_capacity(k * n);
                for &a in &g {
                    dw.extend(x.iter().map(|&b| f64::from(accumulate(0., a, b))));
                }
                return dw;
            }
            let mut dw = vec![0.; k * n];
            if super::use_panels(rows, k, n) {
                let mut gt = vec![0.; g.len()];
                for (j, col) in gt.chunks_exact_mut(rows).enumerate() {
                    for (v, row) in col.iter_mut().zip(g.chunks_exact(n)) {
                        *v = row[j];
                    }
                }
                Packed::pack::<false>(x, rows, k).run(&gt, &mut dw);
            } else {
                for (up, input) in g.chunks_exact(n).zip(x.chunks_exact(k)) {
                    for (&a, row) in up.iter().zip(dw.chunks_exact_mut(k)) {
                        for (v, &b) in row.iter_mut().zip(input) {
                            *v = accumulate(*v, a, b);
                        }
                    }
                }
            }
            widen(dw)
        })
    });
    let mut v = vec![dx, dw];
    if let Some(b) = b {
        v.push(b.requires_grad().then(|| {
            let mut db = vec![0.; n];
            for row in g.chunks_exact(n) {
                for (v, &a) in db.iter_mut().zip(row) {
                    *v += a;
                }
            }
            widen(db)
        }));
    }
    v
}

/// Build dx = g W and dw = gᵀ x with the same accumulation as the numerical
/// VJP. Calling affine with explicit transposes also keeps these contractions
/// differentiable for the next reverse pass.
pub(super) fn graph_vjp(
    g: &Tensor,
    x: &Tensor,
    w: &Tensor,
    has_bias: bool,
) -> Result<Vec<Option<Tensor>>> {
    let shape = w.shape();
    let (n, k) = (shape[0], shape[1]);
    let rows = x.numel() / k;
    let g = g.reshape(&[rows, n])?.to_dtype(DType::F32)?;
    let x_shape = x.shape();
    let x = x.reshape(&[rows, k])?;
    with_linear_precision(LinearPrecision::Float32, || {
        let dx = super::affine(&g, &w.transpose(0, 1)?, None, None)?.reshape(&x_shape)?;
        // Empty contractions have no input-feature dimension for affine.
        let gt = g.transpose(0, 1)?;
        let dw = if rows == 0 {
            gt.matmul(&x)?
        } else {
            super::affine(&gt, &x.transpose(0, 1)?, None, None)?
        };
        let mut contributions = vec![Some(dx), Some(dw)];
        if has_bias {
            let db = if rows == 0 {
                g.sum_axis(0, false)?
            } else {
                let ones = Tensor::full(&[rows], 1., DType::F32)?;
                super::affine(&ones, &gt, None, None)?
            };
            contributions.push(Some(db));
        }
        Ok(contributions)
    })
}
