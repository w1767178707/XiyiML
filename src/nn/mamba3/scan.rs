use super::{checked_elements, invalid};
use crate::{DType, Result, Tensor, func};

#[derive(Clone, Copy)]
struct Scan {
    batch: usize,
    time: usize,
    heads: usize,
    rank: usize,
    width: usize,
    state: usize,
    fp32: bool,
}

/// Differentiable trapezoidal SSM scan. Q and K are rotated `[B,T,H,R,N]`,
/// V is `[B,T,H,R,P]`, coefficients are `[B,T,H,3]` in alpha, beta, gamma order.
/// Both initial matrices are `[B,H,P,N]`. The second is the previous VᵀK.
/// Returns `[B,T,H,R,P]` and the final SSM matrix, both connected to autograd.
pub fn mamba3_scan(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    coefficients: &Tensor,
    initial: &Tensor,
    previous_kv: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let [batch, time, heads, rank, state] = q.shape()[..] else {
        return Err(invalid("Q must be [B,T,H,R,N]"));
    };
    let width = v.shape().last().copied().unwrap_or(0);
    let dtype = q.dtype();
    let dims = [batch, heads, width, state];
    if [batch, time, heads, rank, state, width].contains(&0)
        || k.shape() != q.shape()
        || v.shape() != [batch, time, heads, rank, width]
        || coefficients.shape() != [batch, time, heads, 3]
        || initial.shape() != dims
        || previous_kv.shape() != dims
        || !matches!(dtype, DType::F32 | DType::F64)
        || [k, v, coefficients, initial, previous_kv]
            .iter()
            .any(|t| t.dtype() != dtype)
    {
        return Err(invalid(
            "incompatible scan dimensions or precision (F32/F64 required)",
        ));
    }
    let count = initial
        .numel()
        .checked_add(v.numel())
        .ok_or_else(|| invalid("scan size overflow"))?;
    checked_elements(&[count])?;
    let plan = Scan {
        batch,
        time,
        heads,
        rank,
        width,
        state,
        fp32: dtype == DType::F32,
    };
    let args = [q, k, v, coefficients, initial, previous_kv].map(Clone::clone);
    let _profile = crate::profiler::record_operation("nn::mamba3_scan", &[q, k, v]);
    let arrays = args.each_ref().map(Tensor::data);
    let y = plan.forward(&arrays, count);
    let output = Tensor::operation_with_graph(
        y,
        vec![count],
        args.to_vec(),
        move |g| Ok(plan.backward(&arrays, g)),
        move |g| {
            let (_, vjp) = func::vjp(|a| Ok(vec![plan.replay(a)?]), &args)?;
            vjp.apply(std::slice::from_ref(g), true)
        },
    )?;
    let sequence = output.narrow(0, 0, v.numel())?.reshape(&v.shape())?;
    let last = output
        .narrow(0, v.numel(), initial.numel())?
        .reshape(&dims)?;
    // A decoding cache must not pin a whole prefill allocation.
    Ok((
        sequence,
        if last.requires_grad() {
            last
        } else {
            last.copy()
        },
    ))
}

impl Scan {
    fn replay(&self, args: &[Tensor]) -> Result<Tensor> {
        let (q, k, v, c) = (&args[0], &args[1], &args[2], &args[3]);
        let mut s = args[4].clone();
        let mut prev = args[5].clone();
        let mut out = Vec::with_capacity(self.time);
        for t in 0..self.time as isize {
            let abc = c.select(1, t)?;
            let factor = |i| abc.select(-1, i)?.unsqueeze(-1)?.unsqueeze(-1);
            let kv = v.select(1, t)?.transpose(2, 3)?.matmul(&k.select(1, t)?)?;
            s = s
                .mul(&factor(0)?)?
                .add(&prev.mul(&factor(1)?)?)?
                .add(&kv.mul(&factor(2)?)?)?;
            out.push(q.select(1, t)?.matmul(&s.transpose(2, 3)?)?);
            prev = kv;
        }
        Tensor::concat(&[Tensor::stack(&out, 1)?.flatten()?, s.flatten()?], 0)
    }
    fn index(self, bh: usize, t: usize) -> usize {
        (bh / self.heads * self.time + t) * self.heads + bh % self.heads
    }
    fn outer(self, arrays: &[Vec<f64>; 6], bh: usize, t: usize, out: &mut [f64]) {
        let n = self.state;
        if t == 0 {
            let off = bh * out.len();
            out.copy_from_slice(&arrays[5][off..off + out.len()]);
            return;
        }
        let row = self.index(bh, t - 1) * self.rank;
        for r in row..row + self.rank {
            let k = &arrays[1][r * n..(r + 1) * n];
            let v = &arrays[2][r * self.width..(r + 1) * self.width];
            for (dest, &val) in out.chunks_exact_mut(n).zip(v) {
                if r == row {
                    for (d, &a) in dest.iter_mut().zip(k) {
                        *d = val * a;
                    }
                } else {
                    for (d, &a) in dest.iter_mut().zip(k) {
                        *d += val * a;
                    }
                }
            }
        }
    }
    fn update(self, state: &mut [f64], prev: &[f64], cur: &[f64], coeff: &[f64]) {
        let (a, b, c) = (coeff[0], coeff[1], coeff[2]);
        for ((s, &p), &k) in state.iter_mut().zip(prev).zip(cur) {
            let value = a * *s + b * p + c * k;
            *s = if self.fp32 {
                value as f32 as f64
            } else {
                value
            };
        }
    }
    fn forward(self, arrays: &[Vec<f64>; 6], count: usize) -> Vec<f64> {
        let [q, _, v, c, init, _] = arrays;
        let (n, p) = (self.state, self.width);
        let mut result = vec![0.; count];
        let (out, last) = result.split_at_mut(v.len());
        last.copy_from_slice(init);
        let mut prev = vec![0.; n * p];
        let mut cur = prev.clone();
        for (bh, s) in last.chunks_exact_mut(n * p).enumerate() {
            self.outer(arrays, bh, 0, &mut prev);
            for t in 0..self.time {
                let j = self.index(bh, t);
                self.outer(arrays, bh, t + 1, &mut cur);
                self.update(s, &prev, &cur, &c[j * 3..]);
                for r in j * self.rank..(j + 1) * self.rank {
                    let query = &q[r * n..(r + 1) * n];
                    for (y, row) in out[r * p..(r + 1) * p].iter_mut().zip(s.chunks_exact(n)) {
                        *y = row.iter().zip(query).map(|(a, b)| a * b).sum();
                    }
                }
                std::mem::swap(&mut prev, &mut cur);
            }
        }
        result
    }
    fn backward(self, arrays: &[Vec<f64>; 6], seed: &[f64]) -> Vec<Vec<f64>> {
        let [q, k, v, c, init, _] = arrays;
        let (n, p) = (self.state, self.width);
        let size = n * p;
        let [mut dq, mut dk, mut dv, mut dc, mut ds0, mut dkv0] =
            arrays.each_ref().map(|x| vec![0.; x.len()]);
        let mut prev = vec![0.; size];
        let mut cur = prev.clone();
        // Recompute one block at a time. Only O(sqrt(T)) state matrices per head are live.
        let block = self.time.isqrt();
        for bh in 0..self.batch * self.heads {
            let off = bh * size;
            let range = off..off + size;
            let mut ds = seed[v.len() + off..v.len() + off + size].to_vec();
            let mut next = vec![0.; size];
            let mut state = init[range.clone()].to_vec();
            let mut checkpoints = vec![state.clone()];
            self.outer(arrays, bh, 0, &mut prev);
            for t in 0..(self.time - 1) / block * block {
                self.outer(arrays, bh, t + 1, &mut cur);
                self.update(&mut state, &prev, &cur, &c[3 * self.index(bh, t)..]);
                if (t + 1) % block == 0 {
                    checkpoints.push(state.clone());
                }
                std::mem::swap(&mut prev, &mut cur);
            }
            let mut cache = vec![vec![0.; size]; block + 1];
            for (i, first) in checkpoints.iter().enumerate().rev() {
                let start = i * block;
                let end = (start + block).min(self.time);
                state.copy_from_slice(first);
                self.outer(arrays, bh, start, &mut prev);
                cache[0].copy_from_slice(first);
                for t in start..end {
                    self.outer(arrays, bh, t + 1, &mut cur);
                    self.update(&mut state, &prev, &cur, &c[3 * self.index(bh, t)..]);
                    cache[t - start + 1].copy_from_slice(&state);
                    std::mem::swap(&mut prev, &mut cur);
                }
                std::mem::swap(&mut prev, &mut cur);
                for t in (start..end).rev() {
                    let j = self.index(bh, t);
                    let rows = j * self.rank..(j + 1) * self.rank;
                    for r in rows.clone() {
                        for a in 0..p {
                            let grad = seed[r * p + a];
                            for b in 0..n {
                                let idx = a * n + b;
                                dq[r * n + b] += grad * cache[t - start + 1][idx];
                                ds[idx] += grad * q[r * n + b];
                            }
                        }
                    }
                    self.outer(arrays, bh, t, &mut prev);
                    for l in 0..size {
                        dc[3 * j] += ds[l] * cache[t - start][l];
                        dc[3 * j + 1] += ds[l] * prev[l];
                        dc[3 * j + 2] += ds[l] * cur[l];
                        cur[l] = next[l] + c[3 * j + 2] * ds[l];
                        next[l] = c[3 * j + 1] * ds[l];
                        ds[l] *= c[3 * j];
                    }
                    for r in rows {
                        for a in 0..p {
                            for b in 0..n {
                                let d = cur[a * n + b];
                                dk[r * n + b] += d * v[r * p + a];
                                dv[r * p + a] += d * k[r * n + b];
                            }
                        }
                    }
                    std::mem::swap(&mut cur, &mut prev);
                }
            }
            ds0[range.clone()].copy_from_slice(&ds);
            dkv0[range].copy_from_slice(&next);
        }
        vec![dq, dk, dv, dc, ds0, dkv0]
    }
}
