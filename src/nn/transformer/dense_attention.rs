//! Dense and grouped-query attention heads with a fused first-order VJP.
//! Long F32 heads recompute probabilities in blocks during backward.
mod checkpoint;
mod tile;
mod wide;
use tile::{backward_tiles, four_dots, four_weighted, full_dots};

use super::{
    attention_probabilities_with_options,
    streaming::{RowMask, weighted_sum},
};
use crate::{DType, Result, Tensor, nn::AttentionOptions};

#[derive(Clone, Copy)]
struct Layout {
    group: usize,
    queries: usize,
    keys: usize,
    features: usize,
    values: usize,
    scale: f64,
    dtype: DType,
    causal: Option<isize>,
    bounded_causal: bool,
}

pub(super) fn try_forward(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    options: AttentionOptions,
) -> Option<Result<Tensor>> {
    let qs = q.shape();
    let ks = k.shape();
    let vs = v.shape();
    let n = qs.len();
    if n < 2
        || ks.len() != n
        || vs.len() != n
        || ks[..n - 1] != vs[..n - 1]
        || qs[n - 1] != ks[n - 1]
        || qs.contains(&0)
        || vs.contains(&0)
        || qs[n - 2] < 32
        || ks[n - 2] < 32
        || mask.is_some_and(|m| m.requires_grad() && crate::is_grad_enabled())
        || !matches!(q.dtype(), DType::F32 | DType::F64)
        || crate::amp::is_autocast_enabled()
        || options.scale.is_some_and(|s| !s.is_finite())
        || (!options.causal && options.causal_offset != 0)
    {
        return None;
    }
    let group = if options.enable_gqa {
        if n < 3 || qs[..n - 3] != ks[..n - 3] || !qs[n - 3].is_multiple_of(ks[n - 3]) {
            return None;
        }
        qs[n - 3] / ks[n - 3]
    } else {
        if qs[..n - 2] != ks[..n - 2] {
            return None;
        }
        1
    };
    let layout = Layout {
        group,
        queries: qs[n - 2],
        keys: ks[n - 2],
        features: qs[n - 1],
        values: vs[n - 1],
        scale: options
            .scale
            .unwrap_or_else(|| 1.0 / (qs[n - 1] as f64).sqrt()),
        dtype: q.dtype(),
        bounded_causal: cfg!(target_feature = "fma")
            && q.dtype() == DType::F32
            && options.causal
            && options.causal_offset == 0
            && mask.is_none()
            && qs[n - 1] == 8
            && vs[n - 1] == 8
            && qs[n - 2] == ks[n - 2]
            && matches!(ks[n - 2], 128 | 256)
            && options.scale.is_none_or(|s| s.abs() <= 0.5),
        causal: options.causal.then_some(options.causal_offset),
    };
    Some(layout.forward(q, k, v, mask, options))
}

/// Short inference keeps the streaming backend's exact, ordered softmax.
pub(super) fn short_unmasked_f32(q: &[f64], k: &[f64], v: &[f64], out: &mut [f64], scale: f64) {
    let round = |x: f64| f64::from(x as f32);
    let mut packed = [0.; 16 * 8];
    let mut scores = [0.; 4 * 16];
    let mut probabilities = [0.; 4 * 16];
    for (((queries, keys), values), out) in q
        .as_chunks::<128>()
        .0
        .iter()
        .zip(k.as_chunks::<128>().0)
        .zip(v.as_chunks::<128>().0)
        .zip(out.as_chunks_mut::<128>().0)
    {
        pack_rows(keys, 8, &mut packed);
        let values = values.as_chunks::<8>().0;
        for (queries, out) in queries
            .as_chunks::<8>()
            .0
            .as_chunks::<4>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<8>().0.as_chunks_mut::<4>().0)
        {
            full_dots::<8, true>(queries, &packed, &mut scores, 16);
            for score in &mut scores {
                *score = round(round(*score) * scale);
            }
            for (row, prob) in scores
                .as_chunks::<16>()
                .0
                .iter()
                .zip(probabilities.as_chunks_mut::<16>().0)
            {
                crate::tensor::softmax_row(row, prob, false, true);
            }
            four_weighted::<8, true>(&probabilities, values, out, &round);
        }
    }
}

/// Consecutive lanes are independent keys, so the compiler can vectorize a
/// dot product without reassociating its ordered feature reduction.
fn pack_rows(rows: &[impl Copy + Into<f64>], features: usize, packed: &mut [f64]) {
    for (group, dest) in rows
        .chunks(8 * features)
        .zip(packed.chunks_exact_mut(8 * features))
    {
        for (lane, row) in group.chunks_exact(features).enumerate() {
            for (&x, tile) in row.iter().zip(dest.as_chunks_mut::<8>().0) {
                tile[lane] = x.into();
            }
        }
    }
}

// Eight contiguous features per key form a streaming panel for both P·V
// in the forward pass and dS·K in the backward pass.
fn pack_columns(rows: &[f32], features: usize, packed: &mut Vec<[f64; 8]>) {
    packed.clear();
    packed.reserve_exact(rows.len() / 8);
    for col in (0..features).step_by(8) {
        packed.extend(rows.chunks_exact(features).map(|row| {
            let block: &[f32; 8] = row[col..col + 8].try_into().unwrap();
            block.map(f64::from)
        }));
    }
}

fn dots(row: &[f64], packed: &[f64], out: &mut [f64]) {
    for (dest, group) in out.chunks_mut(8).zip(packed.chunks_exact(8 * row.len())) {
        let mut sum = [0.; 8];
        for (&x, tile) in row.iter().zip(group.as_chunks::<8>().0) {
            for (s, &k) in sum.iter_mut().zip(tile) {
                *s += x * k;
            }
        }
        dest.copy_from_slice(&sum[..dest.len()]);
    }
}

fn add_outer(dst: &mut [f64], coefficients: &[f64], row: &[f64]) {
    fn fixed<const D: usize>(dst: &mut [f64], coeff: &[f64], row: &[f64; D]) {
        for (out, &c) in dst.as_chunks_mut::<D>().0.iter_mut().zip(coeff) {
            for (x, &r) in out.iter_mut().zip(row) {
                *x += c * r;
            }
        }
    }
    match row.len() {
        8 => fixed::<8>(dst, coefficients, row.try_into().unwrap()),
        16 => fixed::<16>(dst, coefficients, row.try_into().unwrap()),
        32 => fixed::<32>(dst, coefficients, row.try_into().unwrap()),
        64 => fixed::<64>(dst, coefficients, row.try_into().unwrap()),
        dim => {
            for (out, &c) in dst.chunks_exact_mut(dim).zip(coefficients) {
                super::scores::add_scaled(out, row, c);
            }
        }
    }
}

impl Layout {
    /// Only graph-building backward needs tensor views of the repeated heads.
    fn repeated_heads(self, x: &Tensor) -> Result<Tensor> {
        if self.group == 1 {
            return Ok(x.clone());
        }
        let heads = x.shape()[x.ndim() - 3];
        let indices = (0..heads * self.group)
            .map(|i| i / self.group)
            .collect::<Vec<_>>();
        x.index_select(-3, &indices)
    }

    fn sum_group_tensor(self, x: Tensor) -> Result<Tensor> {
        if self.group == 1 {
            return Ok(x);
        }
        let mut shape = x.shape();
        let axis = shape.len() - 3;
        shape[axis] /= self.group;
        // Flatten batch dimensions first so grouping also supports rank-32 inputs.
        let heads = shape[..=axis].iter().product();
        let width = shape[axis + 1] * shape[axis + 2];
        x.reshape(&[heads, self.group, width])?
            .sum_axis(1, false)?
            .reshape(&shape)
    }

    /// Merge independent head gradients in query-head order, as index_select's
    /// backward does. Reuse the gradient allocation for the compact result.
    fn sum_group_heads(self, mut dx: Vec<f64>, width: usize) -> Vec<f64> {
        if self.group == 1 {
            return dx;
        }
        let count = dx.len() / self.group;
        for group in dx.chunks_exact_mut(width * self.group) {
            let (first, rest) = group.split_at_mut(width);
            for head in rest.chunks_exact(width) {
                for (sum, &x) in first.iter_mut().zip(head) {
                    *sum += x;
                }
            }
        }
        for kv in 1..count / width {
            let start = kv * self.group * width;
            dx.copy_within(start..start + width, kv * width);
        }
        dx.truncate(count);
        dx
    }

    fn full_tile(self) -> bool {
        cfg!(target_feature = "fma")
            && self.dtype == DType::F32
            && self.causal.is_none()
            && self.features == 8
            && self.values == 8
            && self.queries == self.keys
            && matches!(self.keys, 128 | 256)
    }

    fn allowed(self, query: usize) -> usize {
        self.causal.map_or(self.keys, |offset| {
            (query as i128 + offset as i128 + 1).clamp(0, self.keys as i128) as usize
        })
    }

    // Scan valid logits while scaling them. The common finite range can
    // skip the mask checks and writes to the unused score suffix.
    fn f32_probabilities(
        self,
        scores: &mut [f64],
        probs: &mut [f64],
        mask: Option<(&RowMask, usize)>,
        row: usize,
    ) {
        let valid = self.allowed(row);
        let round = |v: f64| f64::from(v as f32);
        let mut bounded = mask.is_none() && valid != 0;
        // For a scale exactly representable as F32, the widened product is
        // exact in F64. Round at the same two points with fewer conversions.
        let scale = self.scale as f32;
        if f64::from(scale) == self.scale {
            for x in &mut scores[..valid] {
                *x = f64::from((*x as f32) * scale);
                bounded &= x.abs() <= 4.0;
            }
        } else {
            for x in &mut scores[..valid] {
                *x = round(round(*x) * self.scale);
                bounded &= x.abs() <= 4.0;
            }
        }
        if bounded {
            bounded_probabilities::<false>(&scores[..valid], &mut probs[..valid]);
            probs[valid..].fill(0.);
            return;
        }
        if let Some((mask, base)) = mask {
            mask.add(base, row, &mut scores[..valid], &round);
        }
        scores[valid..].fill(f64::NEG_INFINITY);
        probabilities(scores, probs, valid, self.dtype);
    }

    fn forward(
        self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        options: AttentionOptions,
    ) -> Result<Tensor> {
        let _event = crate::profiler::record_operation("nn::dense_attention", &[q, k, v]);
        let training = crate::is_grad_enabled() && [q, k, v].iter().any(|x| x.requires_grad());
        let mut shape = q.shape();
        let n = shape.len();
        shape[n - 1] = self.keys;
        let row_mask = mask
            .map(|m| RowMask::new(m, &shape, self.dtype))
            .transpose()?;
        shape[n - 1] = self.values;
        let elements = crate::nn::checked_elements(&shape)?;
        let checkpoint = training && self.checkpoint_scores(q, k);
        if (!training || checkpoint)
            && self.dtype == DType::F32
            && self.features >= 16
            && self.values >= 16
            && self.values.is_multiple_of(8)
        {
            if !checkpoint {
                return Tensor::cpu_f32_destination(shape, |out| {
                    self.wide_inference([q, k, v], row_mask.as_ref(), out);
                });
            }
            let mut output = vec![0.; elements];
            let heads = q.numel() / (self.queries * self.features);
            crate::nn::checked_elements(&[heads, self.keys, self.features])?;
            let copy = |t: &Tensor| t.with_f32_data(<[f32]>::to_vec);
            let snapshots = [copy(q), copy(k), copy(v)];
            self.wide_training(&snapshots, row_mask.as_ref(), &mut output);
            let [q, k, v] = [q, k, v].map(Tensor::clone);
            let graph_mask = mask.map(Tensor::copy);
            return Tensor::operation_f32_with_graph(
                output,
                shape,
                vec![q.clone(), k.clone(), v.clone()],
                move |g| Ok(self.recompute_vjp(&snapshots, row_mask.as_ref(), g)),
                move |g| self.graph_vjp([&q, &k, &v], graph_mask.as_ref(), options, g),
            );
        }
        let mut output = vec![0.; elements];
        let heads = q.numel() / (self.queries * self.features);
        let count = if training {
            if self.group > 1 {
                crate::nn::checked_elements(&[heads, self.keys, self.features])?;
                crate::nn::checked_elements(&[heads, self.keys, self.values])?;
            }
            crate::nn::checked_elements(&[heads, self.queries, self.keys])?
        } else {
            0
        };
        let mut saved = vec![0.; count];
        let mut evaluate = |query: &[f64], key: &[f64], value: &[f64]| {
            if self.dtype == DType::F32 {
                self.forward_heads(
                    [query, key, value],
                    row_mask.as_ref(),
                    &mut output,
                    &mut saved,
                    |x| f64::from(x as f32),
                );
            } else {
                self.forward_heads(
                    [query, key, value],
                    row_mask.as_ref(),
                    &mut output,
                    &mut saved,
                    |x| x,
                );
            }
        };
        let fixed_scores = !q.requires_grad() && !k.requires_grad();
        let snapshots = if !training || fixed_scores {
            q.with_f64_data(|q| k.with_f64_data(|k| v.with_f64_data(|v| evaluate(q, k, v))));
            None
        } else {
            let (query, key, value) = (q.data(), k.data(), v.data());
            evaluate(&query, &key, &value);
            Some((query, key, value))
        };
        if !training {
            return Tensor::new_with_dtype(output, shape, self.dtype);
        }
        let (q, k, v) = (q.clone(), k.clone(), v.clone());
        // The math VJP recomputes the forward probabilities on demand. Keep the
        // forward mask values stable even when the caller reuses its mask buffer.
        let graph_mask = mask.map(Tensor::copy);
        if fixed_scores {
            let parents = vec![q.clone(), k.clone(), v.clone()];
            // With fixed scores only V receives a gradient. Keep P in the
            // forward storage dtype; no Q/K/V value snapshot is needed.
            let graph_vjp = move |g: &Tensor| {
                let k = self.repeated_heads(&k)?;
                let p = attention_probabilities_with_options(&q, &k, graph_mask.as_ref(), options)?;
                let dv = self.sum_group_tensor(p.transpose_dim(-2, -1)?.matmul(g)?)?;
                Ok(vec![None, None, Some(dv)])
            };
            if self.dtype == DType::F32 {
                let probabilities: Vec<f32> = saved.into_iter().map(|x| x as f32).collect();
                return Tensor::operation_with_optional_vjp(
                    output,
                    shape,
                    self.dtype,
                    parents,
                    move |g| Ok(vec![None, None, Some(self.value_vjp(&probabilities, g))]),
                    graph_vjp,
                );
            }
            return Tensor::operation_with_optional_vjp(
                output,
                shape,
                self.dtype,
                parents,
                move |g| Ok(vec![None, None, Some(self.value_vjp(&saved, g))]),
                graph_vjp,
            );
        }
        let (query, key, value) = snapshots.unwrap();
        Tensor::operation_with_graph(
            output,
            shape,
            vec![q.clone(), k.clone(), v.clone()],
            move |g| {
                Ok(if self.dtype == DType::F32 {
                    self.backward(&query, &key, &value, &saved, g, |x| f64::from(x as f32))
                } else {
                    self.backward(&query, &key, &value, &saved, g, |x| x)
                })
            },
            move |g| self.graph_vjp([&q, &k, &v], graph_mask.as_ref(), options, g),
        )
    }

    fn graph_vjp(
        self,
        [q, k, v]: [&Tensor; 3],
        mask: Option<&Tensor>,
        options: AttentionOptions,
        g: &Tensor,
    ) -> Result<Vec<Tensor>> {
        let k = self.repeated_heads(k)?;
        let v = self.repeated_heads(v)?;
        let p = attention_probabilities_with_options(q, &k, mask, options)?;
        let dp = g.matmul(&v.transpose_dim(-2, -1)?)?;
        let correction = dp.mul(&p)?.sum_axis(p.ndim() - 1, true)?;
        let ds = p.mul(&dp.sub(&correction)?)?;
        let ds = if let Some(offset) = self.causal {
            ds.tril(offset)?
        } else {
            ds
        };
        let ds = ds.scale(self.scale)?;
        Ok(vec![
            ds.matmul(&k)?,
            self.sum_group_tensor(ds.transpose_dim(-2, -1)?.matmul(q)?)?,
            self.sum_group_tensor(p.transpose_dim(-2, -1)?.matmul(g)?)?,
        ])
    }

    fn value_vjp<T: Copy + Into<f64>>(self, probabilities: &[T], gradient: &[f64]) -> Vec<f64> {
        let heads = gradient.len() / (self.queries * self.values);
        let per_head = self.keys * self.values;
        let mut dv = vec![0.; heads * per_head];
        for ((p, grad), out) in probabilities
            .chunks_exact(self.queries * self.keys)
            .zip(gradient.chunks_exact(self.queries * self.values))
            .zip(dv.chunks_exact_mut(per_head))
        {
            for (p, grad) in p
                .chunks_exact(self.keys)
                .zip(grad.chunks_exact(self.values))
            {
                for (dest, &weight) in out.chunks_exact_mut(self.values).zip(p) {
                    super::scores::add_scaled(dest, grad, weight.into());
                }
            }
        }
        self.sum_group_heads(dv, per_head)
    }

    fn forward_heads(
        self,
        [q, k, v]: [&[f64]; 3],
        mask: Option<&RowMask>,
        out: &mut [f64],
        mut saved: &mut [f64],
        round: impl Fn(f64) -> f64 + Sync,
    ) {
        let per_head = self.queries * self.values;
        let heads = out.len() / per_head;
        let workers = self.workers(heads);
        let step = heads.div_ceil(workers);
        let run = |first: usize, dest: &mut [f64], mut saved: &mut [f64]| {
            let mut packed = vec![0.; self.keys.div_ceil(8) * 8 * self.features];
            let tile = if cfg!(target_feature = "avx")
                && self.causal.is_none()
                && self.features == self.values
                && self.features == 8
            {
                4
            } else {
                1
            };
            let mut scores = vec![0.; tile * self.keys];
            let mut scratch = if saved.is_empty() {
                vec![0.; tile * self.keys]
            } else {
                Vec::new()
            };
            for (local, head) in dest.chunks_exact_mut(per_head).enumerate() {
                let i = first + local;
                let head_offset = mask.map_or(0, |m| m.head_offset(i));
                let queries =
                    &q[i * self.queries * self.features..(i + 1) * self.queries * self.features];
                let kv = i / self.group;
                let keys = &k[kv * self.keys * self.features..(kv + 1) * self.keys * self.features];
                let values = &v[kv * self.keys * self.values..(kv + 1) * self.keys * self.values];
                // With eight unit-bounded features the rounded QK dot is at
                // most eight. At this scale every logit meets the existing
                // degree-eight exponential's [-4, 4] contract without a row scan.
                let unit_scores = self.full_tile()
                    && workers == 1
                    && heads == 16
                    && (self.queries == 256 || saved.is_empty())
                    && mask.is_none()
                    && self.scale.abs() <= 0.5
                    && queries.iter().chain(keys).all(|x| x.abs() <= 1.);
                if local == 0 || i.is_multiple_of(self.group) {
                    pack_rows(keys, self.features, &mut packed);
                }
                if self.bounded_causal
                    && queries.iter().chain(keys).all(|x| x.abs() <= 1.)
                    && values.iter().all(|x| x.is_finite())
                {
                    let tape_len = if saved.is_empty() {
                        0
                    } else {
                        self.keys * self.queries
                    };
                    tile::causal_head(
                        queries,
                        &packed,
                        values,
                        head,
                        saved.split_off_mut(..tape_len).unwrap(),
                        self.scale,
                    );
                    continue;
                }
                let tiled = if tile == 4 { self.queries / 4 * 4 } else { 0 };
                for (block, (rows, dest)) in queries[..tiled * self.features]
                    .chunks_exact(4 * self.features)
                    .zip(head[..tiled * self.values].chunks_exact_mut(4 * self.values))
                    .enumerate()
                {
                    let queries = rows.as_chunks::<8>().0.try_into().unwrap();
                    if self.full_tile() {
                        full_dots::<8, true>(queries, &packed, &mut scores, self.keys);
                    } else {
                        four_dots::<8>(queries, &packed, &mut scores, self.keys);
                    }
                    let probs = if saved.is_empty() {
                        &mut scratch[..]
                    } else {
                        saved.split_off_mut(..4 * self.keys).unwrap()
                    };
                    for (r, (scores, probs)) in scores
                        .chunks_exact_mut(self.keys)
                        .zip(probs.chunks_exact_mut(self.keys))
                        .enumerate()
                    {
                        for s in &mut *scores {
                            *s = round(round(*s) * self.scale);
                        }
                        if let Some(mask) = mask {
                            mask.add(head_offset, block * 4 + r, scores, &round);
                        }
                        if unit_scores {
                            bounded_probabilities::<false>(scores, probs);
                        } else {
                            probabilities(scores, probs, self.keys, self.dtype);
                        }
                    }
                    let values = values.as_chunks::<8>().0;
                    let output = dest.as_chunks_mut::<8>().0.try_into().unwrap();
                    if self.full_tile() {
                        four_weighted::<8, true>(probs, values, output, &round);
                    } else {
                        four_weighted::<8, false>(probs, values, output, &round);
                    }
                }
                let scores = &mut scores[..self.keys];
                for (index, (query, output)) in queries[tiled * self.features..]
                    .chunks_exact(self.features)
                    .zip(head[tiled * self.values..].chunks_exact_mut(self.values))
                    .enumerate()
                {
                    let j = tiled + index;
                    let allowed = self.allowed(j);
                    dots(query, &packed, &mut scores[..allowed]);
                    for x in &mut scores[..allowed] {
                        *x = round(round(*x) * self.scale);
                    }
                    if let Some(mask) = mask {
                        mask.add(head_offset, j, &mut scores[..allowed], &round);
                    }
                    scores[allowed..].fill(f64::NEG_INFINITY);
                    let probs = if saved.is_empty() {
                        &mut scratch[..self.keys]
                    } else {
                        saved.split_off_mut(..self.keys).unwrap()
                    };
                    probabilities(scores, probs, allowed, self.dtype);
                    weighted_sum(output, probs, values, &round);
                }
            }
        };
        if workers == 1 {
            run(0, out, saved);
        } else {
            std::thread::scope(|scope| {
                let mut chunks = out.chunks_mut(step * per_head).enumerate();
                // Let the caller process a head group while its peers run.
                let local = {
                    let (_, chunk) = chunks.next().unwrap();
                    let count = if saved.is_empty() {
                        0
                    } else {
                        chunk.len() / self.values * self.keys
                    };
                    (chunk, saved.split_off_mut(..count).unwrap())
                };
                for (i, chunk) in chunks {
                    let saved_count = if saved.is_empty() {
                        0
                    } else {
                        chunk.len() / self.values * self.keys
                    };
                    let tape = saved.split_off_mut(..saved_count).unwrap();
                    let run = &run;
                    scope.spawn(move || run(i * step, chunk, tape));
                }
                run(0, local.0, local.1);
            });
        }
    }

    fn workers(self, heads: usize) -> usize {
        if heads
            .saturating_mul(self.queries)
            .saturating_mul(self.keys)
            .saturating_mul(self.features + self.values)
            >= 1_048_576
        {
            crate::cpu::num_threads().min(heads).min(16)
        } else {
            1
        }
    }

    fn backward(
        self,
        q: &[f64],
        k: &[f64],
        v: &[f64],
        p: &[f64],
        g: &[f64],
        round: impl Fn(f64) -> f64 + Sync,
    ) -> Vec<Vec<f64>> {
        let (mut dq, mut dk, mut dv) = (
            vec![0.; q.len()],
            vec![0.; k.len() * self.group],
            vec![0.; v.len() * self.group],
        );
        let heads = q.len() / (self.queries * self.features);
        let workers = self.workers(heads);
        let step = heads.div_ceil(workers);
        let run = |first: usize, dq: &mut [f64], dk: &mut [f64], dv: &mut [f64]| {
            let mut packed = vec![0.; self.keys.div_ceil(8) * 8 * self.values];
            let tiled =
                self.features == self.values && self.features == 8 && cfg!(target_feature = "avx");
            let tile = if tiled { 4 } else { 1 };
            let mut ds = vec![0.; tile * self.keys];
            let mut pv = vec![0.; tile * self.keys];
            for (local, ((dq, dk), dv)) in dq
                .chunks_exact_mut(self.queries * self.features)
                .zip(dk.chunks_exact_mut(self.keys * self.features))
                .zip(dv.chunks_exact_mut(self.keys * self.values))
                .enumerate()
            {
                let i = first + local;
                let queries =
                    &q[i * self.queries * self.features..(i + 1) * self.queries * self.features];
                let kv = i / self.group;
                let keys = &k[kv * self.keys * self.features..(kv + 1) * self.keys * self.features];
                let values = &v[kv * self.keys * self.values..(kv + 1) * self.keys * self.values];
                let grad = &g[i * self.queries * self.values..(i + 1) * self.queries * self.values];
                let probs = &p[i * self.queries * self.keys..(i + 1) * self.queries * self.keys];
                if local == 0 || i.is_multiple_of(self.group) {
                    pack_rows(values, self.values, &mut packed);
                }
                let processed = if tiled { self.queries / 4 * 4 } else { 0 };
                if self.bounded_causal
                    && queries.iter().chain(keys).all(|x| x.abs() <= 1.)
                    && values.iter().all(|x| x.is_finite())
                    && grad.iter().all(|x| x.abs() <= f64::from(f32::MAX))
                {
                    tile::causal_backward(
                        self,
                        [queries, keys, &packed],
                        [probs, grad],
                        [dq, dk, dv],
                        [&mut ds, &mut pv],
                    );
                } else if tiled {
                    for (i, (saved, out)) in probs
                        .chunks_exact(4 * self.keys)
                        .zip(dq.as_chunks_mut::<32>().0.iter_mut())
                        .enumerate()
                    {
                        let start = i * 32;
                        let block = Self {
                            causal: self.causal.map(|x| x.saturating_add_unsigned(4 * i)),
                            ..self
                        };
                        pv.copy_from_slice(saved);
                        backward_tiles::<8>(
                            block,
                            [&queries[start..start + 32], keys, &packed],
                            &grad[start..start + 32],
                            [out, dk, dv],
                            [&mut ds, &mut pv],
                            &round,
                        );
                    }
                }
                let ds = &mut ds[..self.keys];
                let pv = &mut pv[..self.keys];
                for (idx, (((query, dq), p), grad)) in queries[processed * self.features..]
                    .chunks_exact(self.features)
                    .zip(dq[processed * self.features..].chunks_exact_mut(self.features))
                    .zip(probs[processed * self.keys..].chunks_exact(self.keys))
                    .zip(grad[processed * self.values..].chunks_exact(self.values))
                    .enumerate()
                {
                    let j = processed + idx;
                    dots(grad, &packed, ds);
                    let dot = ds.iter().zip(p).map(|(&g, &p)| g * p).sum::<f64>();
                    for ((ds, pv), &p) in ds.iter_mut().zip(pv.iter_mut()).zip(p) {
                        *ds = (p * (*ds - dot)) * self.scale;
                        *pv = round(p);
                    }
                    ds[self.allowed(j)..].fill(0.);
                    weighted_sum(dq, ds, keys, &|x| x);
                    add_outer(dk, ds, query);
                    add_outer(dv, pv, grad);
                }
            }
        };
        if workers == 1 {
            run(0, &mut dq, &mut dk, &mut dv);
        } else {
            std::thread::scope(|scope| {
                let mut chunks = dq
                    .chunks_mut(step * self.queries * self.features)
                    .zip(dk.chunks_mut(step * self.keys * self.features))
                    .zip(dv.chunks_mut(step * self.keys * self.values))
                    .enumerate();
                let (_, ((dq, dk), dv)) = chunks.next().unwrap();
                for (i, ((dq, dk), dv)) in chunks {
                    let run = &run;
                    scope.spawn(move || run(i * step, dq, dk, dv));
                }
                run(0, dq, dk, dv);
            });
        }
        vec![
            dq,
            self.sum_group_heads(dk, self.keys * self.features),
            self.sum_group_heads(dv, self.keys * self.values),
        ]
    }
}

fn probabilities(scores: &[f64], out: &mut [f64], allowed: usize, dtype: DType) {
    if dtype == DType::F32 && allowed > 0 {
        let row = &scores[..allowed];
        if small_probabilities(row, &mut out[..allowed]) {
            out[allowed..].fill(0.);
            return;
        }
        let peak = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let low = row.iter().copied().fold(f64::INFINITY, f64::min);
        if peak.is_finite() && peak - low <= 4.0 {
            // Evaluate exp(x/16) on [-1/4,0] then square four times. The Taylor
            // remainder is <= (1/4)^11/11! before squaring, well below F32
            // rounding even after normalization. Independent lanes use safe SIMD
            // autovectorization. Wider rows retain the full-range library exp.
            for (dst, &score) in out.iter_mut().zip(row) {
                let x = (score - peak) * (1.0 / 16.0);
                let x2 = x * x;
                let p01 = 1.0 + x;
                let p23 = 0.5 + x * (1.0 / 6.0);
                let p45 = 1.0 / 24.0 + x * (1.0 / 120.0);
                let p67 = 1.0 / 720.0 + x * (1.0 / 5040.0);
                let p89 = 1.0 / 40320.0 + x * (1.0 / 362880.0);
                let x4 = x2 * x2;
                let y = (p01 + x2 * p23)
                    + x4 * ((p45 + x2 * p67) + x4 * (p89 + x2 * (1.0 / 3628800.0)));
                let y2 = y * y;
                let y4 = y2 * y2;
                let y8 = y4 * y4;
                *dst = y8 * y8;
            }
            let inv = 1.0 / out[..allowed].iter().sum::<f64>();
            // min/max can ignore an interior NaN. Match the math path for
            // the entire row, including its masked suffix, in that case.
            if inv.is_finite() {
                for p in &mut out[..allowed] {
                    *p *= inv;
                }
                out[allowed..].fill(0.);
                return;
            }
        }
    }
    crate::tensor::softmax_row(scores, out, false, true);
}

/// Close to zero there is no need to find a row maximum or shift the logits.
/// At |x/32| <= 1/8 the error of the degree-eight Taylor polynomial for exp
/// is below 2.4e-14. Degree eight and five squarings suffice for F32 output.
fn small_probabilities(row: &[f64], out: &mut [f64]) -> bool {
    if !row.iter().fold(true, |valid, &x| {
        valid & ((x.abs() <= 4.0) | (x == f64::NEG_INFINITY))
    }) {
        return false;
    }
    bounded_probabilities::<true>(row, out);
    true
}

fn bounded_probabilities<const MAY_BE_MASKED: bool>(row: &[f64], out: &mut [f64]) {
    // A one-key causal prefix has a constant probability. Its logit gradient
    // must be exactly zero even when exp(x) * (1 / exp(x)) rounds below one.
    if let [score] = row {
        out[0] = if MAY_BE_MASKED && *score == f64::NEG_INFINITY {
            0.
        } else {
            1.
        };
        return;
    }
    let exponential = |v: f64| {
        let x = v * (1.0 / 32.0);
        let x2 = x * x;
        let x4 = x2 * x2;
        let y = (1.0 + x + x2 * (0.5 + x * (1.0 / 6.0)))
            + x4 * ((1.0 / 24.0 + x * (1.0 / 120.0))
                + x2 * (1.0 / 720.0 + x * (1.0 / 5040.0))
                + x4 * (1.0 / 40320.0));
        let a = y * y;
        let b = a * a;
        let c = b * b;
        let power16 = c * c;
        if MAY_BE_MASKED && v == f64::NEG_INFINITY {
            0.0
        } else {
            power16 * power16
        }
    };
    // Sum exactly the same eight lanes as before while they are in registers.
    let (blocks, tail) = out.as_chunks_mut::<8>();
    let (inputs, rem) = row.as_chunks::<8>();
    let mut partial = [0.; 8];
    for (dst, src) in blocks.iter_mut().zip(inputs) {
        for i in 0..8 {
            dst[i] = exponential(src[i]);
            partial[i] += dst[i];
        }
    }
    for (dst, &x) in tail.iter_mut().zip(rem) {
        *dst = exponential(x);
    }
    let sum = partial.iter().chain(tail.iter()).sum::<f64>();
    if sum != 0.0 {
        let inv = 1.0 / sum;
        for p in out {
            *p *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_probabilities_match_two_pass_rounding_and_fallbacks() {
        let layout = Layout {
            group: 1,
            queries: 12,
            keys: 11,
            features: 64,
            values: 64,
            scale: 0.125,
            dtype: DType::F32,
            causal: Some(-1),
            bounded_causal: false,
        };
        for first in [32., 32.00001, f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
            for valid in 0..=layout.keys {
                let mut raw = [first, -32., 5.1, 0., -0., 1e-20, 2.3, 16.7, -9., 19., 3.];
                let mut scaled = [f64::NEG_INFINITY; 11];
                for (s, &x) in scaled[..valid].iter_mut().zip(&raw) {
                    *s = f64::from((f64::from(x as f32) * layout.scale) as f32);
                }
                let mut expected = [0.; 11];
                let mut actual = [f64::NAN; 11];
                probabilities(&scaled, &mut expected, valid, layout.dtype);
                layout.f32_probabilities(&mut raw, &mut actual, None, valid);
                for (x, y) in actual.into_iter().zip(expected) {
                    assert!(x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()));
                }
            }
        }
    }

    #[test]
    fn finite_single_key_prefix_has_unit_probability() {
        for i in -32..=32 {
            let mut out = [0.0; 3];
            probabilities(
                &[f64::from(i) / 8., f64::NEG_INFINITY, f64::NEG_INFINITY],
                &mut out,
                1,
                DType::F32,
            );
            assert_eq!(out, [1., 0., 0.]);
        }
    }

    #[test]
    fn nonfinite_probabilities_agree_with_math_including_masked_suffix() {
        let neg = f64::NEG_INFINITY;
        for (row, allowed) in [
            ([f64::NAN, f64::NAN, f64::NAN], 3),
            ([f64::NAN, f64::NAN, neg], 2),
            ([0.0, f64::NAN, neg], 2),
            ([f64::NAN, neg, neg], 2),
            ([0.0, f64::INFINITY, neg], 2),
            ([neg, 0.0, neg], 2),
            ([neg; 3], 0),
            ([neg; 3], 3),
        ] {
            let mut actual = [1.0; 3];
            let mut expected = [1.0; 3];
            probabilities(&row, &mut actual, allowed, DType::F32);
            crate::tensor::softmax_row(&row, &mut expected, false, true);
            for (a, b) in actual.into_iter().zip(expected) {
                assert!(
                    a == b || a.is_nan() && b.is_nan(),
                    "{row:?}: {a} versus {b}"
                );
            }
        }
    }
}
