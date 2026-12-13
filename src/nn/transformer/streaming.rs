use crate::{DType, Error, Result, Tensor, nn::AttentionOptions};

/// Evaluate one score row at a time. Ordinary batched attention and grouped
/// query heads can read the original K/V directly without repeating heads.
pub(super) fn try_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    options: AttentionOptions,
) -> Option<Result<Tensor>> {
    if !matches!(q.dtype(), DType::F32 | DType::F64)
        || crate::amp::is_autocast_enabled()
        || (crate::is_grad_enabled()
            && ([q, k, v].iter().any(|t| t.requires_grad())
                || mask.is_some_and(Tensor::requires_grad)))
        || options.scale.is_some_and(|s| !s.is_finite())
        || (!options.causal && options.causal_offset != 0)
    {
        return None;
    }
    let (qs, ks, vs) = (q.shape(), k.shape(), v.shape());
    let rank = qs.len();
    if rank < 2
        || ks.len() != rank
        || vs.len() != rank
        || qs.contains(&0)
        || ks.contains(&0)
        || vs.contains(&0)
        || qs[rank - 1] != ks[rank - 1]
        || ks[..rank - 1] != vs[..rank - 1]
    {
        return None;
    }
    let group = if options.enable_gqa {
        if rank < 3
            || qs[..rank - 3] != ks[..rank - 3]
            || !qs[rank - 3].is_multiple_of(ks[rank - 3])
        {
            return None;
        }
        qs[rank - 3] / ks[rank - 3]
    } else {
        if qs[..rank - 2] != ks[..rank - 2] {
            return None;
        }
        1
    };
    let dims = Dims {
        queries: qs[rank - 2],
        keys: ks[rank - 2],
        features: qs[rank - 1],
        values: vs[rank - 1],
        group,
        options,
    };
    let mut shape = qs;
    shape[rank - 1] = dims.values;
    Some((|| {
        let count = crate::nn::checked_elements(&shape)?;
        let mask = mask
            .map(|m| {
                let mut score_shape = shape.clone();
                score_shape[rank - 1] = dims.keys;
                RowMask::new(m, &score_shape, q.dtype())
            })
            .transpose()?;
        let mut output = vec![0.0; count];
        let _event = crate::profiler::record_operation("nn::attention_inference", &[q, k, v]);
        q.with_f64_data(|query| {
            k.with_f64_data(|key| {
                v.with_f64_data(|value| {
                    if cfg!(target_feature = "fma")
                        && q.dtype() == DType::F32
                        && dims.queries == 16
                        && dims.keys == 16
                        && dims.features == 8
                        && dims.values == 8
                        && dims.group == 1
                        && !options.causal
                        && mask.is_none()
                        && matches!(count / 128, 4 | 32)
                        // Keep the original operation order for NaN payloads.
                        && [query,key,value].iter().all(|values|
                            values.iter().fold(true, |finite,x| finite & x.is_finite()))
                    {
                        let scale = options.scale.unwrap_or_else(|| 1.0 / 8.0_f64.sqrt());
                        super::dense_attention::short_unmasked_f32(
                            query,
                            key,
                            value,
                            &mut output,
                            scale,
                        );
                    } else if q.dtype() == DType::F32 {
                        dims.rows(query, key, value, &mut output, mask.as_ref(), |s| {
                            f64::from(s as f32)
                        });
                    } else {
                        dims.rows(query, key, value, &mut output, mask.as_ref(), |s| s);
                    }
                })
            })
        });
        Tensor::new_with_dtype(output, shape, q.dtype())
    })())
}

// Work from the compact mask even when its batch, head, query or key axes
// broadcast. Only the head offset requires mixed-radix indexing.
pub(super) struct RowMask {
    data: Vec<f64>,
    shape: Vec<usize>,
    strides: Vec<usize>,
}

impl RowMask {
    pub(super) fn new(mask: &Tensor, shape: &[usize], dtype: DType) -> Result<Self> {
        let source = mask.shape();
        if source.len() > shape.len() {
            return Err(Error::InvalidShape(
                "attention mask rank exceeds score rank".into(),
            ));
        }
        let mut strides = vec![0; shape.len()];
        let mut stride = 1;
        for (axis, &size) in source.iter().enumerate().rev() {
            let i = shape.len() - source.len() + axis;
            if size != 1 && size != shape[i] {
                return Err(Error::InvalidShape(
                    "attention mask cannot broadcast to scores".into(),
                ));
            }
            if size != 1 {
                strides[i] = stride;
            }
            stride *= size;
        }
        let data = super::mask_values(mask, true, dtype)?.data();
        Ok(Self {
            data,
            shape: shape.to_vec(),
            strides,
        })
    }
    pub(super) fn head_offset(&self, mut head: usize) -> usize {
        let mut offset = 0;
        for i in (0..self.shape.len() - 2).rev() {
            offset += (head % self.shape[i]) * self.strides[i];
            head /= self.shape[i];
        }
        offset
    }
    pub(super) fn add(
        &self,
        head_offset: usize,
        query: usize,
        scores: &mut [f64],
        round: &impl Fn(f64) -> f64,
    ) {
        let rank = self.shape.len();
        let offset = head_offset + query * self.strides[rank - 2];
        let bias = &self.data[offset..];
        if self.strides[rank - 1] == 0 {
            for s in scores {
                *s = round(*s + bias[0]);
            }
        } else {
            for (s, &b) in scores.iter_mut().zip(bias) {
                *s = round(*s + b);
            }
        }
    }
}

struct Dims {
    queries: usize,
    keys: usize,
    features: usize,
    values: usize,
    group: usize,
    options: AttentionOptions,
}
impl Dims {
    fn rows(
        &self,
        q: &[f64],
        k: &[f64],
        v: &[f64],
        output: &mut [f64],
        mask: Option<&RowMask>,
        round: impl Fn(f64) -> f64 + Sync,
    ) {
        let scale = self
            .options
            .scale
            .unwrap_or_else(|| 1.0 / (self.features as f64).sqrt());
        let per_head = self.queries * self.values;
        let trims_keys =
            self.options.causal && (self.options.causal_offset as i128 + 1) < self.keys as i128;
        let run_heads = |first_head: usize, output: &mut [f64]| {
            let mut scores = vec![0.; self.keys];
            let mut probabilities = vec![0.; self.keys];
            for (local_head, (query, dest)) in q[first_head * self.queries * self.features..]
                .chunks_exact(self.queries * self.features)
                .zip(output.chunks_exact_mut(self.queries * self.values))
                .enumerate()
            {
                let head = first_head + local_head;
                let first = (head / self.group) * self.keys;
                let head_offset = mask.map_or(0, |m| m.head_offset(head));
                let key = &k[first * self.features..(first + self.keys) * self.features];
                let values = &v[first * self.values..(first + self.keys) * self.values];
                // Masked probabilities still multiply NaN or infinite values.
                let skip_suffix = trims_keys && values.iter().all(|x| x.is_finite());
                for (i, (row, out)) in query
                    .chunks_exact(self.features)
                    .zip(dest.chunks_exact_mut(self.values))
                    .enumerate()
                {
                    let allowed = if self.options.causal {
                        (i as i128 + 1 + self.options.causal_offset as i128)
                            .clamp(0, self.keys as i128) as usize
                    } else {
                        self.keys
                    };
                    super::scores::dot_rows(row, key, &mut scores[..allowed]);
                    for score in &mut scores[..allowed] {
                        *score = round(round(*score) * scale);
                    }
                    if let Some(mask) = mask {
                        mask.add(head_offset, i, &mut scores[..allowed], &round);
                    }
                    if skip_suffix && allowed < self.keys {
                        let prefix = &mut probabilities[..allowed];
                        crate::tensor::softmax_row(&scores[..allowed], prefix, false, true);
                        if prefix.first().is_none_or(|p| p.is_finite()) {
                            weighted_sum(out, prefix, values, &round);
                            continue;
                        }
                    }
                    scores[allowed..].fill(f64::NEG_INFINITY);
                    crate::tensor::softmax_row(&scores, &mut probabilities, false, true);
                    weighted_sum(out, &probabilities, values, &round);
                }
            }
        };
        let heads = output.len() / per_head;
        let operations = heads
            .saturating_mul(self.queries)
            .saturating_mul(self.keys)
            .saturating_mul(self.features.saturating_add(self.values));
        let workers = if operations >= 1_048_576 {
            crate::cpu::num_threads().min(heads).min(16)
        } else {
            1
        };
        if workers <= 1 {
            run_heads(0, output);
        } else {
            let heads_per_worker = heads.div_ceil(workers);
            std::thread::scope(|scope| {
                let run = &run_heads;
                for (i, chunk) in output.chunks_mut(heads_per_worker * per_head).enumerate() {
                    scope.spawn(move || run(i * heads_per_worker, chunk));
                }
            });
        }
    }
}

pub(super) fn weighted_sum(
    out: &mut [f64],
    probabilities: &[f64],
    values: &[f64],
    round: &impl Fn(f64) -> f64,
) {
    fn fixed<const D: usize>(
        out: &mut [f64],
        probs: &[f64],
        values: &[f64],
        round: &impl Fn(f64) -> f64,
    ) {
        let mut sum = [0.; D];
        for (&p, v) in probs.iter().zip(values.as_chunks::<D>().0) {
            let p = round(p);
            for (s, &x) in sum.iter_mut().zip(v) {
                *s += p * x;
            }
        }
        out.copy_from_slice(&sum);
    }
    match out.len() {
        8 => fixed::<8>(out, probabilities, values, round),
        16 => fixed::<16>(out, probabilities, values, round),
        32 => fixed::<32>(out, probabilities, values, round),
        64 => fixed::<64>(out, probabilities, values, round),
        d => {
            for (&p, v) in probabilities.iter().zip(values.chunks_exact(d)) {
                super::scores::add_scaled(out, v, round(p));
            }
        }
    }
}
