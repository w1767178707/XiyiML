use super::{Layout, RowMask, backward_tiles, four_dots, full_dots, pack_rows};
use crate::{DType, Tensor};

// Shorter stripes limit extra work above the causal diagonal on small heads.
const MAX_ROWS: usize = 24;

impl Layout {
    fn stripe_rows(self) -> usize {
        (8 * self.keys.div_ceil(256)).min(MAX_ROWS)
    }

    pub(super) fn checkpoint_scores(self, q: &Tensor, k: &Tensor) -> bool {
        self.dtype == DType::F32
            && (q.requires_grad() || k.requires_grad())
            && self.features == self.values
            && matches!(self.features, 16 | 32 | 64 | 128)
            && self.queries >= 64
            && self.keys >= 128
    }
    pub(super) fn recompute_vjp(
        self,
        saved: &[Vec<f32>; 3],
        mask: Option<&RowMask>,
        g: &[f64],
    ) -> Vec<Vec<f64>> {
        let [q, k, v] = saved;
        let qlen = self.queries * self.features;
        let klen = self.keys * self.features;
        let heads = q.len() / qlen;
        let workers = self.workers(heads);
        let step = heads.div_ceil(workers);
        let mut dq = vec![0.; q.len()];
        let mut dk = vec![0.; heads * klen];
        let mut dv = vec![0.; heads * klen];
        let run = |first: usize, dq: &mut [f64], dk: &mut [f64], dv: &mut [f64]| {
            let packed = self.keys.next_multiple_of(8) * self.features;
            let mut keys = Vec::new();
            let (mut pk, mut pv) = (vec![0.; packed], vec![0.; packed]);
            let mut scratch = vec![0.; 2 * self.stripe_rows() * self.keys];
            for (offset, ((dq, dk), dv)) in dq
                .chunks_exact_mut(qlen)
                .zip(dk.chunks_exact_mut(klen))
                .zip(dv.chunks_exact_mut(klen))
                .enumerate()
            {
                let head = first + offset;
                if offset == 0 || head.is_multiple_of(self.group) {
                    let base = head / self.group * klen;
                    let key_rows = &k[base..][..klen];
                    pack_rows(key_rows, self.features, &mut pk);
                    pack_rows(&v[base..][..klen], self.features, &mut pv);
                    super::pack_columns(key_rows, self.features, &mut keys);
                }
                let q = &q[head * qlen..][..qlen];
                let g = &g[head * qlen..][..qlen];
                let mask = mask.map(|m| (m, m.head_offset(head)));
                let data = [keys.as_flattened(), &pk[..], &pv[..]];
                let grads = [dq, dk, dv];
                match self.features {
                    16 => self.recompute_head::<16>(q, g, data, mask, grads, &mut scratch),
                    32 => self.recompute_head::<32>(q, g, data, mask, grads, &mut scratch),
                    64 => self.recompute_head::<64>(q, g, data, mask, grads, &mut scratch),
                    128 => self.recompute_head::<128>(q, g, data, mask, grads, &mut scratch),
                    _ => unreachable!(),
                }
            }
        };
        std::thread::scope(|scope| {
            let mut parts = dq
                .chunks_mut(step * qlen)
                .zip(dk.chunks_mut(step * klen))
                .zip(dv.chunks_mut(step * klen))
                .enumerate();
            let (_, ((dq, dk), dv)) = parts.next().unwrap();
            for (i, ((dq, dk), dv)) in parts {
                let run = &run;
                scope.spawn(move || run(i * step, dq, dk, dv));
            }
            run(0, dq, dk, dv);
        });
        vec![
            dq,
            self.sum_group_heads(dk, klen),
            self.sum_group_heads(dv, klen),
        ]
    }

    // Keep the four head widths out of the shared worker loop.
    #[inline(never)]
    fn recompute_head<const D: usize>(
        self,
        q: &[f32],
        g: &[f64],
        [keys, pk, pv]: [&[f64]; 3],
        mask: Option<(&RowMask, usize)>,
        [dq, dk, dv]: [&mut [f64]; 3],
        scratch: &mut [f64],
    ) {
        let round = |v: f64| f64::from(v as f32);
        let stripe_rows = self.stripe_rows();
        let (p, ds) = scratch.split_at_mut(stripe_rows * self.keys);
        let mut rows = [[0.; D]; MAX_ROWS];
        let mut upstream = [[0.; D]; MAX_ROWS];
        let mut result = [[0.; D]; MAX_ROWS];
        // Omit a masked suffix only when its zero products cannot carry
        // NaNs. The bounds also keep scaled F32 logits and dY·V finite.
        let skip_future = self.causal.is_some()
            && mask.is_none()
            && self.scale.abs() <= 1e20
            && q.iter().fold(true, |ok, x| ok & (x.abs() <= 1e6))
            && keys.iter().fold(true, |ok, x| ok & (x.abs() <= 1e6))
            && pv.iter().fold(true, |ok, x| ok & x.is_finite())
            && g.iter()
                .fold(true, |ok, x| ok & (x.abs() <= f32::MAX as f64));
        for (block, ((q, g), dx)) in q
            .chunks(stripe_rows * D)
            .zip(g.chunks(stripe_rows * D))
            .zip(dq.chunks_mut(stripe_rows * D))
            .enumerate()
        {
            let first = block * stripe_rows;
            let width = if skip_future {
                self.allowed(first + q.len() / D - 1)
                    .next_multiple_of(8)
                    .min(self.keys)
            } else {
                self.keys
            };
            if width == 0 {
                dx.fill(0.);
                continue;
            }
            let padded = (q.len() / D).next_multiple_of(4);
            let p = &mut p[..padded * width];
            let ds = &mut ds[..padded * width];
            for (dst, src) in rows.iter_mut().zip(q.as_chunks::<D>().0) {
                *dst = src.map(f64::from);
            }
            rows[q.len() / D..padded].fill([0.; D]);
            for (query, scores) in rows
                .as_chunks::<4>()
                .0
                .iter()
                .zip(ds.chunks_exact_mut(4 * width))
            {
                if cfg!(target_feature = "fma") && width.is_multiple_of(8) {
                    full_dots::<D, true>(query, pk, scores, width);
                } else {
                    four_dots(query, pk, scores, width);
                }
            }
            for (r, (scores, prob)) in ds
                .chunks_exact_mut(width)
                .zip(p.chunks_exact_mut(width))
                .enumerate()
            {
                if r >= q.len() / D {
                    prob.fill(0.);
                    continue;
                }
                self.f32_probabilities(scores, prob, mask, first + r);
            }
            let stripe = Self {
                queries: q.len() / D,
                keys: width,
                causal: self.causal.map(|x| x.saturating_add_unsigned(first)),
                ..self
            };
            let partial = padded * D != g.len();
            let seed = if partial {
                upstream.as_flattened_mut()[..g.len()].copy_from_slice(g);
                upstream[..padded].as_flattened()
            } else {
                g
            };
            backward_tiles::<D>(
                stripe,
                [rows[..padded].as_flattened(), keys, pv],
                seed,
                [
                    if partial {
                        result[..padded].as_flattened_mut()
                    } else {
                        dx
                    },
                    &mut dk[..width * D],
                    &mut dv[..width * D],
                ],
                [ds, p],
                &round,
            );
            if partial {
                dx.copy_from_slice(&result.as_flattened()[..dx.len()]);
            }
        }
    }
}
