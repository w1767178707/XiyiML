use super::{Layout, RowMask};
use crate::Tensor;
use std::{cell::RefCell, sync::OnceLock};

// Six rows of eight doubles keep twelve independent AVX accumulators live.
const ROWS: usize = if cfg!(all(target_feature = "avx", target_feature = "fma")) {
    6
} else if cfg!(target_feature = "avx") {
    4
} else {
    2
};
type Panel = [f64; 8];
type Column = [f64; ROWS];

// QK and PV both contract in the original order. Each F32 product is
// representable exactly in F64, so a hardware FMA preserves the same rounding.
#[inline(always)]
fn product(left: &[Column], right: &[Panel]) -> [Panel; ROWS] {
    let mut sums = [[0.; 8]; ROWS];
    for (a, b) in left.iter().zip(right) {
        for i in 0..ROWS {
            for j in 0..8 {
                sums[i][j] = if cfg!(target_feature = "fma") {
                    a[i].mul_add(b[j], sums[i][j])
                } else {
                    sums[i][j] + a[i] * b[j]
                };
            }
        }
    }
    sums
}

#[derive(Default)]
struct Packed {
    keys: Vec<Panel>,
    values: Vec<Panel>,
    finite_values: bool,
}

impl Packed {
    fn fill(&mut self, layout: Layout, k: &[f32], v: &[f32]) {
        let d = layout.features;
        self.keys.resize(layout.keys.div_ceil(8) * d, [0.; 8]);
        super::pack_rows(k, d, self.keys.as_flattened_mut());
        super::pack_columns(v, layout.values, &mut self.values);
        self.finite_values = v.iter().fold(true, |ok, v| ok & v.is_finite());
    }
}

// Keep just one immutable K/V packing per caller, up to 4 MiB. The
// tensor identities distinguish strided views that share a storage version.
struct Cache {
    key: [(u64, u64); 2],
    slots: Vec<OnceLock<Packed>>,
}

thread_local! {
    static CACHE: RefCell<Option<Cache>> = const { RefCell::new(None) };
}

impl Layout {
    pub(super) fn wide_inference(
        self,
        [q, k, v]: [&Tensor; 3],
        mask: Option<&RowMask>,
        out: &mut [f32],
    ) {
        let mut run = |cached: Option<&[OnceLock<Packed>]>| {
            q.with_f32_data(|q| {
                if let Some(slots) = cached
                    && slots.iter().all(|slot| slot.get().is_some())
                {
                    return self.wide_rows(q, None, mask, out, Some(slots));
                }
                k.with_f32_data(|k| {
                    v.with_f32_data(|v| {
                        self.wide_rows(q, Some([k, v]), mask, out, cached);
                    })
                })
            });
        };
        let heads = k.numel() / (self.keys * self.features);
        let panels = heads
            .saturating_mul(self.keys.next_multiple_of(8))
            .saturating_mul(self.features + self.values);
        if panels > 524_288 {
            return run(None);
        }
        let key = [k, v].map(|t| (t.cache_identity(), t.version()));
        CACHE.with_borrow_mut(|cache| {
            if let Some(c) = cache
                && c.key == key
            {
                c.slots.resize_with(heads, OnceLock::new);
                return run(Some(&c.slots));
            }
            // Do not retain the packed buffers of one-off, changing inputs.
            *cache = Some(Cache {
                key,
                slots: Vec::new(),
            });
            run(None);
        });
    }

    pub(super) fn wide_training(
        self,
        [q, k, v]: &[Vec<f32>; 3],
        mask: Option<&RowMask>,
        out: &mut [f32],
    ) {
        self.wide_rows(q, Some([k, v]), mask, out, None);
    }

    fn wide_rows(
        self,
        q: &[f32],
        raw: Option<[&[f32]; 2]>,
        mask: Option<&RowMask>,
        out: &mut [f32],
        cached: Option<&[OnceLock<Packed>]>,
    ) {
        let heads = out.len() / (self.queries * self.values);
        let work = heads
            .saturating_mul(self.queries)
            .saturating_mul(self.keys)
            .saturating_mul(self.features + self.values);
        let workers = crate::cpu::num_threads()
            .min(12)
            .min(heads * self.queries / 32)
            .min(work.div_ceil(2_097_152))
            .max(1);
        // Split heads share immutable K/V panels within this call. For large
        // batches keep only one reusable pair per worker.
        let kv_heads = heads / self.group;
        let local_slots: Vec<_> = (0..if cached.is_none() && kv_heads < workers {
            kv_heads
        } else {
            0
        })
            .map(|_| OnceLock::new())
            .collect();
        let shared = cached.unwrap_or(&local_slots);
        let run = |first: usize, mut dest: &mut [f32]| {
            let mut local = Packed::default();
            let mut start = first;
            let mut left = vec![[0.; ROWS]; self.features.max(self.keys)];
            let stride = self.keys.next_multiple_of(8);
            let mut scores = vec![0.; ROWS * stride];
            let mut probs = vec![0.; ROWS * self.keys];
            while !dest.is_empty() {
                let head = start / self.queries;
                let offset = start % self.queries;
                let kv = head / self.group;
                let count = (dest.len() / self.values).min(self.queries - offset);
                let pack = |dst: &mut Packed| {
                    let [k, v] = raw.expect("missing K/V packing source");
                    let keys = self.keys * self.features;
                    let values = self.keys * self.values;
                    dst.fill(self, &k[kv * keys..][..keys], &v[kv * values..][..values]);
                };
                let packed = if let Some(slot) = shared.get(kv) {
                    slot.get_or_init(|| {
                        let mut panels = Packed::default();
                        pack(&mut panels);
                        panels
                    })
                } else {
                    if local.keys.is_empty() || head.is_multiple_of(self.group) {
                        pack(&mut local);
                    }
                    &local
                };
                let head_mask = mask.map(|m| (m, m.head_offset(head)));
                let out = dest.split_off_mut(..count * self.values).unwrap();
                let query = &q[start * self.features..][..count * self.features];
                for (block, (q, out)) in query
                    .chunks(ROWS * self.features)
                    .zip(out.chunks_mut(ROWS * self.values))
                    .enumerate()
                {
                    let row = offset + block * ROWS;
                    let rows = out.len() / self.values;
                    let limit = self.allowed(row + rows - 1);
                    for (r, src) in q.chunks_exact(self.features).enumerate() {
                        for (dest, &x) in left.iter_mut().zip(src) {
                            dest[r] = x.into();
                        }
                    }
                    let panels = packed
                        .keys
                        .chunks_exact(self.features)
                        .take(limit.div_ceil(8));
                    for (p, panel) in panels.enumerate() {
                        let sums = product(&left[..self.features], panel);
                        for (s, sum) in scores.chunks_exact_mut(stride).zip(sums) {
                            s[p * 8..p * 8 + 8].copy_from_slice(&sum);
                        }
                    }
                    // Only omit causal suffixes when every skipped 0 * V is finite.
                    let width = if packed.finite_values {
                        limit
                    } else {
                        self.keys
                    };
                    let round = |x: f64| f64::from(x as f32);
                    for (r, (scores, probs)) in scores
                        .chunks_exact_mut(stride)
                        .zip(probs.chunks_exact_mut(self.keys))
                        .take(rows)
                        .enumerate()
                    {
                        self.f32_probabilities(
                            &mut scores[..width],
                            &mut probs[..width],
                            head_mask,
                            row + r,
                        );
                    }
                    // Transpose complete probability columns in one pass.
                    let src: [&[f64]; ROWS] =
                        std::array::from_fn(|r| &probs[r * self.keys..][..width]);
                    for (i, col) in left[..width].iter_mut().enumerate() {
                        for r in 0..ROWS {
                            col[r] = round(src[r][i]);
                        }
                    }
                    for (p, panel) in packed.values.chunks_exact(self.keys).enumerate() {
                        let sums = product(&left[..width], &panel[..width]);
                        for (dest, sum) in out.chunks_exact_mut(self.values).zip(sums) {
                            dest[p * 8..p * 8 + 8].copy_from_slice(&sum.map(|x| x as f32));
                        }
                    }
                }
                start += count;
            }
        };
        if workers == 1 {
            return run(0, out);
        }
        // In an upper-left causal triangle, the first r rows cost roughly r²/2.
        // Split that work evenly within each head, keeping head boundaries intact.
        let boundary = |i: usize| {
            let pos = heads * self.queries * i / workers;
            let row = pos % self.queries;
            let end = if self.causal == Some(0) && self.queries <= self.keys {
                (row as u128 * self.queries as u128).isqrt() as usize
            } else {
                row
            };
            pos - row + end.next_multiple_of(ROWS).min(self.queries)
        };
        std::thread::scope(|scope| {
            let mut remaining = out;
            let mut start = 0;
            for i in 1..workers {
                let end = boundary(i);
                let part = remaining
                    .split_off_mut(..(end - start) * self.values)
                    .unwrap();
                let run = &run;
                scope.spawn(move || run(start, part));
                start = end;
            }
            run(start, remaining);
        });
    }
}
