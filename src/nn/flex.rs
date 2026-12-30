//! Differentiable tiled CPU attention with reusable block masks.
use super::transformer::{attention_scores_with_options, safe_attention_softmax};
use super::{AttentionOptions, checked_elements, scaled_dot_product_attention_with_options};
use crate::{Error, Result, Tensor};

#[derive(Clone, Debug)]
struct Tile {
    columns: Vec<usize>,
    blocked: Option<Tensor>,
}

/// A reusable mask over [batch, query head, query token, key token].
/// A singleton batch or head dimension is shared. Fully masked key blocks
/// are omitted before the query/key multiplication.
#[derive(Clone, Debug)]
pub struct BlockMask {
    shape: [usize; 4],
    rows: usize,
    tiles: Vec<Tile>,
}
impl BlockMask {
    /// Construct from a keep predicate in absolute token coordinates.
    pub fn new(
        shape: [usize; 4],
        block_size: [usize; 2],
        keep: impl Fn(usize, usize, usize, usize) -> bool,
    ) -> Result<Self> {
        let [b, h, m, n] = shape;
        let [rows, cols] = block_size;
        if shape.contains(&0) || block_size.contains(&0) {
            return Err(Error::InvalidShape(
                "attention mask and block sizes must be positive".into(),
            ));
        }
        checked_elements(&shape)?;
        let mut tiles = Vec::with_capacity(checked_elements(&[b, h, m.div_ceil(rows)])?);
        for batch in 0..b {
            for head in 0..h {
                for start in (0..m).step_by(rows) {
                    let height = rows.min(m - start);
                    let mut columns = Vec::new();
                    let mut mask = Vec::new();
                    // Build in column order to discard empty blocks without a second
                    // call to the predicate. Transpose only partially masked tiles.
                    for col in (0..n).step_by(cols) {
                        let end = col + cols.min(n - col);
                        let offset = mask.len();
                        for j in col..end {
                            mask.extend((start..start + height).map(|i| !keep(batch, head, i, j)));
                        }
                        if mask[offset..].iter().all(|&v| v) {
                            mask.truncate(offset);
                        } else {
                            columns.extend(col..end);
                        }
                    }
                    let blocked = if mask.iter().any(|&v| v) {
                        Some(Tensor::from_bool(mask, [columns.len(), height])?.transpose(0, 1)?)
                    } else {
                        None
                    };
                    tiles.push(Tile { columns, blocked });
                }
            }
        }
        Ok(Self { shape, rows, tiles })
    }
    pub fn shape(&self) -> [usize; 4] {
        self.shape
    }

    /// Expand shared block decisions to a boolean keep-mask for dense attention.
    /// A true entry permits the corresponding query/key pair.
    pub fn to_keep_mask(&self) -> Result<Tensor> {
        let [b, h, m, n] = self.shape;
        let mut keep = vec![false; checked_elements(&self.shape)?];
        for batch in 0..b {
            for head in 0..h {
                for start in (0..m).step_by(self.rows) {
                    let tile = self.tile(batch, head, start);
                    let blocked = tile.blocked.as_ref().map(Tensor::data_bool).transpose()?;
                    for i in 0..self.rows.min(m - start) {
                        let base = ((batch * h + head) * m + start + i) * n;
                        for (j, &col) in tile.columns.iter().enumerate() {
                            keep[base + col] = blocked
                                .as_ref()
                                .is_none_or(|x| !x[i * tile.columns.len() + j]);
                        }
                    }
                }
            }
        }
        Tensor::from_bool(keep, self.shape)
    }

    fn tile(&self, batch: usize, head: usize, start: usize) -> &Tile {
        let [b, h, m, _] = self.shape;
        &self.tiles[((batch % b) * h + (head % h)) * m.div_ceil(self.rows) + start / self.rows]
    }
}

/// Absolute positions for a score matrix of shape [rows, key_indices.len()].
#[derive(Debug, Clone, Copy)]
pub struct ScoreTile<'a> {
    pub batch: usize,
    pub head: usize,
    pub query_start: usize,
    pub key_indices: &'a [usize],
}

/// The callback receives scaled scores before masking. Tensor operations inside
/// the callback also differentiate captured model parameters.
pub type ScoreMod<'a> = dyn Fn(&Tensor, ScoreTile<'_>) -> Result<Tensor> + 'a;

/// CPU attention over [batch, heads, tokens, width] tensors. The score modifier
/// operates on a complete tile at a time and must preserve shape and dtype.
/// Supply positional constraints via the block mask. With no modifier or mask
/// the regular SDPA implementation is used.
pub fn flex_attention(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    score_mod: Option<&ScoreMod<'_>>,
    mask: Option<&BlockMask>,
    options: AttentionOptions,
) -> Result<Tensor> {
    let (qs, ks, vs) = (query.shape(), key.shape(), value.shape());
    let (&[b, h, m, d], &[bk, hk, n, dk], &[bv, hv, nv, dv]) =
        (qs.as_slice(), ks.as_slice(), vs.as_slice())
    else {
        return Err(Error::InvalidShape(
            "flex attention expects rank-4 inputs".into(),
        ));
    };
    if qs.contains(&0)
        || ks.contains(&0)
        || dv == 0
        || b != bk
        || b != bv
        || n != nv
        || hk != hv
        || d != dk
        || !h.is_multiple_of(hk)
        || (!options.enable_gqa && h != hk)
    {
        return Err(Error::InvalidShape(
            "incompatible flex attention dimensions".into(),
        ));
    }
    if query.dtype() != key.dtype()
        || query.dtype() != value.dtype()
        || !query.dtype().is_floating()
    {
        return Err(Error::InvalidArgument(
            "flex attention requires matching floating dtypes".into(),
        ));
    }
    if mask.is_none() && score_mod.is_none() {
        return scaled_dot_product_attention_with_options(query, key, value, None, options, None);
    }
    if options.causal || options.causal_offset != 0 || options.scale.is_some_and(|s| !s.is_finite())
    {
        return Err(Error::InvalidArgument(
            "use a block mask for causality and a finite scale".into(),
        ));
    }
    if let Some(mask) = mask {
        let [bm, hm, qm, km] = mask.shape;
        if (bm != 1 && bm != b) || (hm != 1 && hm != h) || qm != m || km != n {
            return Err(Error::InvalidShape(
                "block mask does not fit attention scores".into(),
            ));
        }
    }
    checked_elements(&[b, h, m, dv])?;
    let rows = mask.map_or(m.min(128), |a| a.rows);
    let all: Vec<_> = if mask.is_none() {
        (0..n).collect()
    } else {
        vec![]
    };
    let mut outputs = Vec::with_capacity(b * h);
    for batch in 0..b {
        let select = |t: &Tensor, i: usize| t.select(0, batch as isize)?.select(0, i as isize);
        for head in 0..h {
            let kv = head / (h / hk);
            let (q, k, v) = (select(query, head)?, select(key, kv)?, select(value, kv)?);
            let mut out = Vec::with_capacity(m.div_ceil(rows));
            for start in (0..m).step_by(rows) {
                let tile = mask.map(|a| a.tile(batch, head, start));
                let cols = tile.map_or(all.as_slice(), |t| t.columns.as_slice());
                let x = q.narrow(0, start, rows.min(m - start))?;
                let gather = |t: &Tensor| {
                    if cols.len() == n {
                        Ok(t.clone())
                    } else {
                        t.index_select(0, cols)
                    }
                };
                let mut scores = attention_scores_with_options(&x, &gather(&k)?, None, options)?;
                if let Some(modify) = score_mod {
                    let modified = modify(
                        &scores,
                        ScoreTile {
                            batch,
                            head,
                            query_start: start,
                            key_indices: cols,
                        },
                    )?;
                    if modified.shape() != scores.shape() || modified.dtype() != scores.dtype() {
                        return Err(Error::InvalidArgument(
                            "score modifier changed shape or dtype".into(),
                        ));
                    }
                    scores = modified;
                }
                if let Some(blocked) = tile.and_then(|t| t.blocked.as_ref()) {
                    scores = scores.masked_fill(blocked, f64::NEG_INFINITY)?;
                }
                out.push(safe_attention_softmax(&scores)?.matmul(&gather(&v)?)?);
            }
            outputs.push(Tensor::concat(&out, 0)?);
        }
    }
    Tensor::stack(&outputs, 0)?.reshape(&[b, h, m, dv])
}
