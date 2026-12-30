use super::*;

/// Optional attention positions, in the same order as PyTorch MultiheadAttention.
/// Both are shared by the whole batch. Caller masks cover only real keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttentionExtras {
    /// Append a learned key and value, independently of projection bias.
    pub add_bias_kv: bool,
    /// Append an all-zero key and value after the learned position, if present.
    pub add_zero_attn: bool,
}

impl AttentionExtras {
    pub(super) fn init_bias(self, width: usize, rng: &mut Rng) -> Result<Option<[Tensor; 2]>> {
        if !self.add_bias_kv {
            return Ok(None);
        }
        let mut bias = || {
            let p = Tensor::parameter(vec![0.; width], vec![1, 1, width])?;
            crate::nn::init::xavier_normal(&p, 1., rng)?;
            Ok::<_, Error>(p)
        };
        Ok(Some([bias()?, bias()?]))
    }
}

impl MultiheadAttention {
    /// Learned projected key and value of shape `[1, 1, kv_heads * head_dim]`.
    pub fn bias_kv(&self) -> Option<&[Tensor; 2]> {
        self.bias_kv.as_ref()
    }

    pub fn has_extra_tokens(&self) -> bool {
        self.bias_kv.is_some() || self.add_zero_attn
    }

    /// Whether the projected K/V sequence ends with an all-zero token.
    pub fn adds_zero_attention(&self) -> bool {
        self.add_zero_attn
    }

    pub(in crate::nn) fn graph_with_tokens(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        options: AttentionOptions,
    ) -> Result<Tensor> {
        let (k, v, mask) = self.append_tokens(q, k, v, None, options)?;
        attention_with_options(
            q,
            &k,
            &v,
            mask.as_ref(),
            AttentionOptions {
                causal: false,
                causal_offset: 0,
                ..options
            },
            Some(&self.dropout),
        )
    }

    pub(super) fn append_tokens(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        options: AttentionOptions,
    ) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        let keys = k.shape_ref()[k.ndim() - 2];
        let dim = self.embed_dim / self.heads;
        let append = |t: &Tensor, index: usize| {
            // Split-head values have shape [..., heads, positions, width].
            let axis = t.ndim() - 2;
            let mut shape = t.shape();
            shape[axis] = 1;
            let mut parts = vec![t.clone()];
            if let Some(pair) = &self.bias_kv {
                parts.push(
                    pair[index]
                        .to_dtype(t.dtype())?
                        .reshape(&[self.kv_heads, 1, dim])?
                        .expand(&shape)?,
                );
            }
            if self.add_zero_attn {
                parts.push(Tensor::full(&shape, 0., t.dtype())?);
            }
            Tensor::concat(&parts, axis)
        };
        // Apply the causal triangle to the original keys only. Extra positions
        // are always visible, just as when padding an explicit attention mask.
        let mask = if options.causal {
            let causal = Tensor::full(
                &[q.shape_ref()[q.ndim() - 2], keys],
                f64::NEG_INFINITY,
                q.dtype(),
            )?
            .triu(options.causal_offset.saturating_add(1))?;
            Some(match mask {
                Some(m) => m.add(&causal)?,
                None => causal,
            })
        } else {
            mask.cloned()
        };
        let mask = mask
            .map(|m| {
                let mut shape = m.shape();
                let axis = shape.len().saturating_sub(1);
                if shape.is_empty() {
                    shape.push(keys);
                } else {
                    shape[axis] = keys;
                }
                let original = m.expand(&shape)?;
                shape[axis] = usize::from(self.bias_kv.is_some()) + usize::from(self.add_zero_attn);
                Tensor::concat(&[original, Tensor::full(&shape, 0., m.dtype())?], axis)
            })
            .transpose()?;
        Ok((append(k, 0)?, append(v, 1)?, mask))
    }
}
