use crate::{Result, Tensor};
use std::cell::Cell;
mod varlen;
pub use varlen::*;

/// CPU implementation policy for scaled dot-product attention.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SdpaBackend {
    /// Select a streaming or fused kernel for supported shapes.
    #[default]
    Auto,
    /// Compose the score, softmax and value operations using the tensor graph.
    Math,
}

thread_local! {
    static BACKEND: Cell<SdpaBackend> = const { Cell::new(SdpaBackend::Auto) };
}

pub fn sdpa_backend() -> SdpaBackend {
    BACKEND.get()
}

/// Select an SDPA backend for forwards in the current thread. Nested scopes
/// and unwinding restore the previous selection. Existing graphs keep their VJP.
pub fn with_sdpa_backend<T>(backend: SdpaBackend, f: impl FnOnce() -> T) -> T {
    struct Restore(SdpaBackend);
    impl Drop for Restore {
        fn drop(&mut self) {
            BACKEND.set(self.0);
        }
    }
    let _restore = Restore(BACKEND.replace(backend));
    f()
}

/// Scaled attention settings. `causal_offset=0` gives the upper-left causal
/// convention; offset `keys-queries` gives a lower-right mask for decoding.
#[derive(Clone, Copy, Debug, Default)]
pub struct AttentionOptions {
    pub causal: bool,
    pub causal_offset: isize,
    pub scale: Option<f64>,
    pub enable_gqa: bool,
}

impl AttentionOptions {
    /// Align the causal diagonal with the upper-left corner of the score matrix.
    pub fn causal_upper_left() -> Self {
        Self {
            causal: true,
            ..Self::default()
        }
    }

    /// Align the diagonal with the lower-right corner. The last query can
    /// attend to the last key, including during rectangular chunked decoding.
    pub fn causal_lower_right(query_len: usize, key_len: usize) -> Result<Self> {
        let offset = isize::try_from(key_len as i128 - query_len as i128)
            .map_err(|_| crate::Error::InvalidShape("causal diagonal offset overflows".into()))?;
        Ok(Self {
            causal: true,
            causal_offset: offset,
            ..Self::default()
        })
    }

    /// Materialize the current positional constraint as an SDPA boolean
    /// keep-mask of shape `[query_len, key_len]`. Without causality every key is allowed.
    /// The regular SDPA options path can apply the constraint without this allocation.
    pub fn causal_keep_mask(self, query_len: usize, key_len: usize) -> Result<Tensor> {
        if !self.causal && self.causal_offset != 0 {
            return Err(crate::Error::InvalidArgument(
                "a causal offset requires causality".into(),
            ));
        }
        let count = super::checked_elements(&[query_len, key_len])?;
        let mut keep = vec![true; count];
        if self.causal && key_len > 0 {
            for (j, row) in keep.chunks_exact_mut(key_len).enumerate() {
                let allowed =
                    (j as i128 + self.causal_offset as i128 + 1).clamp(0, key_len as i128) as usize;
                row[allowed..].fill(false);
            }
        }
        Tensor::from_bool(keep, [query_len, key_len])
    }
}

/// Grouped-query attention uses contiguous groups of Q heads per K/V head.
/// Boolean masks use true=allowed, matching PyTorch SDPA rather than MHA masks.
pub fn scaled_dot_product_attention_with_options(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    mask: Option<&Tensor>,
    options: AttentionOptions,
    dropout: Option<&super::Dropout>,
) -> Result<Tensor> {
    super::transformer::attention_with_options(query, key, value, mask, options, dropout)
}

/// Scaled dot-product attention with optional upper-left causal masking.
/// Leading batch/head dimensions broadcast; rectangular Q/K lengths are valid.
pub fn scaled_dot_product_attention(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    causal: bool,
) -> Result<Tensor> {
    super::scaled_dot_product_attention_with_mask(query, key, value, None, causal, None)
}
