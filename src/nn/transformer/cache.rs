//! Explicit, bounded inference state. This cache is independent of model
//! parameters and is never silently reused as a differentiable training graph.
use crate::{Error, Result, Tensor};

#[derive(Clone, Debug, Default)]
pub struct KvCache {
    key: Option<Tensor>,
    value: Option<Tensor>,
    max_len: Option<usize>,
}

/// A portable cache snapshot. Tensor values returned by state_dict are copies;
/// loading validates the entire pair and copies again before committing.
#[derive(Clone, Debug)]
pub struct KvCacheState {
    pub key: Option<Tensor>,
    pub value: Option<Tensor>,
    pub max_len: Option<usize>,
}
impl KvCache {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_max_len(max_len: usize) -> Result<Self> {
        if max_len == 0 {
            return Err(Error::InvalidArgument(
                "cache maximum length must be positive".into(),
            ));
        }
        Ok(Self {
            max_len: Some(max_len),
            ..Self::default()
        })
    }
    pub fn len(&self) -> usize {
        self.key.as_ref().map_or(0, |k| k.shape()[2])
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn max_len(&self) -> Option<usize> {
        self.max_len
    }
    pub fn clear(&mut self) {
        self.key = None;
        self.value = None;
    }
    pub fn state_dict(&self) -> KvCacheState {
        KvCacheState {
            key: self.key.as_ref().map(|t| t.detach().copy()),
            value: self.value.as_ref().map(|t| t.detach().copy()),
            max_len: self.max_len,
        }
    }
    pub fn load_state_dict(&mut self, state: &KvCacheState) -> Result<()> {
        if state.max_len == Some(0) {
            return Err(Error::InvalidArgument(
                "cache maximum length must be positive".into(),
            ));
        }
        match (&state.key, &state.value) {
            (None, None) => {
                self.key = None;
                self.value = None;
                self.max_len = state.max_len;
                Ok(())
            }
            (Some(k), Some(v)) => {
                validate_pair(k, v)?;
                if state.max_len.is_some_and(|m| k.shape()[2] > m) {
                    return Err(Error::InvalidShape(
                        "cache snapshot exceeds its length limit".into(),
                    ));
                }
                let key = k.detach().copy();
                let value = v.detach().copy();
                self.key = Some(key);
                self.value = Some(value);
                self.max_len = state.max_len;
                Ok(())
            }
            _ => Err(Error::InvalidArgument(
                "cache state must contain both K and V or neither".into(),
            )),
        }
    }
    pub(super) fn prepare_append(&self, key: &Tensor, value: &Tensor) -> Result<(Tensor, Tensor)> {
        validate_pair(key, value)?;
        let len = self
            .len()
            .checked_add(key.shape()[2])
            .ok_or_else(|| Error::InvalidShape("cache length overflow".into()))?;
        if self.max_len.is_some_and(|m| len > m) {
            return Err(Error::InvalidArgument("cache length limit exceeded".into()));
        }
        match (&self.key, &self.value) {
            (None, None) => Ok((key.detach().copy(), value.detach().copy())),
            (Some(old_k), Some(old_v)) => {
                let old = old_k.shape();
                let new = key.shape();
                let ov = old_v.shape();
                let nv = value.shape();
                if old[0] != new[0]
                    || old[1] != new[1]
                    || old[3] != new[3]
                    || ov[3] != nv[3]
                    || old_k.dtype() != key.dtype()
                {
                    return Err(Error::InvalidShape(
                        "cache append batch, heads, features or dtype changed".into(),
                    ));
                }
                Ok((
                    Tensor::concat(&[old_k.clone(), key.clone()], 2)?.detach(),
                    Tensor::concat(&[old_v.clone(), value.clone()], 2)?.detach(),
                ))
            }
            _ => Err(Error::InvalidArgument("incomplete cache state".into())),
        }
    }
    pub(super) fn commit(&mut self, key: Tensor, value: Tensor) {
        self.key = Some(key);
        self.value = Some(value);
    }
}
fn validate_pair(key: &Tensor, value: &Tensor) -> Result<()> {
    let k = key.shape();
    let v = value.shape();
    if k.len() != 4
        || v.len() != 4
        || k[..3] != v[..3]
        || k[1] == 0
        || k[2] == 0
        || k[3] == 0
        || v[3] == 0
        || !key.dtype().is_floating()
        || key.dtype() != value.dtype()
    {
        return Err(Error::InvalidShape("cache needs equal floating [batch,heads,time,feature] K/V with nonempty heads/time/features".into()));
    }
    let finite = |tensor: &Tensor| tensor.with_f64_data(|data| data.iter().all(|x| x.is_finite()));
    if !finite(key) || !finite(value) {
        return Err(Error::InvalidArgument(
            "cache K/V values must be finite".into(),
        ));
    }
    Ok(())
}

/// One projected K/V cache per Transformer layer. A clone is a cheap, immutable
/// staging snapshot, allowing a complete multi-layer call to commit atomically.
#[derive(Clone, Debug, Default)]
pub struct TransformerCache {
    pub layers: Vec<KvCache>,
}
impl TransformerCache {
    pub fn new(layers: usize) -> Self {
        Self {
            layers: (0..layers).map(|_| KvCache::new()).collect(),
        }
    }
    pub fn with_max_len(layers: usize, max_len: usize) -> Result<Self> {
        if max_len == 0 {
            return Err(Error::InvalidArgument(
                "cache maximum length must be positive".into(),
            ));
        }
        Ok(Self {
            layers: (0..layers)
                .map(|_| KvCache::with_max_len(max_len))
                .collect::<Result<Vec<_>>>()?,
        })
    }
    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
        }
    }
    pub fn len(&self) -> usize {
        self.layers.first().map_or(0, KvCache::len)
    }
    pub fn is_empty(&self) -> bool {
        self.layers.iter().all(KvCache::is_empty)
    }
    pub(super) fn validate(&self, layers: usize) -> Result<()> {
        if self.layers.len() != layers || self.layers.iter().any(|c| c.len() != self.len()) {
            return Err(Error::InvalidShape(
                "Transformer cache layers or cached lengths disagree".into(),
            ));
        }
        Ok(())
    }
}
