use super::*;
use crate::random::{Rng, RngState};

/// Software FP8 Q/K/V with F32 scores, softmax and accumulation. Inputs are
/// [batch, heads, tokens, width]. Boolean masks use true for allowed entries.
pub fn scaled_dot_product_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    options: nn::AttentionOptions,
    dropout: Option<&nn::Dropout>,
    recipe: Recipe,
) -> Result<Tensor> {
    let [batch, heads, _, width] = q.shape()[..] else {
        return Err(invalid());
    };
    let [kb, kh, len, kw] = k.shape()[..] else {
        return Err(invalid());
    };
    if batch != kb
        || kw != width
        || v.shape() != [batch, kh, len, width]
        || kh == 0
        || heads == 0
        || (if options.enable_gqa {
            !heads.is_multiple_of(kh)
        } else {
            heads != kh
        })
        || options.scale.is_some_and(|scale| !scale.is_finite())
    {
        return Err(invalid());
    }
    PrecisionPolicy::Fp32.run(|| {
        let encode = |t| fake_quantize(t, recipe.format, recipe.activation);
        let query = encode(q)?;
        let key = if q.id() == k.id() {
            query.clone()
        } else {
            encode(k)?
        };
        let value = if q.id() == v.id() {
            query.clone()
        } else if k.id() == v.id() {
            key.clone()
        } else {
            encode(v)?
        };
        nn::scaled_dot_product_attention_with_options(&query, &key, &value, mask, options, dropout)
    })
}

/// Head-split CPU attention. Cross-attention permits unequal query and key lengths.
#[derive(Debug)]
pub struct Float8Attention {
    heads: usize,
    head_dim: usize,
    dropout: nn::Dropout,
    probability: f64,
    recipe: Recipe,
}

impl Float8Attention {
    pub fn new(
        heads: usize,
        head_dim: usize,
        dropout: f64,
        seed: u64,
        recipe: Recipe,
    ) -> Result<Self> {
        if heads == 0 || head_dim == 0 || heads.checked_mul(head_dim).is_none() {
            return Err(invalid());
        }
        match recipe.activation {
            Scaling::BlockWise1x32 if !head_dim.is_multiple_of(32) => return Err(invalid()),
            Scaling::Fixed(s) if s <= 0. || !(s * recipe.format.max_value()).is_finite() => {
                return Err(invalid());
            }
            _ => {}
        }
        Ok(Self {
            heads,
            head_dim,
            dropout: nn::Dropout::new(dropout, seed)?,
            probability: dropout,
            recipe,
        })
    }
    pub fn forward_qkv(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        options: nn::AttentionOptions,
    ) -> Result<Tensor> {
        self.apply([q, k, v], mask, options, None)
    }
    fn apply(
        &self,
        [q, k, v]: [&Tensor; 3],
        mask: Option<&Tensor>,
        options: nn::AttentionOptions,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<Tensor> {
        if !matches!(q.shape()[..],[_,heads,_,width] if heads==self.heads&&width==self.head_dim) {
            return Err(invalid());
        }
        let run = |d: &nn::Dropout| {
            scaled_dot_product_attention(q, k, v, mask, options, Some(d), self.recipe)
        };
        if let Some(state) = state
            && self.is_training()
            && self.probability > 0.
            && self.probability < 1.
        {
            return state.with_rng("rng", |rng| {
                let layer = nn::Dropout::new(self.probability, 0)?;
                layer.load_rng_states(&[("rng".into(), rng.state_dict())])?;
                let result = run(&layer)?;
                rng.load_state_dict(&layer.rng_states()[0].1)?;
                Ok(result)
            });
        }
        run(&self.dropout)
    }
}

impl Module for Float8Attention {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_qkv(x, x, x, None, Default::default())
    }
    fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        self.apply([x, x, x], None, Default::default(), Some(s))
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.dropout.rng_states()
    }
    fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        self.dropout.load_rng_states(s)
    }
    fn train(&mut self) {
        self.dropout.train();
    }
    fn eval(&mut self) {
        self.dropout.eval();
    }
    fn is_training(&self) -> bool {
        self.dropout.is_training()
    }
}

/// Trainable batch-first attention with shared F32 master projections and
/// quantized Q/K/V. The mask follows SDPA conventions (boolean true = keep).
#[derive(Debug)]
pub struct Float8MultiheadAttention {
    pub q_proj: Float8Layer,
    pub k_proj: Float8Layer,
    pub v_proj: Float8Layer,
    pub out_proj: Float8Layer,
    core: Float8Attention,
    kv_heads: usize,
}

impl Float8MultiheadAttention {
    pub fn new(
        config: nn::MultiheadAttentionConfig,
        recipe: Recipe,
        rng: &mut Rng,
    ) -> Result<Self> {
        let (heads, p) = (config.heads, config.dropout);
        let mha = nn::MultiheadAttention::with_config(config, rng)?;
        mha.to_dtype(DType::F32)?;
        Self::from_mha(&mha, heads, p, recipe)
    }

    /// Wrap an existing projection set without replacing optimizer parameters.
    /// Supply the source head count and dropout probability.
    pub fn from_mha(
        m: &nn::MultiheadAttention,
        heads: usize,
        dropout: f64,
        recipe: Recipe,
    ) -> Result<Self> {
        if m.has_extra_tokens() {
            return Err(crate::Error::InvalidArgument(
                "float8 attention cannot wrap add_bias_kv or add_zero_attn".into(),
            ));
        }
        let embed = m.q_proj.out_features();
        if heads == 0 || embed == 0 || !embed.is_multiple_of(heads) {
            return Err(invalid());
        }
        let width = embed / heads;
        let kv = m.k_proj.out_features();
        if kv == 0
            || kv != m.v_proj.out_features()
            || !kv.is_multiple_of(width)
            || !heads.is_multiple_of(kv / width)
            || m.out_proj.in_features() != embed
            || m.out_proj.out_features() != embed
            || m.q_proj.in_features() != embed
        {
            return Err(invalid());
        }
        let mut result = Self {
            q_proj: Float8Layer::linear(&m.q_proj, recipe)?,
            k_proj: Float8Layer::linear(&m.k_proj, recipe)?,
            v_proj: Float8Layer::linear(&m.v_proj, recipe)?,
            out_proj: Float8Layer::linear(&m.out_proj, recipe)?,
            core: Float8Attention::new(heads, width, dropout, 0, recipe)?,
            kv_heads: kv / width,
        };
        result.load_rng_states(&m.rng_states())?;
        if !m.is_training() {
            result.eval();
        }
        Ok(result)
    }

    pub fn forward_qkv(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        options: nn::AttentionOptions,
    ) -> Result<Tensor> {
        self.apply([q, k, v], mask, options, None)
    }

    fn apply(
        &self,
        [q, k, v]: [&Tensor; 3],
        mask: Option<&Tensor>,
        mut options: nn::AttentionOptions,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<Tensor> {
        let [batch, time, embed] = q.shape()[..] else {
            return Err(invalid());
        };
        if k.ndim() != 3
            || v.ndim() != 3
            || k.shape()[0] != batch
            || k.shape()[..2] != v.shape()[..2]
        {
            return Err(invalid());
        }
        let project = |name: &str, layer: &Float8Layer, x: &Tensor| match state {
            Some(s) => layer.forward_with_state(x, &s.child(name)),
            None => layer.forward(x),
        };
        let split = |x: &Tensor, heads: usize| {
            x.reshape(&[batch, x.shape()[1], heads, self.core.head_dim])?
                .transpose(1, 2)
        };
        let q = split(&project("q_proj", &self.q_proj, q)?, self.core.heads)?;
        let k = split(&project("k_proj", &self.k_proj, k)?, self.kv_heads)?;
        let v = split(&project("v_proj", &self.v_proj, v)?, self.kv_heads)?;
        options.enable_gqa = self.core.heads != self.kv_heads;
        let drops = state.map(|s| s.child("dropout"));
        let y = self
            .core
            .apply([&q, &k, &v], mask, options, drops.as_ref())?;
        project(
            "out_proj",
            &self.out_proj,
            &y.transpose(1, 2)?.reshape(&[batch, time, embed])?,
        )
    }
}
impl Module for Float8MultiheadAttention {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_qkv(x, x, x, None, Default::default())
    }
    fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        self.apply([x, x, x], None, Default::default(), Some(s))
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters().into_iter().map(|v| v.1).collect()
    }
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            ("q_proj".into(), &self.q_proj),
            ("k_proj".into(), &self.k_proj),
            ("v_proj".into(), &self.v_proj),
            ("out_proj".into(), &self.out_proj),
            ("dropout".into(), &self.core),
        ]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.named_children()
            .into_iter()
            .flat_map(|(name, m)| {
                m.named_parameters()
                    .into_iter()
                    .map(move |(key, t)| (format!("{name}.{key}"), t))
            })
            .collect()
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.core
            .rng_states()
            .into_iter()
            .map(|(k, v)| (format!("dropout.{k}"), v))
            .collect()
    }
    fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        self.validate_rng_states(s)?;
        self.core.load_rng_states(&[("rng".into(), s[0].1.clone())])
    }
    fn train(&mut self) {
        self.core.train();
    }
    fn eval(&mut self) {
        self.core.eval();
    }
    fn is_training(&self) -> bool {
        self.core.is_training()
    }
}
