use super::*;

/// Batch-first encoder-decoder Transformer over pre-embedded source and target sequences.
#[derive(Debug)]
pub struct Transformer<E = TransformerEncoder, D = TransformerDecoder> {
    pub encoder: E,
    pub decoder: D,
    training: bool,
}
impl Transformer {
    pub fn new(
        config: impl Into<TransformerOptions>,
        encoder_layers: usize,
        decoder_layers: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        if encoder_layers == 0 || decoder_layers == 0 {
            return Err(Error::InvalidArgument(
                "Transformer requires nonempty encoder and decoder stacks".into(),
            ));
        }
        let config = config.into();
        Ok(Self::from_modules(
            TransformerEncoder::new(config.clone(), encoder_layers, true, rng)?,
            TransformerDecoder::new(config, decoder_layers, true, rng)?,
        ))
    }
    pub fn forward_masked(
        &self,
        source: &Tensor,
        target: &Tensor,
        src_mask: Option<&Tensor>,
        src_padding: Option<&Tensor>,
        src_causal: bool,
        decoder_masks: DecoderMasks<'_>,
    ) -> Result<Tensor> {
        let memory = self
            .encoder
            .forward_masked(source, src_mask, src_padding, src_causal)?;
        self.decoder.forward_masked(target, &memory, decoder_masks)
    }
}
impl<E: Module, D: Module> Transformer<E, D> {
    /// Use either built-in or custom modules. The encoder consumes the source.
    /// The decoder's forward_multi accepts `[target, memory]` and returns one tensor.
    pub fn from_modules(encoder: E, decoder: D) -> Self {
        Self {
            training: encoder.is_training() || decoder.is_training(),
            encoder,
            decoder,
        }
    }
    pub fn forward_pair(&self, source: &Tensor, target: &Tensor) -> Result<Tensor> {
        let memory = self.encoder.forward(source)?;
        let mut out = self.decoder.forward_multi(&[target, &memory])?;
        if out.len() != 1 {
            return Err(Error::InvalidArgument(
                "decoder must return one tensor".into(),
            ));
        }
        Ok(out.remove(0))
    }
}
impl<E: Module, D: Module> Module for Transformer<E, D> {
    fn forward_multi(&self, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
        let [source, target] = inputs else {
            return Err(Error::InvalidArgument(
                "Transformer expects source and target".into(),
            ));
        };
        Ok(vec![self.forward_pair(source, target)?])
    }
    fn forward(&self, _: &Tensor) -> Result<Tensor> {
        Err(Error::InvalidArgument(
            "Transformer requires source and target; use forward_pair or forward_masked".into(),
        ))
    }
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            ("encoder".into(), &self.encoder),
            ("decoder".into(), &self.decoder),
        ]
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.encoder
            .parameters()
            .into_iter()
            .chain(self.decoder.parameters())
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.named_children()
            .into_iter()
            .flat_map(|(p, m)| {
                m.named_parameters()
                    .into_iter()
                    .map(move |(n, t)| (format!("{p}.{n}"), t))
            })
            .collect()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.named_children()
            .into_iter()
            .flat_map(|(path, layer)| {
                layer
                    .named_buffers()
                    .into_iter()
                    .map(move |(name, value)| (format!("{path}.{name}"), value))
            })
            .collect()
    }
    fn validate_initialized(&self) -> Result<()> {
        self.encoder.validate_initialized()?;
        self.decoder.validate_initialized()
    }
    fn apply_dtype_preference(&self, dtype: DType) -> Result<()> {
        self.encoder.apply_dtype_preference(dtype)?;
        self.decoder.apply_dtype_preference(dtype)
    }
    fn validate_state_dict(
        &self,
        state: &std::collections::BTreeMap<String, Tensor>,
    ) -> Result<()> {
        for (p, m) in self.named_children() {
            m.validate_state_dict(&state_children(state, &p))?;
        }
        Ok(())
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.named_children()
            .into_iter()
            .flat_map(|(p, m)| {
                m.rng_states()
                    .into_iter()
                    .map(move |(n, t)| (format!("{p}.{n}"), t))
            })
            .collect()
    }
    fn load_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.validate_rng_states(states)?;
        for (p, m) in self.named_children() {
            m.load_rng_states(&rng_children(states, &p))?;
        }
        Ok(())
    }
    fn named_mode_states(&self) -> Vec<(String, bool)> {
        let mut states = vec![(String::new(), self.training)];
        for (p, m) in self.named_children() {
            states.extend(prefix_mode_states(&p, m.named_mode_states()));
        }
        states
    }
    fn load_mode_states(&mut self, states: &[(String, bool)]) -> Result<()> {
        self.validate_mode_states(states)?;
        self.training = own_mode(states);
        self.encoder
            .load_mode_states(&mode_children(states, "encoder"))?;
        self.decoder
            .load_mode_states(&mode_children(states, "decoder"))
    }
    fn train(&mut self) {
        self.training = true;
        self.encoder.train();
        self.decoder.train();
    }
    fn eval(&mut self) {
        self.training = false;
        self.encoder.eval();
        self.decoder.eval();
    }
    fn is_training(&self) -> bool {
        self.training
    }
}
