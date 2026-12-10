use xiyiml::{Result, Tensor, nn::*, random::Rng};

fn config() -> TransformerConfig {
    let mut config = TransformerConfig::new(4, 2);
    config.feedforward_dim = 6;
    config.dropout = 0.35;
    config
}

#[test]
fn encoder_restores_independent_attention_layer_and_parent_modes() -> Result<()> {
    let mut encoder = TransformerEncoder::new(config(), 2, true, &mut Rng::new(5))?;
    encoder.layers[0].self_attn.eval();
    encoder.layers[1].eval();
    assert!(encoder.is_training());
    assert!(encoder.layers[0].is_training());
    assert!(!encoder.layers[0].self_attn.is_training());
    let states = encoder.named_mode_states();
    assert!(states.contains(&(String::new(), true)));
    assert!(states.contains(&("layers.0.self_attn".into(), false)));
    assert!(states.contains(&("layers.0.dropout".into(), true)));
    assert!(states.contains(&("layers.1".into(), false)));
    let rng = encoder.rng_states();
    let input = Tensor::new(
        (0..24).map(|i| i as f64 * 0.07 - 0.4).collect(),
        vec![2, 3, 4],
    )?;
    let expected = encoder.forward(&input)?.data();
    encoder.eval();
    assert_ne!(encoder.named_mode_states(), states);
    let mut reordered = states.clone();
    reordered.reverse();
    encoder.load_mode_states(&reordered)?;
    assert_eq!(encoder.named_mode_states(), states);
    encoder.load_rng_states(&rng)?;
    assert_eq!(encoder.forward(&input)?.data(), expected);
    Ok(())
}

#[test]
fn decoder_restores_public_children_and_private_dropout_modes() -> Result<()> {
    let mut decoder = TransformerDecoder::new(config(), 2, true, &mut Rng::new(7))?;
    decoder.layers[0].cross_attn.eval();
    decoder.layers[1].self_attn.eval();
    let mut states = decoder.named_mode_states();
    for (name, training) in &mut states {
        if name == "layers.0.residual1" || name == "layers.1.self_attn.dropout" {
            *training = false;
        }
    }
    decoder.load_mode_states(&states)?;
    assert_eq!(decoder.named_mode_states(), states);
    let rng = decoder.rng_states();
    let input = Tensor::ones(&[2, 2, 4])?;
    let memory = Tensor::new((0..24).map(|i| i as f64 * 0.1).collect(), vec![2, 3, 4])?;
    let expected = decoder.forward_with_memory(&input, &memory, true)?.data();
    decoder.eval();
    decoder.load_mode_states(&states)?;
    assert!(decoder.is_training());
    assert!(decoder.layers[0].is_training());
    assert!(!decoder.layers[0].cross_attn.is_training());
    assert_eq!(decoder.named_mode_states(), states);
    decoder.load_rng_states(&rng)?;
    assert_eq!(
        decoder.forward_with_memory(&input, &memory, true)?.data(),
        expected
    );
    Ok(())
}

#[test]
fn nested_containers_and_residual_restore_each_registered_mode() -> Result<()> {
    let residual = Residual {
        branch: TransformerEncoderLayer::new(config(), &mut Rng::new(2))?,
    };
    let sequential = Sequential::new().add(Dropout::new(0.2, 3)?).add(residual);
    let mut list = ModuleList::new();
    list.push(sequential).push(BatchNorm1d::new(4, 1e-5, 0.1)?);
    let mut dict = ModuleDict::new();
    dict.insert("blocks", list)?;
    dict.insert("tail", Dropout::new(0.4, 9)?)?;
    let mut states = dict.named_mode_states();
    for (i, (name, training)) in states.iter_mut().enumerate() {
        if i % 2 == 1 && !name.is_empty() {
            *training = false;
        }
    }
    dict.load_mode_states(&states)?;
    assert_eq!(dict.named_mode_states(), states);
    assert!(
        states
            .iter()
            .any(|(name, _)| name == "blocks.0.1.self_attn.dropout")
    );
    dict.eval();
    dict.load_mode_states(&states)?;
    assert_eq!(dict.named_mode_states(), states);
    dict.train();
    dict.load_mode_states(&states)?;
    assert_eq!(dict.named_mode_states(), states);
    Ok(())
}

#[test]
fn invalid_mode_schema_is_rejected_before_any_mode_changes() -> Result<()> {
    let mut encoder = TransformerEncoder::new(config(), 2, true, &mut Rng::new(5))?;
    encoder.layers[0].self_attn.eval();
    let original = encoder.named_mode_states();
    let mut missing = original.clone();
    missing[0].1 = false;
    missing.pop();
    let mut duplicate = original.clone();
    duplicate[0].1 = false;
    duplicate[1].0 = duplicate[2].0.clone();
    let mut extra = original.clone();
    extra[0].1 = false;
    extra.push(("unknown".into(), true));
    for invalid in [&missing, &duplicate, &extra] {
        assert!(encoder.validate_mode_states(invalid).is_err());
        assert!(encoder.load_mode_states(invalid).is_err());
        assert_eq!(encoder.named_mode_states(), original);
    }
    let mut dropout = Dropout::new(0.2, 5)?;
    assert!(
        dropout
            .load_mode_states(&[("other".into(), false)])
            .is_err()
    );
    assert!(dropout.is_training());
    dropout.load_mode_states(&[(String::new(), false)])?;
    assert!(!dropout.is_training());
    dropout.load_mode_states(&[(String::new(), true)])?;
    assert!(dropout.is_training());
    Ok(())
}

#[derive(Debug)]
struct ModeCounter {
    training: bool,
    transitions: usize,
}
impl Module for ModeCounter {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        Ok(input.clone())
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn train(&mut self) {
        self.training = true;
        self.transitions += 1;
    }
    fn eval(&mut self) {
        self.training = false;
        self.transitions += 1;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

#[test]
fn unchanged_default_mode_does_not_invoke_train_or_eval() -> Result<()> {
    let mut model = ModeCounter {
        training: true,
        transitions: 0,
    };
    model.load_mode_states(&model.named_mode_states())?;
    assert_eq!(model.transitions, 0);
    model.load_mode_states(&[(String::new(), false)])?;
    assert_eq!(model.transitions, 1);
    model.load_mode_states(&[(String::new(), false)])?;
    assert_eq!(model.transitions, 1);
    Ok(())
}
