use super::{CpuProcessGroup, LanguageMetrics, agree, invalid, metrics::token_loss, synchronized};
use crate::{
    DType, Result, Tensor,
    nn::{DistributedDataParallel, Embedding, Linear, Module, Sequential},
    optim::{Adam, Optimizer},
    random::Rng,
    snn::{
        Neuron, SpikingLayer,
        functional::reset_net,
        rnn::{RnnConfig, RnnKind, SpikingRnn},
    },
};
use std::{collections::HashSet, path::Path};
use xiyiml_cpu_ann::checkpoint::{self, TrainingMetadata};

mod parallel;
pub use parallel::{LanguageDecoder, LanguageRequest, ParallelLanguage, ParallelLanguageUpdate};

fn plif_model(vocabulary: usize, hidden: usize, bias: bool, rng: &mut Rng) -> Result<Sequential> {
    let net = Sequential::new()
        .add_named("embedding", Embedding::new(vocabulary, hidden, rng)?)?
        .add_named(
            "plif",
            SpikingLayer::sequence(Neuron::parametric_lif(
                2.,
                false,
                Default::default(),
                DType::F32,
            )?),
        )?
        .add_named("head", Linear::new(hidden, vocabulary, bias, rng)?)?;
    net.to_dtype(DType::F32)?;
    Ok(net)
}

/// Causal embedding, spiking recurrence and vocabulary projection.
/// Token IDs use I64 [batch, time], logits are [batch, time, vocabulary].
#[derive(Clone, Copy, Debug)]
pub struct LanguageModelConfig {
    pub vocabulary: usize,
    pub embedding: usize,
    pub hidden: usize,
    pub layers: usize,
    pub kind: RnnKind,
}

/// Right-padded token inputs with shifted next-token targets.
#[derive(Debug)]
pub struct LanguageBatch {
    inputs: Tensor,
    labels: Vec<usize>,
    valid: Vec<bool>,
    count: usize,
}
impl LanguageBatch {
    pub fn inputs(&self) -> &Tensor {
        &self.inputs
    }
    pub fn valid_tokens(&self) -> usize {
        self.count
    }
    /// Flattened class targets, in batch then time order.
    pub fn targets(&self, ignore: i64) -> Vec<i64> {
        self.labels
            .iter()
            .zip(&self.valid)
            .map(|(&label, &ok)| if ok { label as i64 } else { ignore })
            .collect()
    }
}

impl LanguageModelConfig {
    pub fn new(vocabulary: usize, hidden: usize) -> Self {
        Self {
            vocabulary,
            embedding: hidden,
            hidden,
            layers: 1,
            kind: RnnKind::Gru,
        }
    }

    /// Build a replicated language model and Adam optimizer. Only rank zero
    /// reads the optional checkpoint. A missing file starts a new run.
    pub fn distributed_adam(
        self,
        group: CpuProcessGroup,
        vocabulary: &[impl AsRef<str>],
        seed: u64,
        learning_rate: f64,
        checkpoint_path: Option<&Path>,
    ) -> Result<DistributedLanguage> {
        self.session(
            group,
            vocabulary,
            seed,
            learning_rate,
            checkpoint_path,
            false,
        )
    }

    fn session(
        self,
        group: CpuProcessGroup,
        vocabulary: &[impl AsRef<str>],
        seed: u64,
        learning_rate: f64,
        checkpoint_path: Option<&Path>,
        plif: bool,
    ) -> Result<DistributedLanguage> {
        group.barrier(&format!(
            "language/config/{self:?}/{plif}/{}",
            learning_rate.to_bits()
        ))?;
        let bytes = self.vocabulary_bytes(&group, vocabulary)?;
        let read = || -> Result<Vec<u8>> {
            if group.rank() == 0
                && let Some(path) = checkpoint_path
                && path.try_exists()?
            {
                // The named-tensor reader enforces the configured file limits
                // before the rank allocates or transmits checkpoint contents.
                return checkpoint::encode_named_tensors(&checkpoint::load_named_tensors(path)?);
            }
            Ok(Vec::new())
        };
        let encoded = group.broadcast_bytes(
            "language/checkpoint",
            agree(&group, "language/read", read())?,
        )?;
        let prepare = || -> Result<_> {
            let mut rng = Rng::new(seed);
            let net = if plif {
                plif_model(self.vocabulary, self.hidden, true, &mut rng)?
            } else {
                self.build(&mut rng)?
            };
            let mut adam = Adam::new(net.parameters(), learning_rate)?;
            let mut metadata = if encoded.is_empty() {
                TrainingMetadata::default()
            } else {
                let tensors = checkpoint::decode_named_tensors(&encoded)?;
                let state =
                    checkpoint::restore_training_tensors_checked(tensors, &net, &mut adam, |_| {
                        Ok(())
                    })?;
                if state.extra.get("vocabulary") != Some(&bytes)
                    || state.training.global_step != adam.steps()
                {
                    return Err(invalid(
                        "checkpoint vocabulary or optimizer step differs from training metadata",
                    ));
                }
                state
            };
            metadata.extra.insert("vocabulary".into(), bytes);
            Ok((net, adam, metadata))
        };
        let (net, adam, metadata) = agree(&group, "language/prepare", prepare())?;
        let model = DistributedDataParallel::new(net, group)?;
        Ok(DistributedLanguage {
            model,
            adam,
            metadata,
            config: self,
            plif,
        })
    }

    fn vocabulary_bytes(
        &self,
        group: &CpuProcessGroup,
        vocabulary: &[impl AsRef<str>],
    ) -> Result<Vec<u8>> {
        let words = vocabulary.iter().map(AsRef::as_ref).collect::<Vec<_>>();
        let valid = words.len() == self.vocabulary
            && self.vocabulary >= 2
            && self.hidden > 0
            && words.iter().all(|w| !w.is_empty() && !w.contains('\n'))
            && words.iter().copied().collect::<HashSet<_>>().len() == words.len();
        agree(
            group,
            "language/vocabulary",
            if valid {
                Ok(())
            } else {
                Err(invalid("invalid language vocabulary"))
            },
        )?;
        let bytes = words.join("\n").into_bytes();
        let primary = group.broadcast_bytes(
            "language/vocabulary",
            if group.rank() == 0 {
                bytes.clone()
            } else {
                Vec::new()
            },
        )?;
        agree(
            group,
            "language/verify-vocabulary",
            if bytes == primary {
                Ok(())
            } else {
                Err(invalid("rank vocabularies differ"))
            },
        )?;

        Ok(bytes)
    }

    fn assemble(&self, rng: &mut Rng, streaming: bool) -> Result<Sequential> {
        if self.vocabulary < 2 || [self.embedding, self.hidden, self.layers].contains(&0) {
            return Err(invalid(
                "expected at least two tokens and nonzero language model dimensions",
            ));
        }
        let mut net = Sequential::new().add_named(
            "embedding",
            Embedding::new(self.vocabulary, self.embedding, rng)?,
        )?;
        let layer = SpikingLayer::sequence(SpikingRnn::new(
            self.kind,
            self.embedding,
            self.hidden,
            RnnConfig {
                layers: self.layers,
                ..Default::default()
            },
            rng,
        )?);
        if streaming {
            net.push_named("recurrent", layer.streaming()?)?;
        } else {
            net.push_named("recurrent", layer)?;
        }
        net.add_named(
            "head",
            Linear::new(self.hidden, self.vocabulary, true, rng)?,
        )
    }

    /// Each window starts from a fresh state.
    pub fn build(&self, rng: &mut Rng) -> Result<Sequential> {
        self.assemble(rng, false)
    }

    /// Same parameter names as `build`, but retain hidden state between token calls.
    /// Reset with `snn::functional::reset_net` when starting another prompt.
    pub fn build_streaming(&self, rng: &mut Rng) -> Result<Sequential> {
        self.assemble(rng, true)
    }

    pub fn batch(&self, rows: &[impl AsRef<[usize]>]) -> Result<LanguageBatch> {
        let mut steps = 0;
        for row in rows {
            let ids = row.as_ref();
            if ids.len() < 2
                || ids
                    .iter()
                    .any(|&id| id >= self.vocabulary || i64::try_from(id).is_err())
            {
                return Err(invalid(
                    "each row needs at least two in-vocabulary token IDs",
                ));
            }
            steps = steps.max(ids.len() - 1);
        }
        let n = steps
            .checked_mul(rows.len())
            .filter(|&n| n > 0 && n <= isize::MAX as usize / 8)
            .ok_or_else(|| invalid("empty or oversized language batch"))?;
        let mut input = vec![0; n];
        let mut labels = vec![0; n];
        let mut valid = vec![false; n];
        let mut count = 0;
        for (b, row) in rows.iter().enumerate() {
            for (t, pair) in row.as_ref().windows(2).enumerate() {
                let i = b * steps + t;
                input[i] = pair[0] as i64;
                labels[i] = pair[1];
                valid[i] = true;
                count += 1;
            }
        }
        Ok(LanguageBatch {
            inputs: Tensor::from_i64(input, [rows.len(), steps])?,
            labels,
            valid,
            count,
        })
    }

    /// One next-token update from independent, variable-length sequences.
    /// Every DDP rank supplies at least one local sequence. Right padding is
    /// ignored and gradients are weighted by global valid token count.
    pub fn train_step(
        &self,
        model: &mut dyn Module,
        optimizer: &mut dyn Optimizer,
        rows: &[impl AsRef<[usize]>],
    ) -> Result<LanguageMetrics> {
        let batch = synchronized(
            model.training_process_group(),
            "language/batch",
            self.batch(rows),
        )?;
        model.train();
        optimizer.zero_grad();
        reset_net(model);
        let group = model.training_process_group();
        let result = model.forward(&batch.inputs);
        reset_net(model);
        let logits = synchronized(
            group,
            "language/forward",
            result.and_then(|y| {
                let shape = batch.inputs.shape();
                if y.shape() != [shape[0], shape[1], self.vocabulary] {
                    return Err(invalid(
                        "expected logits with shape [batch, time, vocabulary]",
                    ));
                }
                Ok(y)
            }),
        )?;
        let (loss, metrics) = token_loss(&logits, &batch.labels, &batch.valid, group)?;
        let scale = group.map_or(1., |g| {
            g.world_size() as f64 * batch.count as f64 / metrics.valid_tokens as f64
        });
        let backward = loss
            .ok_or_else(|| invalid("language batch has no valid tokens"))
            .and_then(|l| l.scale(scale)?.backward());
        synchronized(group, "language/backward", backward)?;
        model.synchronize_training_gradients()?;
        synchronized(group, "language/update", optimizer.step())?;
        Ok(metrics)
    }
}

/// Rank-local training session with synchronized updates. All ranks call
/// train_step and save in the same order. Storage is local to rank zero.
#[derive(Debug)]
pub struct DistributedLanguage {
    model: DistributedDataParallel<Sequential>,
    adam: Adam,
    metadata: TrainingMetadata,
    config: LanguageModelConfig,
    plif: bool,
}
impl DistributedLanguage {
    /// A small F32 embedding → PLIF → linear language model suitable for
    /// CPU or GPU training. Each training window starts with zero voltage.
    /// All ranks share rank zero's initial weights and optional Adam state.
    pub fn plif_adam(
        group: CpuProcessGroup,
        vocabulary: &[impl AsRef<str>],
        hidden: usize,
        seed: u64,
        learning_rate: f64,
        checkpoint_path: Option<&Path>,
    ) -> Result<Self> {
        LanguageModelConfig::new(vocabulary.len(), hidden).session(
            group,
            vocabulary,
            seed,
            learning_rate,
            checkpoint_path,
            true,
        )
    }

    /// Borrow the source model and its update handle separately. This lets
    /// an accelerator retain model bindings across many optimizer steps.
    pub fn split_for_backend(&mut self) -> (&Sequential, LanguageUpdate<'_>) {
        (
            &self.model.module,
            LanguageUpdate {
                model: &self.model,
                adam: &mut self.adam,
                metadata: &mut self.metadata,
                config: self.config,
            },
        )
    }

    pub fn model(&self) -> &Sequential {
        &self.model.module
    }
    pub fn steps(&self) -> u64 {
        self.metadata.training.global_step
    }
    pub fn train_step(&mut self, local_rows: &[impl AsRef<[usize]>]) -> Result<LanguageMetrics> {
        let next = self
            .steps()
            .checked_add(1)
            .ok_or_else(|| invalid("language step overflow"))?;
        let metrics = self
            .config
            .train_step(&mut self.model, &mut self.adam, local_rows)?;
        self.metadata.training.global_step = next;
        Ok(metrics)
    }
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let group = self.model.process_group();
        let result = if group.rank() == 0 {
            checkpoint::save_training_checkpoint_with_metadata(
                path,
                self.model(),
                &self.adam,
                &self.metadata,
            )
        } else {
            Ok(())
        };
        agree(group, &format!("language/save/{}", self.steps()), result)
    }
}

/// A borrowed distributed Adam update for a backend computing local gradients.
#[derive(Debug)]
pub struct LanguageUpdate<'a> {
    model: &'a DistributedDataParallel<Sequential>,
    adam: &'a mut Adam,
    metadata: &'a mut TrainingMetadata,
    config: LanguageModelConfig,
}

impl LanguageUpdate<'_> {
    /// Return the local valid-token count, mean cross entropy and gradients
    /// of that mean, in the supplied parameter order. All ranks vote on errors
    /// before entering gradient synchronization or updating the optimizer.
    pub fn step_with(
        &mut self,
        compute: impl FnOnce(LanguageModelConfig, &[Tensor]) -> Result<(usize, f64, Vec<Tensor>)>,
    ) -> Result<LanguageMetrics> {
        let group = self.model.process_group();
        let next = self
            .metadata
            .training
            .global_step
            .checked_add(1)
            .ok_or_else(|| invalid("language step overflow"))?;
        let params = self.adam.parameters();
        let local = compute(self.config, params).and_then(|(count, loss, gradients)| {
            if count == 0
                || count as u64 > (1 << 53)
                || !loss.is_finite()
                || gradients.len() != params.len()
                || params
                    .iter()
                    .zip(&gradients)
                    .any(|(p, g)| p.shape() != g.shape() || p.dtype() != g.dtype())
            {
                return Err(invalid("invalid language backend loss, count or gradient"));
            }
            Ok((count as f64, loss, gradients))
        });
        let report = match &local {
            Ok((n, loss, _)) => [0., *n, n * loss],
            Err(_) => [1., 0., 0.],
        };
        let sums = group.all_reduce_sum_tagged(&format!("language/backend/{next}"), &report)?;
        let (count, _, gradients) = local?;
        if sums[0] != 0. || sums[1] > (1u64 << 53) as f64 || !sums[2].is_finite() {
            return Err(invalid(
                "a rank rejected its language batch or totals overflowed",
            ));
        }
        let scale = group.world_size() as f64 * count / sums[1];
        let assign = params.iter().zip(gradients).try_for_each(|(param, grad)| {
            let mut values = grad.data();
            for x in &mut values {
                *x *= scale;
                if !x.is_finite() {
                    return Err(invalid("nonfinite language gradient"));
                }
            }
            param.set_grad(values)
        });
        agree(group, "language/gradients", assign)?;
        self.model.sync_gradients()?;
        agree(group, "language/update", self.adam.step())?;
        self.metadata.training.global_step = next;
        let loss = sums[2] / sums[1];
        Ok(LanguageMetrics {
            valid_tokens: sums[1] as usize,
            loss,
            perplexity: loss.exp(),
        })
    }
}
