//! Column-sharded PLIF language training and autoregressive inference.
use super::super::{shard_range, sum_shards};
use super::*;
use std::{fs, ops::Range, time::SystemTime};

/// Each rank owns columns of both large matrices and their Adam moments.
/// Rank zero owns the bias. The scalar PLIF decay is shared. Unlike data
/// parallel training, all ranks process the same token window.
#[derive(Debug)]
pub struct ParallelLanguage {
    group: CpuProcessGroup,
    config: LanguageModelConfig,
    range: Range<usize>,
    model: Sequential,
    adam: Adam,
    metadata: TrainingMetadata,
}

/// Borrowed optimizer and process group for a local accelerator binding.
#[derive(Debug)]
pub struct ParallelLanguageUpdate<'a> {
    group: &'a CpuProcessGroup,
    config: LanguageModelConfig,
    adam: &'a mut Adam,
    step: &'a mut u64,
}

impl DistributedLanguage {
    /// Convert a replicated PLIF session, including an already trained Adam,
    /// to a hidden-axis partition. This consumes the replicated model.
    pub fn into_tensor_parallel(self) -> Result<ParallelLanguage> {
        let group = self.model.process_group().clone();
        let convert = || -> Result<_> {
            if !self.plif {
                return Err(invalid("tensor parallel language training requires PLIF"));
            }
            let mut shard = ParallelLanguage::build(
                group.clone(),
                self.config,
                self.metadata,
                0,
                self.adam.learning_rate(),
            )?;
            let local = shard.model.parameters();
            let mut state = self.adam.state_dict();
            for (index, (dst, src)) in local.iter().zip(self.model.module.parameters()).enumerate()
            {
                if src.shape().len() == 2 {
                    let part = &shard.range;
                    dst.assign_tensor(&src.narrow(1, part.start, part.len())?)?;
                    for moments in [
                        &mut state.first_moments,
                        &mut state.second_moments,
                        &mut state.extra_moments,
                    ] {
                        if !moments[index].is_empty() {
                            if moments[index].len() != src.numel() {
                                return Err(invalid("unexpected Adam moment layout"));
                            }
                            moments[index] = moments[index]
                                .chunks_exact(self.config.hidden)
                                .flat_map(|row| row[part.clone()].iter().copied())
                                .collect();
                        }
                    }
                    state.parameter_shapes[index] = dst.shape();
                } else {
                    dst.assign_tensor(&src)?;
                }
            }
            let n = local.len();
            state.parameter_shapes.truncate(n);
            state.parameter_steps.truncate(n);
            state.first_moments.truncate(n);
            state.second_moments.truncate(n);
            state.extra_moments.truncate(n);
            for g in &mut state.param_groups {
                g.parameter_indices.retain(|&i| i < n);
            }
            shard.adam.load_state_dict(&state)?;
            Ok(shard)
        };
        agree(&group, "language/partition", convert())
    }
}

impl ParallelLanguage {
    fn build(
        group: CpuProcessGroup,
        config: LanguageModelConfig,
        metadata: TrainingMetadata,
        seed: u64,
        lr: f64,
    ) -> Result<Self> {
        if config.hidden < group.world_size() {
            return Err(invalid("need at least one hidden channel per rank"));
        }
        let range = shard_range(config.hidden, group.rank(), group.world_size())?;
        let mut rng = Rng::new(seed.wrapping_add(group.rank() as u64));
        let model = plif_model(config.vocabulary, range.len(), group.rank() == 0, &mut rng)?;
        let adam = Adam::new(model.parameters(), lr)?;
        Ok(Self {
            group,
            config,
            range,
            model,
            adam,
            metadata,
        })
    }

    /// Build shards directly without ever allocating either full matrix.
    pub fn new(
        group: CpuProcessGroup,
        words: &[impl AsRef<str>],
        hidden: usize,
        seed: u64,
        lr: f64,
    ) -> Result<Self> {
        group.barrier(&format!("language/plif/{hidden}/{seed}/{}", lr.to_bits()))?;
        let config = LanguageModelConfig::new(words.len(), hidden);
        let mut metadata = TrainingMetadata::default();
        metadata
            .extra
            .insert("vocabulary".into(), config.vocabulary_bytes(&group, words)?);
        agree(
            &group,
            "language/new-shard",
            Self::build(group.clone(), config, metadata, seed, lr),
        )
    }

    /// Local additive logit contribution, suitable for a device binding.
    pub fn local_model(&self) -> &Sequential {
        &self.model
    }
    pub fn hidden_range(&self) -> Range<usize> {
        self.range.clone()
    }
    pub fn steps(&self) -> u64 {
        self.metadata.training.global_step
    }

    /// Compute a full next-token loss and update local parameters and moments.
    /// Reject different rank inputs before differentiating any partial logits.
    pub fn train_step(&mut self, rows: &[impl AsRef<[usize]>]) -> Result<LanguageMetrics> {
        let (model, mut update) = self.split_for_backend();
        update.run(rows, |x, _| Ok((model.forward(x)?, ())), |_, _, _| Ok(()))
    }

    /// Bind a device to the local model once, then reuse the update handle.
    pub fn split_for_backend(&mut self) -> (&Sequential, ParallelLanguageUpdate<'_>) {
        (
            &self.model,
            ParallelLanguageUpdate {
                group: &self.group,
                config: self.config,
                adam: &mut self.adam,
                step: &mut self.metadata.training.global_step,
            },
        )
    }

    fn partition(&self) -> Vec<u8> {
        format!(
            "plif-v1/{}/{}/{}/{}/{}",
            self.config.hidden,
            self.group.world_size(),
            self.group.rank(),
            self.range.start,
            self.range.end
        )
        .into_bytes()
    }

    /// Write one checksummed file per rank. The directory may be shared or
    /// rank-local. Choose a fresh directory for each snapshot.
    pub fn save(&self, dir: impl AsRef<Path>) -> Result<()> {
        let group = &self.group;
        let path = dir.as_ref().join(format!("rank-{}.nfg", group.rank()));
        let prepare = || -> Result<()> {
            fs::create_dir_all(dir.as_ref())?;
            if path.try_exists()? {
                return Err(invalid("language shard already exists"));
            }
            Ok(())
        };
        agree(
            group,
            &format!("language/shard-save/{}", self.steps()),
            prepare(),
        )?;
        let snapshot = if group.rank() == 0 {
            format!("{:?}/{}", SystemTime::now(), std::process::id()).into_bytes()
        } else {
            vec![]
        };
        let mut metadata = self.metadata.clone();
        metadata.extra.insert("partition".into(), self.partition());
        metadata.extra.insert(
            "snapshot".into(),
            group.broadcast_bytes("language/snapshot", snapshot)?,
        );
        agree(
            group,
            "language/write",
            checkpoint::save_training_checkpoint_with_metadata(
                path,
                &self.model,
                &self.adam,
                &metadata,
            ),
        )
    }

    /// Load only this rank's parameters and Adam state. All ranks verify
    /// vocabulary, partition, generation, optimizer progress and shared decay.
    pub fn load(
        group: CpuProcessGroup,
        words: &[impl AsRef<str>],
        hidden: usize,
        dir: impl AsRef<Path>,
    ) -> Result<Self> {
        let mut shard = Self::new(group.clone(), words, hidden, 0, 0.001)?;
        let mut read = || -> Result<_> {
            let path = dir.as_ref().join(format!("rank-{}.nfg", group.rank()));
            let state = checkpoint::load_training_checkpoint_with_metadata(
                path,
                &shard.model,
                &mut shard.adam,
            )?;
            if state.extra.get("vocabulary") != shard.metadata.extra.get("vocabulary")
                || state.extra.get("partition") != Some(&shard.partition())
                || state.extra.get("snapshot").is_none_or(Vec::is_empty)
                || state.training.global_step != shard.adam.steps()
            {
                return Err(invalid("language shard metadata mismatch"));
            }
            Ok(state)
        };
        shard.metadata = agree(&group, "language/shard-read", read())?;
        let mut signature = shard.metadata.extra["snapshot"].clone();
        signature.extend(shard.steps().to_le_bytes());
        signature.extend(shard.adam.learning_rate().to_le_bytes());
        signature.extend(shard.model.parameters()[1].item()?.to_le_bytes());
        let reference = group.broadcast_bytes(
            "language/shard-generation",
            if group.rank() == 0 {
                signature.clone()
            } else {
                vec![]
            },
        )?;
        agree(
            &group,
            "language/shard-verify",
            if reference == signature {
                Ok(shard)
            } else {
                Err(invalid("mixed language snapshots"))
            },
        )
    }

    /// Run a rank-local inference callback, then add its partial logits to
    /// the other ranks'. Each rank contributes one vector of vocabulary size.
    pub fn logits_with(
        &self,
        token: usize,
        run: impl FnOnce(usize) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let local = || -> Result<_> {
            if token >= self.config.vocabulary {
                return Err(invalid("invalid language token"));
            }
            let logits = run(token)?;
            if logits.dtype() != DType::F32 || logits.numel() != self.config.vocabulary {
                return Err(invalid("expected one F32 logit per vocabulary entry"));
            }
            logits.reshape(&[self.config.vocabulary])
        };
        let contribution = agree(&self.group, "language/partial", local())?;
        sum_shards(
            &contribution,
            &self.group,
            &format!("language/decode/{token}"),
        )
    }

    /// Create independent request state without duplicating model weights.
    pub fn decoder(&self) -> Result<LanguageDecoder<'_>> {
        let p = self.model.parameters();
        let cell = Neuron::parametric_lif(2., false, Default::default(), DType::F32)?;
        cell.w().unwrap().assign_tensor(&p[1])?;
        Ok(LanguageDecoder {
            shard: self,
            embedding: p[0].clone(),
            cell,
            head: Linear::from_weights(p[2].clone(), p.get(3).cloned())?,
            voltage: None,
        })
    }
}

impl ParallelLanguageUpdate<'_> {
    /// Compute local partial logits and retain an opaque tape. The backward
    /// callback receives the global loss seed and returns local parameter
    /// gradients in the order supplied to the forward callback.
    pub fn step_with<T>(
        &mut self,
        rows: &[impl AsRef<[usize]>],
        forward: impl FnOnce(&Tensor, &[Tensor]) -> Result<(Tensor, T)>,
        backward: impl FnOnce(T, &Tensor) -> Result<Vec<Tensor>>,
    ) -> Result<LanguageMetrics> {
        self.run(
            rows,
            |x, params| {
                let (logits, tape) = forward(x, params)?;
                let partial = logits.detach();
                partial.set_requires_grad(true)?;
                Ok((partial, tape))
            },
            |tape, partial, params| {
                let values = partial
                    .grad()
                    .ok_or_else(|| invalid("missing language logit gradient"))?;
                let seed = Tensor::from_f32_values(
                    values.into_iter().map(|v| v as f32).collect(),
                    partial.shape(),
                )?;
                let gradients = backward(tape, &seed)?;
                if gradients.len() != params.len() {
                    return Err(invalid("language gradient count mismatch"));
                }
                for (p, g) in params.iter().zip(gradients) {
                    if p.shape() != g.shape() || p.dtype() != g.dtype() {
                        return Err(invalid("language gradient layout mismatch"));
                    }
                    let data = g.data();
                    if !data.iter().all(|v| v.is_finite()) {
                        return Err(invalid("nonfinite language gradient"));
                    }
                    p.set_grad(data)?;
                }
                Ok(())
            },
        )
    }

    fn run<T>(
        &mut self,
        rows: &[impl AsRef<[usize]>],
        forward: impl FnOnce(&Tensor, &[Tensor]) -> Result<(Tensor, T)>,
        finish: impl FnOnce(T, &Tensor, &[Tensor]) -> Result<()>,
    ) -> Result<LanguageMetrics> {
        let group = self.group;
        let next = self
            .step
            .checked_add(1)
            .ok_or_else(|| invalid("language step overflow"))?;
        let batch = agree(group, "language/shard-batch", self.config.batch(rows))?;
        let mut ids = batch.inputs().data_i64()?;
        ids.extend(batch.targets(-1));
        let bytes = ids
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect::<Vec<_>>();
        let root = group.broadcast_bytes(
            "language/tokens",
            if group.rank() == 0 {
                bytes.clone()
            } else {
                vec![]
            },
        )?;
        agree(
            group,
            "language/verify-tokens",
            if root == bytes {
                Ok(())
            } else {
                Err(invalid("tensor parallel batches differ"))
            },
        )?;
        self.adam.zero_grad();
        let params = self.adam.parameters();
        let local = forward(batch.inputs(), params).and_then(|(y, tape)| {
            let shape = batch.inputs().shape();
            if y.dtype() != DType::F32 || y.shape() != [shape[0], shape[1], self.config.vocabulary]
            {
                return Err(invalid(
                    "expected F32 [batch, time, vocabulary] partial logits",
                ));
            }
            Ok((y, tape))
        });
        let (partial, tape) = agree(group, "language/local-forward", local)?;
        let logits = sum_shards(&partial, group, &format!("language/logits/{next}"))?;
        let backward = || -> Result<_> {
            let (loss, metrics) = token_loss(&logits, &batch.labels, &batch.valid, None)?;
            loss.ok_or_else(|| invalid("missing language loss"))?
                .backward()?;
            finish(tape, &partial, params)?;
            let grad = params[1]
                .grad()
                .ok_or_else(|| invalid("missing PLIF gradient"))?;
            Ok((metrics, grad))
        };
        let (metrics, grad) = agree(group, "language/shard-backward", backward())?;
        params[1].set_grad(group.all_reduce_sum_tagged("language/decay", &grad)?)?;
        // If a rank cannot stage Adam, it still votes. The other ranks then
        // roll back their candidate weights before publishing any moments.
        let mut voted = false;
        let result = self
            .adam
            .try_step_with_probe(&mut |_| {
                voted = true;
                agree(group, "language/commit", Ok(()))
            })
            .unwrap_or_else(|| Err(invalid("Adam does not support synchronized updates")));
        if !voted {
            return agree(group, "language/commit", result.map(|()| metrics));
        }
        result?;
        *self.step = next;
        Ok(metrics)
    }
}

/// One autoregressive request. Ranks must process requests in the same order.
#[derive(Debug)]
pub struct LanguageDecoder<'a> {
    shard: &'a ParallelLanguage,
    embedding: Tensor,
    cell: Neuron,
    head: Linear,
    voltage: Option<Tensor>,
}

/// A greedy generation request. Applications own transport and admission.
#[derive(Clone, Debug)]
pub struct LanguageRequest {
    pub prompt: Vec<usize>,
    pub max_new_tokens: usize,
    pub eos: Option<usize>,
}

impl LanguageDecoder<'_> {
    /// Run a serial application request queue on rank zero. Workers call the
    /// same method, but never poll their iterators or invoke their reply hooks.
    /// Each new prompt starts from reset. Reply errors stop all ranks.
    pub fn serve(
        &mut self,
        requests: impl IntoIterator<Item = LanguageRequest>,
        mut reply: impl FnMut(&[usize]) -> Result<()>,
    ) -> Result<()> {
        let group = &self.shard.group;
        let mut requests = requests.into_iter();
        loop {
            let payload = if group.rank() == 0
                && let Some(request) = requests.next()
            {
                let header = [
                    request.max_new_tokens as u64,
                    request.eos.map_or(u64::MAX, |v| v as u64),
                ];
                header
                    .into_iter()
                    .chain(request.prompt.into_iter().map(|id| id as u64))
                    .flat_map(u64::to_le_bytes)
                    .collect()
            } else {
                Vec::new()
            };
            let payload = group.broadcast_bytes("language/request", payload)?;
            if payload.is_empty() {
                return Ok(());
            }
            let ([limit, eos, prompt @ ..], []) = payload.as_chunks::<8>() else {
                return Err(invalid("invalid language request"));
            };
            let decode = |v| usize::try_from(v).map_err(|_| invalid("oversized language request"));
            let limit = decode(u64::from_le_bytes(*limit))?;
            let eos = match u64::from_le_bytes(*eos) {
                u64::MAX => None,
                id => Some(decode(id)?),
            };
            let tokens = prompt
                .iter()
                .map(|v| decode(u64::from_le_bytes(*v)))
                .collect::<Result<Vec<_>>>()?;
            let output = self.generate(&tokens, limit, eos)?;
            agree(
                group,
                "language/reply",
                if group.rank() == 0 {
                    reply(&output)
                } else {
                    Ok(())
                },
            )?;
        }
    }

    pub fn reset(&mut self) {
        self.voltage = None;
    }
    /// Advance one token. Only commit voltage after a successful collective.
    pub fn step(&mut self, token: usize) -> Result<Tensor> {
        let mut next = None;
        let result = crate::no_grad(|| {
            self.shard.logits_with(token, |id| {
                let input = self.embedding.narrow(0, id, 1)?;
                let (spike, state) = self
                    .cell
                    .single_step_with_state(&input, self.voltage.as_ref())?;
                next = Some(state);
                self.head.forward(&spike)
            })
        })?;
        self.voltage = next;
        Ok(result)
    }

    /// Start a fresh prompt and return only newly generated IDs, including EOS.
    pub fn generate(
        &mut self,
        prompt: &[usize],
        limit: usize,
        eos: Option<usize>,
    ) -> Result<Vec<usize>> {
        let valid = !prompt.is_empty()
            && prompt
                .iter()
                .chain(eos.iter())
                .all(|&id| id < self.shard.config.vocabulary);
        agree(
            &self.shard.group,
            &format!("language/prompt/{}/{limit}/{eos:?}", prompt.len()),
            if valid {
                Ok(())
            } else {
                Err(invalid("invalid language prompt"))
            },
        )?;
        self.reset();
        let mut output = Vec::new();
        let mut logits = self.step(prompt[0])?;
        for &id in &prompt[1..] {
            logits = self.step(id)?;
        }
        for _ in 0..limit {
            let id = logits.argmax(0)?[0];
            output.push(id);
            if Some(id) == eos {
                break;
            }
            logits = self.step(id)?;
        }
        Ok(output)
    }
}
