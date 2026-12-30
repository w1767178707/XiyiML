use super::*;
use crate::losses::{ClassTargets, cross_entropy};
use xiyiml::snn::distributed::{
    LanguageMetrics, LanguageModelConfig, LanguageUpdate, ParallelLanguageUpdate, shard_range,
};

impl DataParallel<'_> {
    /// Train one hidden-axis shard per rank, with one Vulkan device per shard.
    /// All ranks supply the same rows. Only partial logits and the scalar PLIF
    /// gradient cross rank boundaries. The optimizer remains rank-local.
    pub fn train_language_shard(
        &mut self,
        update: &mut ParallelLanguageUpdate<'_>,
        rows: &[impl AsRef<[usize]>],
    ) -> Result<LanguageMetrics> {
        let net = &self.replicas[0];
        let mut weights = Vec::new();
        let metrics = update.step_with(
            rows,
            |x, params| {
                if self.replicas.len() != 1 {
                    return Err(invalid("bind one device per tensor-parallel language rank"));
                }
                let binding = self.optimizer_binding(params)?;
                weights = binding.weights;
                let mut tape = net.spike_tape()?;
                let partial = tape.forward(&net.gpu.tokens(x)?)?.to_cpu()?;
                Ok((partial, (tape, binding.indices)))
            },
            |(mut tape, indices), seed| {
                let grads = tape.backward(&[&net.gpu.upload(seed)?], &[])?.parameters;
                let ordered = indices
                    .into_iter()
                    .map(|i| {
                        grads[i]
                            .as_ref()
                            .ok_or_else(|| invalid("missing language shard gradient"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                net.gpu.download(&ordered)
            },
        )?;
        for (dst, src) in weights {
            dst.write_slot(&src)?;
        }
        Ok(metrics)
    }

    /// Run next-token BPTT on one or more local GPUs. Use the model and
    /// update handle returned together by DistributedLanguage::split_for_backend.
    /// GPU replicas compute logits, masked losses and gradients. The host
    /// combines valid-token means, runs synchronized Adam and refreshes the
    /// replicas. All ranks participate, including ranks with invalid batches.
    pub fn train_language_batch(
        &mut self,
        update: &mut LanguageUpdate<'_>,
        rows: &[impl AsRef<[usize]>],
    ) -> Result<LanguageMetrics> {
        let mut weights = Vec::new();
        let metrics = update.step_with(|config, parameters| {
            let binding = self.optimizer_binding(parameters)?;
            let mut batch = self.language_gradients(config, rows)?;
            let grads = binding
                .indices
                .into_iter()
                .map(|i| {
                    batch.gradients[i]
                        .take()
                        .ok_or_else(|| invalid("missing language gradient"))
                })
                .collect::<Result<Vec<_>>>()?;
            weights = binding.weights;
            Ok((batch.examples, batch.loss, grads))
        })?;
        for (dst, src) in weights {
            dst.write_slot(&src)?;
        }
        Ok(metrics)
    }

    fn language_gradients(
        &self,
        config: LanguageModelConfig,
        rows: &[impl AsRef<[usize]>],
    ) -> Result<Batch> {
        let count = self.replicas.len();
        if rows.len() < count {
            return Err(invalid("expected at least one sequence per local GPU"));
        }
        let mut shards = Vec::with_capacity(count);
        for (i, replica) in self.replicas.iter().enumerate() {
            let batch = config.batch(&rows[shard_range(rows.len(), i, count)?])?;
            let tokens = replica.gpu.tokens(batch.inputs())?;
            let labels = ClassTargets::new(
                &replica.gpu,
                &batch.targets(-100),
                config.vocabulary,
                Some(-100),
            )?;
            shards.push((tokens, labels, batch.valid_tokens()));
        }
        let inputs = shards.iter().map(|(x, _, _)| [x]).collect::<Vec<_>>();
        let batches = inputs.iter().map(<[_; 1]>::as_slice).collect::<Vec<_>>();
        let mut mean = Mean::default();
        self.accumulate(&batches, &mut mean, |rank, outputs| {
            let (tokens, labels, valid) = &shards[rank];
            let [logits] = outputs else {
                return Err(invalid("expected a single language model output"));
            };
            let shape = tokens.shape();
            if logits.shape() != [shape[0], shape[1], config.vocabulary] {
                return Err(invalid("expected [batch, time, vocabulary] logits"));
            }
            // Flatten B,T into rows for the class-last vocabulary projection.
            // The backward pass requires the original three-dimensional shape.
            let flat = logits.reshape(&[tokens.numel(), config.vocabulary])?;
            let (loss, mut seeds) = cross_entropy(&flat, labels, &Default::default())?;
            seeds[0] = seeds[0].reshape(logits.shape())?;
            Ok((*valid, loss, seeds))
        })?;
        mean.finish()
    }
}
