//! Synchronous data parallelism over Vulkan queues and optional CPU process groups.
use super::*;
use std::collections::HashMap;
use xiyiml::nn::ShardedOptimizer;

mod language;

impl Gpu {
    /// Current (live, reserved) bytes from this Vulkan device's allocator.
    /// The driver may not provide a report. This includes staging allocations
    /// and is not a measurement of physical VRAM residency.
    pub fn allocator_bytes(&self) -> Option<(u64, u64)> {
        self.0
            .device
            .generate_allocator_report()
            .map(|r| (r.total_allocated_bytes, r.total_reserved_bytes))
    }

    /// Drop reusable operation bindings and the cached readback buffer.
    /// Live tensors and bound plans stay valid. Returns the staging bytes released.
    pub fn trim_memory(&self) -> u64 {
        self.clear_operation_cache();
        self.0
            .staging
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .map_or(0, |b| b.size())
    }

    /// Open a hardware adapter in the order reported by [`Gpu::available_devices`].
    /// Each call creates an independent context, even for the same adapter.
    pub fn at_index(index: usize) -> Result<Self> {
        let adapter = Self::adapters()?
            .into_iter()
            .nth(index)
            .ok_or_else(|| invalid(format!("no Vulkan GPU at index {index}")))?;
        Self::open(adapter)
    }

    /// Open distinct Vulkan adapters of one model, in enumeration order.
    /// An empty name accepts any model. Never fills a missing rank by opening
    /// the same adapter twice or silently mixing integrated and discrete GPUs.
    pub fn matching_group(name: &str, count: usize) -> Result<Vec<Self>> {
        if count == 0 {
            return Err(invalid("a GPU group must have at least one device"));
        }
        let pattern = name.to_lowercase();
        let mut groups = HashMap::new();
        let mut devices = Vec::new();
        for adapter in Self::adapters()? {
            let info = adapter.get_info();
            devices.push(info.name.clone());
            if !info.name.to_lowercase().contains(&pattern) {
                continue;
            }
            let key = (info.vendor, info.device, info.name, info.device_type);
            let group = groups.entry(key).or_insert_with(Vec::new);
            group.push(adapter);
            if group.len() == count {
                return group.drain(..).map(Self::open).collect();
            }
        }
        Err(invalid(format!(
            "need {count} matching Vulkan GPUs for {name:?}, available: {devices:?}"
        )))
    }
}

/// Synchronous training on replicas initialized from a common CPU snapshot.
///
/// Each device computes a local mean loss and its gradients. The host weights
/// both by the number of examples and broadcasts the same F32 gradients to
/// every replica. This requires a readback and upload on every step. Layers
/// with running statistics or independent random streams are unsupported.
/// Default SGD updates the device replicas. [`Self::with_sharded_optimizer`]
/// moves the optimizer to CPU owners across processes and streams updated
/// weights to the replicas. Use [`Self::sync_to_cpu`] before saving the model.
#[derive(Debug)]
pub struct DataParallel<'a> {
    replicas: Vec<Accelerated<'a>>,
    sharded: Option<Offload>,
}

#[derive(Debug)]
struct Offload {
    optimizer: ShardedOptimizer,
    binding: OptimizerBinding,
}

#[derive(Debug)]
struct OptimizerBinding {
    // Registration order can differ from the device traversal order.
    indices: Vec<usize>,
    weights: Vec<(GpuTensor, Tensor)>,
}

/// Forward one resident shard per pre-bound F32 replica. Outputs stay in device
/// order, without copying them through host memory. Construct matching replicas
/// once using [DataParallel::new], or bind independent inference models.
pub fn data_parallel(
    replicas: &[Accelerated<'_>],
    inputs: &[&GpuTensor],
) -> Result<Vec<GpuTensor>> {
    if replicas.is_empty() || inputs.len() != replicas.len() {
        return Err(invalid("expected one resident input per GPU replica"));
    }
    for (replica, input) in replicas.iter().zip(inputs) {
        replica.gpu().check(input)?;
    }
    replicas
        .iter()
        .zip(inputs)
        .map(|(replica, input)| replica.forward(input))
        .collect()
}

impl<'a> DataParallel<'a> {
    /// Build a replica of the same module on each independent GPU context.
    pub fn new<M: Module + 'static>(model: &'a M, devices: &[Gpu]) -> Result<Self> {
        Self::build(devices, |gpu| gpu.accelerate(model))
    }

    /// Build replicas of a borrowed graph, including multi-input graphs.
    pub fn from_graph(graph: &'a nn::ForwardGraph<'_>, devices: &[Gpu]) -> Result<Self> {
        Self::build(devices, |gpu| gpu.accelerate_graph(graph))
    }

    fn build(devices: &[Gpu], compile: impl Fn(&Gpu) -> Result<Accelerated<'a>>) -> Result<Self> {
        if devices.is_empty()
            || devices
                .iter()
                .enumerate()
                .any(|(i, gpu)| devices[..i].iter().any(|d| Arc::ptr_eq(&d.0, &gpu.0)))
        {
            return Err(invalid(
                "provide at least one GPU and use each context once",
            ));
        }
        let mut replicas: Vec<Accelerated<'a>> = Vec::with_capacity(devices.len());
        for gpu in devices {
            let replica = compile(gpu)?;
            if !replica.supports_training() {
                return Err(invalid("data parallelism needs a trainable GPU model"));
            }
            if let Plan::Graph(ops, _) | Plan::Chain(ops) = &replica.plan
                && ops.iter().any(|op| match op {
                    Kernel::Dropout(_)
                    | Kernel::RRelu(_)
                    | Kernel::BatchNorm(_)
                    | Kernel::TemporalNorm(_) => true,
                    Kernel::ChannelNorm(layer) => !layer.running.is_empty(),
                    Kernel::PoolNd(pool) => pool.is_fractional(),
                    Kernel::Coding(c) => c.stochastic(),
                    Kernel::Recurrent(layer) => layer.op.checkpoint_stream().is_some(),
                    _ => false,
                })
            {
                return Err(invalid(
                    "cannot synchronize running statistics or random streams across replicas",
                ));
            }
            if let Some(first) = replicas.first()
                && replica.parameter_ids() != first.parameter_ids()
            {
                return Err(invalid("replicas have different parameter order"));
            }
            replicas.push(replica);
        }
        Ok(Self {
            replicas,
            sharded: None,
        })
    }

    fn optimizer_binding(&self, parameters: &[Tensor]) -> Result<OptimizerBinding> {
        let replica = &self.replicas[0];
        let host: HashMap<_, _> = replica
            .source
            .parameters()
            .into_iter()
            .map(|p| (p.id(), p))
            .collect();
        let ids = replica.parameter_ids();
        let order: HashMap<_, _> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        if self.sharded.is_some()
            || ids.len() != order.len()
            || host.len() != ids.len()
            || host.values().filter(|p| p.requires_grad()).count() != parameters.len()
            || SEGMENT.with_borrow(Option::is_some)
        {
            return Err(invalid(
                "CPU optimizer needs a matching unbound model outside command capture",
            ));
        }
        let indices = parameters
            .iter()
            .map(|p| {
                order
                    .get(&p.id())
                    .copied()
                    .ok_or_else(|| invalid("optimizer was bound to another model"))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut weights = Vec::new();
        for model in &self.replicas {
            let params: Vec<_> = match &model.plan {
                Plan::Mlp { model, .. } => model
                    .parameter_pairs()
                    .flat_map(|(w, b)| std::iter::once(w).chain(b))
                    .collect(),
                Plan::Chain(ops) | Plan::Graph(ops, _) => {
                    ops.iter().flat_map(Kernel::parameters).collect()
                }
            };
            if params.len() != ids.len() {
                return Err(invalid("unmatched device parameter count"));
            }
            for (dst, id) in params.into_iter().zip(&ids) {
                let src = host
                    .get(id)
                    .ok_or_else(|| invalid("missing host parameter"))?;
                if dst.shape() != src.shape() || src.dtype() != xiyiml::DType::F32 {
                    return Err(invalid("device replicas need matching F32 parameters"));
                }
                weights.push((dst.clone(), src.clone()));
            }
        }
        Ok(OptimizerBinding { indices, weights })
    }

    /// Bind a sharded optimizer created from the same source module. This
    /// resets device weights from the synchronized CPU model. Each process can
    /// own one or more GPUs. Step methods supply the current learning rate.
    pub fn with_sharded_optimizer(mut self, optimizer: ShardedOptimizer) -> Result<Self> {
        let binding = self.optimizer_binding(optimizer.parameters());
        let failed = optimizer
            .process_group()
            .all_reduce_sum_tagged("gpu/bind", &[f64::from(binding.is_err())])?[0];
        let binding = binding?;
        if failed != 0. {
            return Err(invalid("another process rejected GPU optimizer binding"));
        }
        for (dst, src) in &binding.weights {
            dst.write_slot(src)?;
        }
        self.sharded = Some(Offload { optimizer, binding });
        Ok(self)
    }

    /// Inspect the local CPU shard and process group, if attached.
    pub fn sharded_optimizer(&self) -> Option<&ShardedOptimizer> {
        self.sharded.as_ref().map(|s| &s.optimizer)
    }

    /// Forward resident shards in device order with current replica weights.
    /// The caller controls the split and retains each output on its own GPU.
    pub fn forward_shards(&self, inputs: &[&GpuTensor]) -> Result<Vec<GpuTensor>> {
        data_parallel(&self.replicas, inputs)
    }

    /// Read-only access in the same order as the supplied devices.
    pub fn replicas(&self) -> &[Accelerated<'a>] {
        &self.replicas
    }

    /// Copy the first replica's synchronized weights to the original model.
    pub fn sync_to_cpu(&self) -> Result<()> {
        if self.sharded.is_some() {
            Ok(())
        } else {
            self.replicas[0].sync_to_cpu()
        }
    }

    /// Split a CPU classification batch along axis zero. Each device needs at
    /// least one example. Return the global mean cross entropy before updating.
    pub fn train_batch(&mut self, x: &Tensor, labels: &[usize], lr: f32) -> Result<f64> {
        self.train_batch_microbatched(x, labels, lr, usize::MAX)
    }

    /// Limit each device to at most `max_rows` examples per forward/backward.
    /// Keep only a single round's device gradients live. All rounds contribute
    /// to a single optimizer step. Requires independent examples.
    pub fn train_batch_microbatched(
        &mut self,
        x: &Tensor,
        labels: &[usize],
        lr: f32,
        max_rows: usize,
    ) -> Result<f64> {
        self.classify_batch(x, labels, lr, max_rows, None)
    }

    /// Run the same update as [`Self::train_batch_microbatched`] and sample
    /// live allocator bytes after each local loss, before the reverse pass.
    /// Returns the maximum of these snapshots per GPU, not a driver peak.
    pub fn train_batch_profiled(
        &mut self,
        x: &Tensor,
        labels: &[usize],
        lr: f32,
        max_rows: usize,
    ) -> Result<(f64, Vec<Option<u64>>)> {
        let mut samples = vec![None; self.replicas.len()];
        let loss = self.classify_batch(x, labels, lr, max_rows, Some(&mut samples))?;
        Ok((loss, samples))
    }

    fn classify_batch(
        &mut self,
        x: &Tensor,
        labels: &[usize],
        lr: f32,
        max_rows: usize,
        mut samples: Option<&mut [Option<u64>]>,
    ) -> Result<f64> {
        let n = self.replicas.len();
        let local = (|| {
            mlp::Update::sgd(lr)?;
            if max_rows == 0 || labels.len() < n || x.shape().first() != Some(&labels.len()) {
                return Err(invalid(
                    "expected positive microbatch size, one label per example and at least one example per GPU",
                ));
            }
            let mut mean = Mean::default();
            let mut start = 0;
            for round in labels.chunks(n.saturating_mul(max_rows)) {
                let mut shards = Vec::with_capacity(n);
                for (i, replica) in self.replicas.iter().take(round.len()).enumerate() {
                    let size = round.len() / n + usize::from(i < round.len() % n);
                    let input = replica.upload_input(&x.narrow(0, start, size)?)?;
                    shards.push((input, Target::Classes(&labels[start..start + size])));
                    start += size;
                }
                let batches: Vec<_> = shards.iter().map(|(x, y)| (x, *y)).collect();
                self.accumulate_targets(&batches, &mut mean, samples.as_deref_mut())?;
            }
            mean.finish()
        })();
        self.commit(local, lr)
    }

    /// One resident input and target per device, in replica order. Each
    /// output must be a matrix with one row per local example.
    pub fn step(&mut self, batches: &[(&GpuTensor, Target<'_>)], lr: f32) -> Result<f64> {
        let local = (|| {
            self.check_batch(batches.len(), lr)?;
            let mut mean = Mean::default();
            self.accumulate_targets(batches, &mut mean, None)?;
            mean.finish()
        })();
        self.commit(local, lr)
    }

    fn check_batch(&self, n: usize, lr: f32) -> Result<()> {
        mlp::Update::sgd(lr)?;
        if n != self.replicas.len() {
            return Err(invalid("expected one input shard per replica"));
        }
        Ok(())
    }

    fn accumulate_targets(
        &self,
        batches: &[(&GpuTensor, Target<'_>)],
        mean: &mut Mean,
        mut samples: Option<&mut [Option<u64>]>,
    ) -> Result<()> {
        let inputs: Vec<_> = batches
            .iter()
            .map(|(x, _)| std::slice::from_ref(x))
            .collect();
        self.accumulate(&inputs, mean, |rank, outputs| {
            let [y] = outputs else {
                return Err(invalid("provide a custom loss for multiple outputs"));
            };
            let (value, seed) = y.loss_seed(&mut cache::Labels::direct(batches[rank].1))?;
            if let Some(stats) = samples.as_deref_mut() {
                stats[rank] = stats[rank].max(y.gpu.allocator_bytes().map(|(live, _)| live));
            }
            Ok((y.shape()[0], value, vec![seed]))
        })
    }

    /// One list of resident inputs per GPU. On each local device return the
    /// number of examples, scalar mean loss, and gradients for all outputs.
    /// The callback records device operations only, with no host readbacks.
    pub fn step_with_loss(
        &mut self,
        batches: &[&[&GpuTensor]],
        lr: f32,
        loss: impl FnMut(usize, &[GpuTensor]) -> Result<(usize, GpuTensor, Vec<GpuTensor>)>,
    ) -> Result<f64> {
        let local = (|| {
            self.check_batch(batches.len(), lr)?;
            let mut mean = Mean::default();
            self.accumulate(batches, &mut mean, loss)?;
            mean.finish()
        })();
        self.commit(local, lr)
    }

    fn accumulate(
        &self,
        batches: &[&[&GpuTensor]],
        mean: &mut Mean,
        mut loss: impl FnMut(usize, &[GpuTensor]) -> Result<(usize, GpuTensor, Vec<GpuTensor>)>,
    ) -> Result<()> {
        // Submit all forward and reverse passes before the first host wait.
        let mut pending = Vec::with_capacity(batches.len());
        for (rank, (replica, inputs)) in self.replicas.iter().zip(batches).enumerate() {
            let ((count, value), grads) = replica.differentiate(inputs, None, |outputs| {
                let (count, value, seeds) = loss(rank, outputs)?;
                replica.gpu.check(&value)?;
                if count == 0 || value.tokens.is_some() || value.numel() != 1 {
                    return Err(invalid(
                        "expected a positive example count and scalar mean loss",
                    ));
                }
                Ok(((count, value), seeds))
            })?;
            pending.push((count, value, grads.parameters));
        }
        for (count, value, grads) in pending {
            mean.add(count, &value, &grads)?;
        }
        Ok(())
    }

    fn commit(&mut self, local: Result<Batch>, lr: f32) -> Result<f64> {
        if let Some(offload) = &mut self.sharded {
            // Even a process with a bad local batch participates in the vote.
            let report = match &local {
                Ok(b) => [0., b.examples as f64, b.loss * b.examples as f64],
                Err(_) => [1., 0., 0.],
            };
            let total = offload
                .optimizer
                .process_group()
                .all_reduce_sum_tagged(&format!("gpu/step/{}", lr.to_bits()), &report)?;
            let mut batch = local?;
            if total[0] != 0. {
                return Err(invalid("another process rejected its local GPU batch"));
            }
            let ordered: Vec<_> = offload
                .binding
                .indices
                .iter()
                .map(|&i| batch.gradients[i].take())
                .collect();
            offload.optimizer.set_learning_rate(f64::from(lr))?;
            offload
                .optimizer
                .step_with_gradients(batch.examples, &ordered)?;
            for (dst, src) in &offload.binding.weights {
                if src.requires_grad() {
                    dst.write_slot(src)?;
                }
            }
            return Ok(total[2] / total[1]);
        }
        let batch = local?;
        let mut updates = Vec::with_capacity(self.replicas.len());
        for replica in &self.replicas {
            let gradients = batch
                .gradients
                .iter()
                .map(|g| g.as_ref().map(|t| replica.gpu.upload(t)).transpose())
                .collect::<Result<Vec<_>>>()?;
            updates.push(replica.prepare_gradients(&gradients, lr)?);
        }
        for (replica, encoder) in self.replicas.iter().zip(updates) {
            replica.gpu.submit(encoder);
        }
        Ok(batch.loss)
    }
}

struct Batch {
    loss: f64,
    examples: usize,
    gradients: Vec<Option<Tensor>>,
}

#[derive(Default)]
struct Mean {
    loss_sum: f64,
    examples: usize,
    sums: Vec<Option<(Vec<usize>, Vec<f64>)>>,
}

impl Mean {
    fn add(&mut self, count: usize, loss: &GpuTensor, grads: &[Option<GpuTensor>]) -> Result<()> {
        if self.examples == 0 {
            self.sums = grads
                .iter()
                .map(|g| {
                    g.as_ref()
                        .map(|t| (t.shape().to_vec(), vec![0.; t.numel()]))
                })
                .collect();
        } else if grads.len() != self.sums.len()
            || grads.iter().zip(&self.sums).any(|(g, sum)| {
                g.as_ref().map(GpuTensor::shape) != sum.as_ref().map(|(shape, _)| shape.as_slice())
            })
        {
            return Err(invalid("replica gradient slots or shapes differ"));
        }
        self.examples = self
            .examples
            .checked_add(count)
            .filter(|&n| n as u64 <= (1 << 53))
            .ok_or_else(|| invalid("sample count overflow"))?;
        let tensors: Vec<_> = std::iter::once(loss)
            .chain(grads.iter().flatten())
            .collect();
        let host = loss.gpu.download(&tensors)?;
        self.loss_sum += count as f64 * host[0].item()?;
        for ((_, sum), grad) in self.sums.iter_mut().flatten().zip(&host[1..]) {
            grad.cpu_read(
                |xs| {
                    for (dst, x) in sum.iter_mut().zip(xs) {
                        *dst += count as f64 * f64::from(*x);
                    }
                },
                |_| unreachable!("GPU downloads are F32"),
            )?;
        }
        Ok(())
    }

    fn finish(self) -> Result<Batch> {
        if self.examples == 0 || !self.loss_sum.is_finite() || self.sums.iter().all(Option::is_none)
        {
            return Err(invalid(
                "expected a finite loss and at least one connected parameter",
            ));
        }
        let divisor = self.examples as f64;
        let gradients = self
            .sums
            .into_iter()
            .map(|sum| {
                sum.map(|(shape, values)| {
                    let values: Vec<_> = values.into_iter().map(|v| (v / divisor) as f32).collect();
                    if !values.iter().all(|x| x.is_finite()) {
                        return Err(invalid("nonfinite distributed gradient"));
                    }
                    Tensor::from_f32_values(values, shape)
                })
                .transpose()
            })
            .collect::<Result<_>>()?;
        Ok(Batch {
            loss: self.loss_sum / divisor,
            examples: self.examples,
            gradients,
        })
    }
}
