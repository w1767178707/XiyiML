//! Synchronous, sample-weighted data parallelism for native F64 graphs.
use super::*;
use nn::CpuProcessGroup;

/// Replicate a model on independent Vulkan contexts. Local forward and reverse
/// passes and SGD updates stay on the devices. A packed double-precision host
/// sum combines each device's gradients and, optionally, those of other ranks.
///
/// Each example must be independent along dimension zero. Mutable layer state
/// such as running statistics and dropout streams is currently unsupported.
/// Call [Self::sync_to_cpu] to copy updated parameters to the original model.
#[derive(Debug)]
pub struct DataParallel64<'a> {
    replicas: Vec<Model64<'a>>,
    group: Option<CpuProcessGroup>,
}

struct Shard {
    units: usize,
    loss: V,
    gradients: Vec<Option<V>>,
}

// Before entering a collective or committing a candidate, all ranks must have
// completed the preceding stage successfully. A bad batch can be retried.
fn agree<T>(group: Option<&CpuProcessGroup>, stage: &str, local: Result<T>) -> Result<T> {
    if let Some(g) = group {
        let failed = g.all_reduce_sum_tagged(stage, &[f64::from(local.is_err())])?[0];
        if failed != 0. && local.is_ok() {
            return Err(invalid(format!("another rank rejected {stage}")));
        }
    }
    local
}

impl<'a> DataParallel64<'a> {
    /// Bind an initialized F64 module once per device context.
    pub fn new<M: Module + 'static>(model: &'a M, devices: &[Gpu]) -> Result<Self> {
        Self::build(devices, |gpu| Model64::bind(gpu, model, Some(model)))
    }

    /// Bind an explicit graph. For multiple ports, use [Self::step_with_loss].
    pub fn from_graph(graph: &'a ForwardGraph<'_>, devices: &[Gpu]) -> Result<Self> {
        Self::build(devices, |gpu| Model64::bind(gpu, graph, None))
    }

    fn build(devices: &[Gpu], bind: impl Fn(&Gpu) -> Result<Model64<'a>>) -> Result<Self> {
        if devices.is_empty() {
            return Err(invalid("F64 data parallelism needs a device"));
        }
        let mut replicas: Vec<Model64<'a>> = Vec::with_capacity(devices.len());
        for (i, gpu) in devices.iter().enumerate() {
            if devices[..i].iter().any(|prev| Arc::ptr_eq(&prev.0, &gpu.0)) {
                return Err(invalid("use each F64 GPU context once"));
            }
            let m = bind(gpu)?;
            m.check_active()?;
            if m.kernels.iter().any(|k| match &k.op {
                Op::Embedding(e) => e.mutable_state().is_some(),
                Op::Norm(n) => n.mutable_state().is_some(),
                Op::Spatial(op) => op.stream().is_some(),
                op => op.random().is_some(),
            }) {
                return Err(invalid("F64 replicas require immutable layer state"));
            }
            if let Some(first) = replicas.first()
                && first.parameter_ids() != m.parameter_ids()
            {
                return Err(invalid("inconsistent F64 parameter order"));
            }
            replicas.push(m);
        }
        Ok(Self {
            replicas,
            group: None,
        })
    }

    /// Synchronize all weights (including frozen ones) from rank zero and
    /// enable an F64 all-reduce for each step. Ranks must bind the same model
    /// and enter steps in the same order, but may have unequal batch sizes.
    pub fn with_process_group(mut self, group: CpuProcessGroup) -> Result<Self> {
        let m = &self.replicas[0];
        let names = m
            .source
            .named_parameters()
            .into_iter()
            .map(|(name, p)| (p.id(), name))
            .collect::<HashMap<_, _>>();
        let schema = m
            .params
            .iter()
            .zip(&m.active)
            .map(|(p, active)| (names.get(&p.id()), p.shape(), active))
            .collect::<Vec<_>>();
        let packed = if group.rank() == 0 {
            download(&m.gpu, &m.weights()).map(|values| {
                values
                    .into_iter()
                    .flat_map(|x| x.data())
                    .collect::<Vec<f64>>()
            })
        } else {
            Ok(Vec::new())
        };
        let packed = agree(Some(&group), "f64/initial-read", packed)?;
        let values = group.broadcast_f64(&format!("f64/weights/{schema:?}"), &packed)?;
        let new = agree(Some(&group), "f64/initial-write", self.stage(&values, None))?;
        self.commit(new);
        self.group = Some(group);
        Ok(self)
    }

    pub fn process_group(&self) -> Option<&CpuProcessGroup> {
        self.group.as_ref()
    }
    pub fn sync_to_cpu(&self) -> Result<()> {
        self.replicas[0].sync_to_cpu()
    }

    /// Forward resident shards in device order without host copies.
    /// Requires one input and one output per local replica.
    pub fn forward_shards(&self, inputs: &[&V]) -> Result<Vec<V>> {
        if inputs.len() != self.replicas.len() {
            return Err(invalid("expected one resident input per F64 replica"));
        }
        for (replica, input) in self.replicas.iter().zip(inputs) {
            if replica.outputs.len() != 1 || !Arc::ptr_eq(&replica.gpu.0, &input.gpu().0) {
                return Err(invalid(
                    "expected a single output and matching F64 GPU context",
                ));
            }
        }
        self.replicas
            .iter()
            .zip(inputs)
            .map(|(replica, &input)| {
                replica
                    .resident_forward(&[input])?
                    .pop()
                    .ok_or_else(|| invalid("missing F64 replica output"))
            })
            .collect()
    }

    /// Evaluate one local replica with its current weights.
    pub fn predict(&self, index: usize, x: &Tensor) -> Result<Tensor> {
        self.replicas
            .get(index)
            .ok_or_else(|| invalid("invalid F64 replica index"))?
            .predict(x)
    }

    /// Mean squared error over all output elements across all ranks.
    pub fn train_mse_batch(&mut self, x: &Tensor, target: &Tensor, lr: f64) -> Result<f64> {
        self.batch("mse", x, lr, |m, out, start, n| {
            if target.shape().first() != x.shape().first() {
                return Err(invalid("F64 MSE batch sizes differ"));
            }
            let y = m.gpu.upload_f64(&target.narrow(0, start, n)?)?;
            let (loss, grad) = out.mse_seed(&y)?;
            Ok((out.numel(), loss, vec![grad]))
        })
    }

    /// Mean cross entropy for logits of shape [batch, classes].
    pub fn train_batch(&mut self, x: &Tensor, labels: &[usize], lr: f64) -> Result<f64> {
        self.batch("classes", x, lr, |m, out, start, n| {
            if x.shape().first() != Some(&labels.len()) || out.shape().first() != Some(&n) {
                return Err(invalid("expected one label per F64 example"));
            }
            let ids = &labels[start..start + n];
            let y = Tensor::new(ids.iter().map(|&i| i as f64).collect(), [n])?;
            let (loss, grad) =
                out.class_seed(&m.gpu.upload_f64(&y)?, *ids.iter().max().unwrap())?;
            Ok((n, loss, vec![grad]))
        })
    }

    fn batch(
        &mut self,
        kind: &str,
        x: &Tensor,
        lr: f64,
        f: impl Fn(&Model64<'a>, &V, usize, usize) -> Result<(usize, V, Vec<V>)>,
    ) -> Result<f64> {
        let size = x.shape().first().copied().unwrap_or_default();
        let count = self.replicas.len();
        let local = self.collect(lr, |i, m| {
            if size < count || !m.can_classify() {
                return Err(invalid(
                    "expected one input/output and at least one row per F64 replica",
                ));
            }
            let start = i * (size / count) + i.min(size % count);
            let n = size / count + usize::from(i < size % count);
            let input = m.upload_input(&x.narrow(0, start, n)?)?;
            Self::shard(m, &[input], |out| f(m, &out[0], start, n))
        });
        self.finish(kind, lr, local)
    }

    /// Train on pre-uploaded inputs, one slice per local device. Return a
    /// positive denominator, scalar local mean and one mean gradient per output.
    /// For example, return the local sample count for a per-sample mean.
    pub fn step_with_loss(
        &mut self,
        inputs: &[&[&V]],
        lr: f64,
        mut f: impl FnMut(usize, &[V]) -> Result<(usize, V, Vec<V>)>,
    ) -> Result<f64> {
        let local = self.collect(lr, |i, m| {
            if inputs.len() != self.replicas.len() {
                return Err(invalid("one shard required per F64 replica"));
            }
            let x = inputs[i].iter().copied().cloned().collect::<Vec<_>>();
            Self::shard(m, &x, |out| f(i, out))
        });
        self.finish("custom", lr, local)
    }

    fn shard(
        m: &Model64<'a>,
        x: &[V],
        f: impl FnOnce(&[V]) -> Result<(usize, V, Vec<V>)>,
    ) -> Result<Shard> {
        m.gpu.segment(||{
            let tape=m.forward(x,true)?;
            let out=m.outputs.iter().map(|&i|tape.values[i].isolated_view()).collect::<Vec<_>>();
            let (units,loss,seeds)=f(&out)?;
            loss.check(&m.gpu)?;
            if units==0||loss.numel()!=1||loss.tokens.is_some()||seeds.iter().any(|s|s.tokens.is_some()){
                return Err(invalid("F64 replicas require a positive denominator, scalar loss and floating gradients"));
            }
            let g=m.backward(&tape,&seeds)?;
            if g.weights.iter().all(Option::is_none){return Err(invalid("no connected F64 parameters"));}
            Ok(Shard{units,loss,gradients:g.weights})
        })
    }

    fn collect(
        &self,
        lr: f64,
        mut submit: impl FnMut(usize, &Model64<'a>) -> Result<Shard>,
    ) -> Result<Vec<f64>> {
        if !lr.is_finite() || lr <= 0. {
            return Err(invalid("expected positive finite F64 learning rate"));
        }
        self.replicas[0].check_active()?;
        // Submit every local device before waiting on the first readback.
        let work = self
            .replicas
            .iter()
            .enumerate()
            .map(|(i, m)| submit(i, m))
            .collect::<Result<Vec<_>>>()?;
        let len = self.replicas[0]
            .params
            .iter()
            .map(Tensor::numel)
            .sum::<usize>();
        let mut sum = vec![0.; len + 2];
        for (m, shard) in self.replicas.iter().zip(work) {
            let buffers = std::iter::once(&shard.loss)
                .chain(shard.gradients.iter().flatten())
                .collect::<Vec<_>>();
            let mut values = download(&m.gpu, &buffers)?.into_iter();
            let count = shard.units as f64;
            sum[0] += count;
            sum[1] += values.next().unwrap().item()? * count;
            let mut dst = &mut sum[2..];
            for (p, grad) in m.params.iter().zip(shard.gradients) {
                let (chunk, rest) = dst.split_at_mut(p.numel());
                if grad.is_some() {
                    let d = values.next().unwrap();
                    if d.shape() != p.shape() {
                        return Err(invalid("F64 replica gradient shape mismatch"));
                    }
                    for (s, v) in chunk.iter_mut().zip(d.data()) {
                        *s += v * count;
                    }
                }
                dst = rest;
            }
        }
        Ok(sum)
    }

    fn finish(&mut self, kind: &str, lr: f64, local: Result<Vec<f64>>) -> Result<f64> {
        let group = self.group.as_ref();
        let mut sum = agree(group, "f64/shards", local)?;
        if let Some(g) = group {
            sum = g.all_reduce_sum_tagged(&format!("f64/{kind}/{}", lr.to_bits()), &sum)?;
        }
        if !sum.iter().all(|v| v.is_finite()) {
            return Err(invalid("non-finite F64 replica loss or gradients"));
        }
        let n = sum[0];
        for x in &mut sum[1..] {
            *x /= n;
        }
        let next = agree(group, "f64/commit", self.stage(&sum[2..], Some(lr)))?;
        self.commit(next);
        Ok(sum[1])
    }

    // Build a complete replacement before changing any live weight handles.
    fn stage(&self, values: &[f64], rate: Option<f64>) -> Result<Vec<Vec<V>>> {
        let mut tail = values;
        let mut host = Vec::new();
        for p in &self.replicas[0].params {
            let (data, rest) = tail
                .split_at_checked(p.numel())
                .ok_or_else(|| invalid("short F64 parameter packet"))?;
            host.push(Tensor::new(data.to_vec(), p.shape())?);
            tail = rest;
        }
        if !tail.is_empty() {
            return Err(invalid("long F64 parameter packet"));
        }
        self.replicas
            .iter()
            .map(|m| {
                let tensors = m.upload(&host.iter().collect::<Vec<_>>())?;
                if let Some(lr) = rate {
                    let gradients = tensors
                        .iter()
                        .zip(&m.active)
                        .map(|(v, &active)| active.then_some(v))
                        .collect::<Vec<_>>();
                    let (next, _) = train64::update64(
                        &m.gpu,
                        &m.weights(),
                        &gradients,
                        lr,
                        None,
                        UpdateCheck::Checked,
                        std::iter::empty(),
                    )?;
                    Ok(next)
                } else {
                    Ok(tensors)
                }
            })
            .collect()
    }

    fn commit(&mut self, next: Vec<Vec<V>>) {
        for (m, weights) in self.replicas.iter_mut().zip(next) {
            m.install_weights(&weights);
        }
    }
}
