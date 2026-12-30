use super::*;
use xiyiml::snn::online::Pass;

/// Online FPTT with SGD. The trainable buffers are shared with the caller.
#[derive(Debug)]
pub struct GpuFptt {
    gpu: Gpu,
    params: Vec<GpuTensor>,
    average: Vec<GpuTensor>,
    alpha: f32,
    lr: f32,
}

struct Sequence {
    history: GpuTensor,
    failed: GpuTensor,
    previous: Vec<GpuTensor>,
}

fn snapshot(gpu: &Gpu, values: &[GpuTensor]) -> Result<Vec<GpuTensor>> {
    gpu.record(|enc| {
        values
            .iter()
            .map(|v| {
                let out = gpu.allocate(v.shape())?;
                out.copy_from(enc, &v.buffer);
                Ok(out)
            })
            .collect()
    })
}

impl GpuFptt {
    pub fn new(params: &[GpuTensor], alpha: f32, lr: f32) -> Result<Self> {
        mlp::Update::sgd(lr)?;
        let gpu = &params
            .first()
            .ok_or_else(|| invalid("empty FPTT parameters"))?
            .gpu;
        if alpha <= 0.
            || !alpha.is_normal()
            || !(2. * alpha).is_finite()
            || !(0.5 / alpha).is_normal()
        {
            return Err(invalid("invalid FPTT regularization strength"));
        }
        for (i, p) in params.iter().enumerate() {
            gpu.check(p)?;
            if !p.buffer.usage().contains(Usage::COPY_DST | Usage::COPY_SRC)
                || p.tokens.is_some()
                || params[..i].iter().any(|q| q.buffer == p.buffer)
            {
                return Err(invalid("FPTT requires distinct floating point buffers"));
            }
        }
        Ok(Self {
            gpu: gpu.clone(),
            params: params.to_vec(),
            average: snapshot(gpu, params)?,
            alpha,
            lr,
        })
    }

    pub fn running_average(&self) -> &[GpuTensor] {
        &self.average
    }

    /// Record GPU operations only. Return a scalar loss, next state and one
    /// unregularized gradient per parameter. Only Train advances the stream.
    /// A nonfinite step restores all weights and averages for this sequence.
    pub fn train<S>(
        &mut self,
        steps: usize,
        state: &mut Option<S>,
        mut step: impl FnMut(usize, Option<&S>, Pass) -> Result<(GpuTensor, S, Vec<Option<GpuTensor>>)>,
    ) -> Result<GpuTensor> {
        let gpu = &self.gpu;
        let (encoder, (seq, carry, weights, means)) = gpu.capture(|| {
            let seq = Sequence {
                history: gpu.allocate(&[steps])?,
                failed: gpu.allocate(&[1])?,
                previous: self
                    .params
                    .iter()
                    .map(|p| gpu.allocate(p.shape()))
                    .collect::<Result<_>>()?,
            };
            let weights = snapshot(gpu, &self.params)?;
            let means = snapshot(gpu, &self.average)?;
            let mut carry = None;
            for t in 0..steps {
                let (loss, h, grads) = step(t, carry.as_ref().or(state.as_ref()), Pass::Train)?;
                self.update(&seq, t, Pass::Train, &loss, &grads)?;
                if t + 1 < steps {
                    let (probe, _, grads) = step(t, Some(&h), Pass::Probe)?;
                    self.update(&seq, t, Pass::Probe, &probe, &grads)?;
                }
                carry = Some(h);
            }
            Ok((seq, carry, weights, means))
        })?;
        gpu.submit(encoder);
        let flag = seq.failed.to_cpu().and_then(|v| v.item());
        if !matches!(flag, Ok(0.)) {
            gpu.record(|enc| {
                for (dst, src) in self
                    .params
                    .iter()
                    .chain(&self.average)
                    .zip(weights.iter().chain(&means))
                {
                    dst.copy_from(enc, &src.buffer);
                }
                Ok(())
            })?;
            flag?;
            return Err(invalid("nonfinite FPTT loss, gradient or update"));
        }
        *state = carry;
        Ok(seq.history)
    }

    fn update(
        &self,
        seq: &Sequence,
        t: usize,
        pass: Pass,
        loss: &GpuTensor,
        grads: &[Option<GpuTensor>],
    ) -> Result<()> {
        let gpu = &self.gpu;
        if loss.numel() != 1
            || grads.len() != self.params.len()
            || grads.iter().all(Option::is_none)
        {
            return Err(invalid("FPTT needs a scalar loss and connected gradients"));
        }
        for v in std::iter::once(loss).chain(grads.iter().flatten()) {
            gpu.check(v)?;
            if v.tokens.is_some()
                || self
                    .params
                    .iter()
                    .chain(&self.average)
                    .any(|p| p.buffer == v.buffer)
            {
                return Err(invalid(
                    "FPTT inputs must not alias mutable weights or averages",
                ));
            }
        }
        gpu.record(|enc| {
            if pass == Pass::Train {
                enc.copy_buffer_to_buffer(&loss.buffer, 0, &seq.history.buffer, t as u64 * 4, 4);
            }
            for (i, (p, g)) in self.params.iter().zip(grads).enumerate() {
                if g.as_ref().is_some_and(|x| x.shape() != p.shape()) {
                    return Err(invalid("FPTT gradient shape mismatch"));
                }
                let count = p.numel() as u32;
                let n = count.div_ceil(256);
                gpu.dispatch(
                    enc,
                    &gpu.0.fptt,
                    &[
                        count,
                        self.alpha.to_bits(),
                        self.lr.to_bits(),
                        (pass == Pass::Probe) as u32,
                        g.is_some() as u32,
                    ],
                    &[
                        &p.buffer,
                        &self.average[i].buffer,
                        &seq.previous[i].buffer,
                        g.as_ref().map_or(&gpu.0.dummy, |v| &v.buffer),
                        &loss.buffer,
                        &seq.failed.buffer,
                    ],
                    [n.min(65535), n.div_ceil(65535)],
                )?;
            }
            Ok(())
        })
    }
}

/// FPTT adapter for an automatically differentiated ForwardGraph.
#[derive(Debug)]
pub struct GraphFptt<'a, 'm> {
    model: &'a mut Accelerated<'m>,
    online: GpuFptt,
}

impl<'m> Accelerated<'m> {
    fn fptt_params(&self) -> Result<Vec<GpuTensor>> {
        let Plan::Graph(layers, _) = &self.plan else {
            return Err(invalid("FPTT needs an accelerated forward graph"));
        };
        training::first_trainable(layers, &self.params)?
            .ok_or_else(|| invalid("no trainable parameters"))?;
        if layers.iter().any(|k| {
            matches!(
                k,
                Kernel::BatchNorm(_)
                    | Kernel::TemporalNorm(_)
                    | Kernel::RRelu(_)
                    | Kernel::Dropout(_)
            ) || matches!(k, Kernel::Coding(c) if c.stochastic())
        }) {
            return Err(invalid(
                "use explicit state for stochastic layers or running statistics in FPTT",
            ));
        }
        Ok(layers
            .iter()
            .flat_map(Kernel::parameters)
            .zip(self.params.iter().flatten())
            .filter(|(_, p)| p.requires_grad())
            .map(|(w, _)| w.clone())
            .collect())
    }

    pub fn fptt(&mut self, alpha: f32, lr: f32) -> Result<GraphFptt<'_, 'm>> {
        let online = GpuFptt::new(&self.fptt_params()?, alpha, lr)?;
        Ok(GraphFptt {
            model: self,
            online,
        })
    }
}

impl GraphFptt<'_, '_> {
    pub fn running_average(&self) -> &[GpuTensor] {
        self.online.running_average()
    }

    pub fn train(&mut self, batches: &[(&GpuTensor, Target<'_>)]) -> Result<GpuTensor> {
        let current = self.model.fptt_params()?;
        if current.len() != self.online.params.len()
            || current
                .iter()
                .zip(&self.online.params)
                .any(|(a, b)| a.buffer != b.buffer)
        {
            return Err(invalid("FPTT trainable parameters changed"));
        }
        let Plan::Graph(layers, route) = &self.model.plan else {
            unreachable!()
        };
        let opt = mlp::Update::sgd(self.online.lr)?;
        self.online.train(batches.len(), &mut None, |t, _, _| {
            let (input, target) = batches[t];
            self.model.gpu.check(input)?;
            let mut next = layers.clone();
            training::capture_layers(&mut next);
            let mut labels = cache::Labels::direct(target);
            let mut grads = vec![];
            let loss = route.train(
                &mut next,
                &self.model.params,
                input,
                &mut labels,
                opt,
                Some(&mut grads),
            )?;
            Ok((loss, (), grads))
        })
    }
}
