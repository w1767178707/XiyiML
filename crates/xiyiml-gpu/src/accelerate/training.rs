use super::*;
use mlp::Update;
use std::collections::HashSet;
use xiyiml::DType;

impl GpuTensor {
    pub(super) fn loss_seed(&self, target: &mut cache::Labels) -> Result<(Self, Self)> {
        let gpu = &self.gpu;
        let classes = target.classes;
        // Only the reduction kernel needs a matrix. Preserve all output axes
        // for target validation, cached batches and the layer's pullback.
        let [batch, features, stride] = if classes {
            let axis = usize::from(self.shape.len() > 1);
            let width = *self
                .shape
                .get(axis)
                .ok_or_else(|| invalid("cross entropy needs a class axis"))?;
            [
                self.numel() / width,
                width,
                self.shape[axis + 1..].iter().product(),
            ]
        } else {
            let batch = self.shape().first().copied().unwrap_or(1);
            [batch, self.numel() / batch, 1]
        };
        let labels = target.bind(gpu, batch, features, self.shape())?;
        let (loss, grad, objective) = self
            .reshape(&[batch, features])?
            .prepare_objective(labels, classes, stride)?;
        gpu.record(|enc| {
            enc.compute(&objective);
            Ok((loss, grad.reshape(self.shape())?))
        })
    }

    // A single row updates a whole tensor. Multiple rows reduce the bias gradient.
    pub(crate) fn sgd(&self, grad: &Self, lr: f32) -> Result<()> {
        let cols = self.numel() as u32;
        let rows = grad.numel() as u32 / cols;
        if rows == 0 || grad.numel() != self.numel() * rows as usize {
            return Err(Error::InvalidShape("SGD gradient shape mismatch".into()));
        }
        let groups = cols.div_ceil(128);
        self.gpu.record(|enc| {
            self.gpu.dispatch(
                enc,
                &self.gpu.0.bias,
                &[rows, cols, lr.to_bits(), 0],
                &[&grad.buffer, &self.buffer],
                [groups.min(65535), groups.div_ceil(65535)],
            )
        })
    }

    pub(crate) fn spike_layout(&self, mode: StepMode, to_time_major: bool) -> Result<Self> {
        let rank = self.shape.len();
        if rank < 2 && mode != StepMode::Single {
            return Err(Error::InvalidShape(
                "spiking layer needs time and batch axes".into(),
            ));
        }
        match mode {
            StepMode::BatchFirst => self.transpose(0, 1),
            StepMode::TimeLast if to_time_major => self.permute(
                &std::iter::once(rank - 1)
                    .chain(0..rank - 1)
                    .collect::<Vec<_>>(),
            ),
            StepMode::TimeLast => self.permute(&(1..rank).chain([0]).collect::<Vec<_>>()),
            StepMode::TimeMajor => Ok(self.clone()),
            StepMode::Single if to_time_major => self.as_single_frame(),
            StepMode::Single if self.shape.first() == Some(&1) => self.reshape(&self.shape[1..]),
            StepMode::Single => Err(invalid("single-step output requires exactly one time step")),
        }
    }
}

pub(super) struct LayerStep<'a> {
    pub opt: Option<Update<'a>>,
    pub accumulated: Option<&'a mut Vec<Option<GpuTensor>>>,
}

impl LayerStep<'_> {
    pub(super) fn apply(&mut self, i: usize, weight: &GpuTensor, grad: &GpuTensor) -> Result<()> {
        let Some(slots) = self.accumulated.as_mut() else {
            let Some(Update::Sgd(lr)) = self.opt else {
                return Err(invalid("missing gradient slot"));
            };
            return weight.sgd(grad, lr);
        };
        let g = if grad.shape() == weight.shape() {
            grad.clone()
        } else {
            let width = weight.numel();
            grad.reshape(&[grad.numel() / width, width])?
                .sum_dim(0, false)?
                .reshape(weight.shape())?
        };
        slots[i] = Some(match slots[i].take() {
            Some(prev) => prev.add(&g)?,
            None => g,
        });
        Ok(())
    }
}

impl Kernel<'_> {
    pub(super) fn commit(
        &self,
        layer: usize,
        grads: &[Option<GpuTensor>],
        opt: Update<'_>,
    ) -> Result<()> {
        for (i, (p, grad)) in self.parameters().into_iter().zip(grads).enumerate() {
            if let Some(g) = grad {
                match opt {
                    Update::Sgd(lr) => p.sgd(g, lr)?,
                    Update::Adam(state) => {
                        let op = state.dispatch(layer, i, p, g)?;
                        p.gpu.record(|enc| {
                            op.encode(enc);
                            Ok(())
                        })?;
                    }
                }
            }
        }
        Ok(())
    }
    pub(super) fn parameters(&self) -> Vec<&GpuTensor> {
        match self {
            Self::Parameter { value: w, .. } => vec![w],
            Self::Registered(op) => op.params.iter().collect(),
            Self::PRelu(weight) => vec![weight],
            Self::Dynamics(layer, ..) => layer.gains.iter().collect(),
            Self::Cable(layer, ..) => layer.parameters(),
            Self::Embedding(table) => vec![&table.weight],
            Self::Linear(w, b, _) | Self::Bilinear(w, b) => std::iter::once(w).chain(b).collect(),
            Self::Conv(c, _) => std::iter::once(&c.layer.weight)
                .chain(&c.layer.bias)
                .collect(),
            Self::Spikes(n, ..) => n.w().into_iter().collect(),
            Self::Srm(n, ..) => n.kernels().iter().collect(),
            Self::Temporal(layer) => layer.parameters().iter().collect(),
            Self::Standardized(layer) => layer.parameters(),
            Self::Coding(layer) => layer.parameters(),
            Self::TimeGate(layer) => vec![&layer.down, &layer.up],
            Self::Recurrent(layer) => layer.op.parameters().iter().collect(),
            Self::Mamba3(layer) => layer.op.parameters().iter().collect(),
            Self::Norm(_, w, b, ..) => w.iter().chain(b).collect(),
            Self::ChannelNorm(layer) => layer.params.iter().collect(),
            Self::BatchNorm(layer) => layer.params.iter().collect(),
            Self::TemporalNorm(layer) => layer.params.iter().collect(),
            _ => Vec::new(),
        }
    }

    pub(super) fn reverse(
        &mut self,
        x: &GpuTensor,
        y: &GpuTensor,
        mut grad: GpuTensor,
        params: &[Tensor],
        mut step: LayerStep<'_>,
        need_input: bool,
    ) -> Result<Option<GpuTensor>> {
        let train = |i: usize| params.get(i).is_some_and(Tensor::requires_grad);
        if matches!(self, Self::Linear(_, _, true) | Self::Conv(_, true)) {
            grad = y.activation_vjp(Activation::Relu, &grad)?;
        }
        let gpu = &x.gpu;
        let dx = match self {
            Self::Parameter { value: w, .. } => {
                if train(0) {
                    step.apply(0, w, &grad)?;
                }
                return Ok(None);
            }
            Self::Registered(op) => {
                let (dx, grads) = op.backward(x, y, &grad)?;
                for (i, (p, g)) in op.params.iter().zip(grads).enumerate() {
                    if train(i) {
                        step.apply(i, p, &g)?;
                    }
                }
                dx
            }
            Self::Embedding(table) => {
                if need_input {
                    return Err(invalid("embedding indices cannot require gradients"));
                }
                if train(0) {
                    step.apply(0, &table.weight, &table.weight_grad(x, &grad)?)?;
                }
                return Ok(None);
            }
            Self::Bilinear(weight, bias) => {
                return bilinear::reverse(
                    x,
                    weight,
                    bias.as_ref(),
                    &grad,
                    params,
                    step,
                    need_input,
                );
            }
            Self::Linear(weight, bias, _) => {
                let [out, input] = weight.matrix()?;
                let rows = x.numel() / input;
                let dy = grad.reshape(&[rows, out])?;
                let features = x.reshape(&[rows, input])?;
                let dx = need_input
                    .then(|| dy.matmul(weight)?.reshape(x.shape()))
                    .transpose()?;
                if train(0) && step.accumulated.is_some() {
                    step.apply(0, weight, &dy.matrix_product(&features, true, false)?)?;
                } else if train(0)
                    && let Some(Update::Sgd(lr)) = step.opt
                {
                    let update = gpu.product(&dy, &features, weight, Product::WeightStep(lr))?;
                    gpu.record(|enc| {
                        update.encode(enc);
                        Ok(())
                    })?;
                }
                if train(1)
                    && let Some(b) = bias
                {
                    if let Some(rounding) = gpu.rounded_operands() {
                        let db = dy
                            .round_precision(rounding)?
                            .sum_dim(0, false)?
                            .round_precision(rounding)?;
                        step.apply(1, b, &db)?;
                    } else {
                        step.apply(1, b, &dy)?;
                    }
                }
                return Ok(dx);
            }
            Self::Conv(c, _) => {
                let (dx, dw, db) = c.backward_selected(x, &grad, need_input, train(0), train(1))?;
                if let Some(dw) = dw {
                    step.apply(0, &c.layer.weight, &dw)?;
                }
                if let (Some(b), Some(db)) = (&c.layer.bias, db) {
                    step.apply(1, b, &db)?;
                }
                return Ok(dx);
            }
            Self::Pool(k, s, p, None) => gpu.max_pool2d_backward(x, *k, *s, *p, &grad)?,
            Self::Pool(k, s, p, Some(include)) => {
                gpu.avg_pool2d_backward(x, *k, *s, *p, *include, &grad)?
            }
            Self::Adaptive(size, true) => gpu.adaptive_max_pool2d_backward(x, *size, &grad)?,
            Self::Adaptive(size, false) => gpu.adaptive_avg_pool2d_backward(x, *size, &grad)?,
            Self::PoolNd(op) => op.run(gpu, x, Some(&grad))?,
            Self::ChannelNorm(layer) => {
                return layer.reverse(x, &grad, params, &mut step, need_input);
            }
            Self::BatchNorm(layer) => {
                return layer.reverse(x, &grad, params, &mut step, need_input);
            }
            Self::TemporalNorm(layer) => {
                return layer.reverse(x, &grad, params, &mut step, need_input);
            }
            Self::Act(op) => x.activation_vjp(*op, &grad)?,
            Self::Glu(axis) => x.glu_vjp(*axis, &grad)?,
            Self::Resample(l) => {
                x.interpolate_vjp(&l.output_size, l.mode, l.align_corners, &grad)?
            }
            Self::Softmin(axis) => y.softmin_vjp(*axis, &grad)?,
            Self::LocalNorm(layer) => x.local_response_norm_vjp(layer, y, &grad)?,
            Self::PRelu(weight) => {
                let dx = need_input
                    .then(|| x.prelu_input(weight, Some(&grad)))
                    .transpose()?;
                if train(0) {
                    step.apply(0, weight, &x.prelu_slope(weight, &grad)?)?;
                }
                return Ok(dx);
            }
            Self::RRelu(layer) => layer.backward(x, &grad)?,
            Self::Dropout(d) => d.run(&grad, true)?,
            Self::Softmax2d => y.softmax_vjp(x.shape.len() - 3, &grad)?,
            Self::Softmax(axis, log) => {
                let d = if *axis < 0 {
                    (*axis + x.shape.len() as isize) as usize
                } else {
                    *axis as usize
                };
                if *log {
                    y.log_softmax_vjp(d, &grad)?
                } else {
                    y.softmax_vjp(d, &grad)?
                }
            }
            Self::Flatten(_) => grad.reshape(x.shape())?,
            Self::Rearrange(op) => op.reverse(x, &grad)?,
            Self::Norm(shape, weight, bias, eps, rms) => {
                let width = shape.iter().product::<usize>();
                let dims = [x.numel() / width, width];
                let rows = x.reshape(&dims)?;
                let (unit, variance) = if *rms {
                    (
                        x.rms_norm(shape, None, *eps)?,
                        rows.square()?.mean_dim(1, true)?,
                    )
                } else {
                    (
                        x.layer_norm(shape, None, None, *eps)?,
                        rows.var_dim(1, 0, true)?,
                    )
                };
                let g = match weight {
                    Some(w) => grad.mul(w)?,
                    None => grad.clone(),
                }
                .reshape(&dims)?;
                let z = unit.reshape(&dims)?;
                let projection = z.mul(&g)?.mean_dim(1, true)?;
                let mut residual = g.sub(&z.mul(&projection)?)?;
                if !*rms {
                    residual = residual.sub(&g.mean_dim(1, true)?)?;
                }
                let result = residual
                    .mul(&variance.affine(1., *eps)?.rsqrt()?)?
                    .reshape(x.shape())?;
                if train(0)
                    && let Some(w) = weight
                {
                    step.apply(0, w, &grad.mul(&unit)?)?;
                }
                if train(1)
                    && let Some(b) = bias
                {
                    step.apply(1, b, &grad)?;
                }
                result
            }
            Self::Mamba3(layer) => {
                let (dx, dw) = layer.reverse(y, &grad)?;
                for (i, (param, dw)) in layer.op.parameters().iter().zip(&dw).enumerate() {
                    if train(i) {
                        step.apply(i, param, dw)?;
                    }
                }
                dx
            }
            Self::Recurrent(layer) => {
                let (dx, dw) = layer.reverse(x, y, &grad)?;
                for (i, (param, dw)) in layer.op.parameters().iter().zip(&dw).enumerate() {
                    if train(i) {
                        step.apply(i, param, dw)?;
                    }
                }
                dx
            }
            Self::Standardized(layer) => {
                return layer.reverse(x, &grad, params, &mut step, need_input);
            }
            Self::Coding(layer) => {
                return layer.reverse(x, &grad, params, &mut step, need_input);
            }
            Self::TimeGate(layer) => {
                return layer.reverse(x, &grad, params, &mut step, need_input);
            }
            Self::Temporal(layer) => {
                let vjp = layer.reverse(x, y, &grad)?;
                for (i, (param, dw)) in layer
                    .parameters()
                    .iter()
                    .zip(&vjp.grad_parameters)
                    .enumerate()
                {
                    if train(i) {
                        step.apply(i, param, dw)?;
                    }
                }
                vjp.grad_input
            }
            Self::Srm(n, mode, rate) => {
                let seq = x.spike_layout(*mode, true)?;
                let vjp = if *rate {
                    n.spike_rate_vjp(&seq, None, &grad, None)?
                } else {
                    n.spikes_vjp(&seq, None, &grad.spike_layout(*mode, true)?, None)?
                };
                for (i, (param, dw)) in n.kernels().iter().zip(&vjp.grad_kernels).enumerate() {
                    if train(i) {
                        step.apply(i, param, dw)?;
                    }
                }
                vjp.grad_input.spike_layout(*mode, false)?
            }
            Self::Cable(layer, mode, rate) => {
                let (dx, gradients) = layer.backward(y, &grad, *mode, *rate)?;
                for (i, (weight, g)) in layer.parameters().into_iter().zip(&gradients).enumerate() {
                    if train(i) {
                        step.apply(i, weight, g)?;
                    }
                }
                dx.spike_layout(*mode, false)?
            }
            Self::Dynamics(n, mode, rate) => {
                let (dx, dg) = n.backward(y, &grad, *mode, *rate)?;
                if train(0)
                    && let (Some(weight), Some(g)) = (&n.gains, dg)
                {
                    step.apply(0, weight, &g)?;
                }
                dx
            }
            Self::Spikes(n, mode, rate) => {
                let sgd = match step.opt {
                    Some(Update::Sgd(lr)) if train(0) && step.accumulated.is_none() => Some(lr),
                    _ => None,
                };
                let (dx, dw) = n.layer_vjp(x, &grad, *mode, *rate, sgd)?;
                if train(0)
                    && let (Some(w), Some(dw)) = (n.w(), dw)
                {
                    step.apply(0, w, &dw)?;
                }
                dx
            }
            Self::Cpu(_) | Self::Identity => {
                return Err(invalid("training requires device kernels for every layer"));
            }
        };
        Ok(Some(dx))
    }
}

pub(super) fn capture_layers(ops: &mut [Kernel<'_>]) {
    for kernel in ops.iter_mut() {
        if let Kernel::Recurrent(layer) = kernel {
            layer.capture(true);
        } else if let Kernel::Mamba3(layer) = kernel {
            layer.capture();
        } else if let Kernel::RRelu(layer) = kernel {
            layer.capture = true;
        } else if let Kernel::Dynamics(layer, ..) = kernel {
            layer.capture();
        } else if let Kernel::Cable(layer, ..) = kernel {
            layer.capture();
        }
    }
}

pub(super) fn first_trainable(
    ops: &[Kernel<'_>],
    parameters: &[Vec<Tensor>],
) -> Result<Option<usize>> {
    if ops.len() != parameters.len() {
        return Err(invalid(
            "GPU operations and parameter groups differ in length",
        ));
    }
    let mut seen = HashSet::new();
    for (k, host) in ops.iter().zip(parameters) {
        let device = k.parameters();
        if matches!(k, Kernel::Cpu(_)) || host.len() != device.len() {
            return Err(invalid(
                "hybrid or unsupported models cannot train on the GPU",
            ));
        }
        for (p, d) in host.iter().zip(device) {
            if p.dtype() != DType::F32
                || p.shape() != d.shape()
                || !p.is_leaf()
                || !seen.insert(p.storage_id())
            {
                return Err(invalid(
                    "GPU training requires independent, matching F32 leaf parameters",
                ));
            }
        }
    }
    Ok(parameters
        .iter()
        .position(|layer| layer.iter().any(Tensor::requires_grad)))
}

impl Accelerated<'_> {
    pub fn supports_training(&self) -> bool {
        match &self.plan {
            Plan::Mlp { layers, .. } => layers
                .iter()
                .any(|l| l.parameters().iter().any(Tensor::requires_grad)),
            Plan::Chain(ops) | Plan::Graph(ops, _) => {
                matches!(first_trainable(ops, &self.params), Ok(Some(_)))
                    && !matches!(&self.plan, Plan::Graph(_, graph) if !graph.trainable(&self.params))
            }
        }
    }
    /// Mean cross entropy and one SGD step on the model snapshot.
    pub fn train_batch(&mut self, x: &Tensor, labels: &[usize], lr: f32) -> Result<f64> {
        if let Plan::Mlp { model, layers } = &mut self.plan
            && x.ndim() == 2
        {
            model.sync_flags(layers);
            return model.train_batch(x, labels, lr);
        }
        let gpu = self.gpu.clone();
        let batch = self.upload_input(x)?;
        gpu.compute_host(|| self.step(&batch, Target::Classes(labels), lr))?
            .item()
    }

    /// Submit a complete SGD step. A validation error discards the entire command encoder.
    pub fn step(&mut self, input: &GpuTensor, target: Target<'_>, lr: f32) -> Result<GpuTensor> {
        self.step_with(input, target, Update::sgd(lr)?)
    }

    /// Repeat SGD on the same batch. Returns one pre-update loss per step on device.
    pub fn step_many(
        &mut self,
        input: &GpuTensor,
        target: Target<'_>,
        lr: f32,
        count: usize,
    ) -> Result<GpuTensor> {
        self.repeat_updates(input, target, Update::sgd(lr)?, count)
    }

    pub(super) fn repeat_updates(
        &mut self,
        input: &GpuTensor,
        target: Target<'_>,
        opt: Update<'_>,
        count: usize,
    ) -> Result<GpuTensor> {
        self.gpu.bytes(&[count])?;
        if let Plan::Mlp { model, layers } = &mut self.plan
            && input.shape.len() == 2
        {
            model.sync_flags(layers);
            return model.repeat_updates(input, target, opt, count);
        }
        self.with_training_plan(
            input,
            !matches!(target, Target::Mse(_)),
            opt,
            Some(target),
            |p| p.repeat(input, target, opt, count),
        )
    }

    pub(super) fn step_with(
        &mut self,
        input: &GpuTensor,
        target: Target<'_>,
        opt: Update<'_>,
    ) -> Result<GpuTensor> {
        if let Plan::Mlp { model, layers } = &mut self.plan
            && input.shape.len() == 2
        {
            model.sync_flags(layers);
            return model.step_with(input, target, opt);
        }
        self.with_training_plan(
            input,
            !matches!(target, Target::Mse(_)),
            opt,
            Some(target),
            |plan| plan.run(input, Some((target, opt))),
        )
    }

    // The dataset may fill the private input and target buffers directly inside the same pass.
    pub(crate) fn bind_batch(
        &mut self,
        input: &GpuTensor,
        classes: bool,
        opt: Update<'_>,
        gather: impl FnOnce(&GpuTensor, &GpuTensor, [usize; 2]) -> Result<Dispatch>,
    ) -> Result<(Program, GpuTensor)> {
        if let Plan::Mlp { model, layers } = &mut self.plan
            && input.shape.len() == 2
        {
            model.sync_flags(layers);
            return model.bind_batch(input, classes, opt, gather);
        }
        self.with_training_plan(input, classes, opt, None, |plan| plan.bind_batch(gather))
    }

    fn with_training_plan<R>(
        &mut self,
        input: &GpuTensor,
        classes: bool,
        opt: Update<'_>,
        resident: Option<Target<'_>>,
        run: impl FnOnce(&cache::Execution) -> Result<R>,
    ) -> Result<R> {
        self.gpu.check(input)?;
        let (ops, routing) = match &mut self.plan {
            // The dedicated MLP plan is matrix-only. Retain every output
            // axis for higher-rank linear stacks via the existing graph VJP.
            Plan::Mlp { .. } => {
                return self.with_routing(|route, ops, params| {
                    let key = cache::UpdateKey {
                        optimizer: opt.key(),
                        classes,
                        trainable: params.iter().flatten().map(Tensor::requires_grad).collect(),
                    };
                    let plan = self.cache.get(
                        input,
                        Some(key),
                        resident.is_some(),
                        resident,
                        |x, target| route.train(&mut ops.to_vec(), params, x, target, opt, None),
                    )?;
                    run(&plan)
                });
            }
            Plan::Chain(ops) => (ops, None),
            Plan::Graph(ops, route) => (ops, Some(route)),
        };
        let first = first_trainable(ops, &self.params)?
            .ok_or_else(|| invalid("no trainable parameters"))?;
        let key = cache::UpdateKey {
            optimizer: opt.key(),
            classes,
            trainable: self
                .params
                .iter()
                .flatten()
                .map(Tensor::requires_grad)
                .collect(),
        };
        let plan = self.cache.get(
            input,
            Some(key),
            resident.is_some(),
            resident,
            |input, target| {
                let mut next = ops.clone();
                capture_layers(&mut next);
                if let Some(route) = routing {
                    return route.train(&mut next, &self.params, input, target, opt, None);
                }
                let mut tape = Vec::with_capacity(next.len() + 1);
                tape.push(input.clone());
                for k in next.iter() {
                    tape.push(k.run(tape.last().unwrap())?);
                }
                let (loss, mut grad) = tape.last().unwrap().loss_seed(target)?;
                for i in (first..next.len()).rev() {
                    let mut pending =
                        matches!(opt, Update::Adam(_)).then(|| vec![None; self.params[i].len()]);
                    let dx = next[i].reverse(
                        &tape[i],
                        &tape[i + 1],
                        grad,
                        &self.params[i],
                        LayerStep {
                            opt: Some(opt),
                            accumulated: pending.as_mut(),
                        },
                        i != first,
                    )?;
                    if let Some(grads) = pending {
                        next[i].commit(i, &grads, opt)?;
                    }
                    match dx {
                        Some(dx) => grad = dx,
                        None => break,
                    }
                }
                Ok(loss)
            },
        )?;
        run(&plan)
    }

    pub(super) fn sync_random_sources(&self) -> Result<()> {
        let ops = match &self.plan {
            Plan::Mlp { .. } => return Ok(()),
            Plan::Chain(ops) | Plan::Graph(ops, _) => ops,
        };
        for op in ops {
            if let Kernel::PoolNd(layer) = op {
                layer.sync_rng(&self.gpu)?;
            } else if let Kernel::RRelu(layer) = op {
                layer.sync_rng(&self.gpu)?;
            } else if let Kernel::Dropout(layer) = op {
                layer.sync_rng(&self.gpu)?;
            } else if let Kernel::Coding(layer) = op {
                layer.sync_rng(&self.gpu)?;
            } else if let Kernel::Recurrent(layer) = op {
                layer.op.sync_rng(layer.source)?;
            }
        }
        Ok(())
    }

    /// Copy validated parameters, running statistics and fractional pooling RNGs back to the model.
    pub fn sync_to_cpu(&self) -> Result<()> {
        let ops = match &self.plan {
            Plan::Mlp { model, layers } => return model.copy_to(layers),
            Plan::Chain(ops) | Plan::Graph(ops, _) => ops,
        };
        first_trainable(ops, &self.params)?;
        let mut src = ops.iter().flat_map(Kernel::parameters).collect::<Vec<_>>();
        let mut dst = self.params.iter().flatten().collect::<Vec<_>>();
        for op in ops {
            let running = match op {
                Kernel::ChannelNorm(layer) => &layer.running,
                Kernel::BatchNorm(layer) => &layer.running,
                Kernel::TemporalNorm(layer) => &layer.running,
                _ => continue,
            };
            for (host, device) in running {
                dst.push(host);
                src.push(device);
            }
        }
        let mut copies = self.gpu.download(&src)?;
        for (target, copy) in dst.iter().zip(&mut copies) {
            if !copy.cpu_read(|x| x.iter().all(|v| v.is_finite()), |_| false)? {
                return Err(invalid("nonfinite GPU parameters, CPU model unchanged"));
            }
            if target.dtype() == DType::I64 {
                *copy = batch_norm::decode_count(copy)?;
            }
        }
        self.sync_random_sources()?;
        for (dst, src) in dst.into_iter().zip(&copies) {
            dst.assign_tensor(src)?;
        }
        Ok(())
    }
}

#[test]
fn training_requires_one_parameter_group_per_operation() {
    assert!(first_trainable(&[Kernel::Identity], &[]).is_err());
    assert!(first_trainable(&[], &[Vec::new()]).is_err());
    assert!(matches!(
        first_trainable(&[Kernel::Identity], &[Vec::new()]),
        Ok(None)
    ));
}
