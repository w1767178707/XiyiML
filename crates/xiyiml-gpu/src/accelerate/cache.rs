use super::*;
use std::cell::RefCell;

#[derive(Debug, Default)]
pub(super) struct Cache {
    pub(super) host: readback::HostCache<GpuTensor>,
    pub(super) labels: readback::HostCache<GpuTensor>,
    inference: RefCell<Vec<Arc<Execution>>>,
    training: RefCell<Vec<Arc<Execution>>>,
}

#[derive(Debug, PartialEq)]
pub(super) struct UpdateKey {
    pub optimizer: u32,
    pub classes: bool,
    pub trainable: Vec<bool>,
}

#[derive(Debug)]
pub(super) struct Labels<'a> {
    target: Option<Target<'a>>,
    pub classes: bool,
    storage: Option<(GpuTensor, usize, usize)>,
}

impl<'a> Labels<'a> {
    pub(super) fn direct(target: Target<'a>) -> Self {
        Self {
            target: Some(target),
            classes: !matches!(target, Target::Mse(_)),
            storage: None,
        }
    }
    pub fn bind(
        &mut self,
        gpu: &Gpu,
        batch: usize,
        width: usize,
        output: &[usize],
    ) -> Result<&Buffer> {
        let tensor = if let Some(target) = self.target {
            let (buffer, classes) = target.prepare_for(gpu, batch, width, output)?;
            let shape = if classes {
                vec![batch]
            } else {
                output.to_vec()
            };
            GpuTensor {
                gpu: gpu.clone(),
                shape,
                buffer: buffer.into(),
                tokens: None,
            }
        } else if self.classes {
            gpu.allocate(&[batch])?
        } else {
            gpu.allocate(output)?
        };
        Ok(&self.storage.insert((tensor, batch, width)).0.buffer)
    }
}

#[derive(Debug)]
pub(super) struct Execution {
    lease: storage::OutputLease,
    key: Option<UpdateKey>,
    input: GpuTensor,
    direct: bool,
    labels: Option<(GpuTensor, usize, usize)>,
    output: GpuTensor,
    commands: Program,
}

impl Cache {
    pub(super) fn clear_training(&mut self) {
        self.training.get_mut().clear();
    }

    pub(super) fn get(
        &self,
        input: &GpuTensor,
        key: Option<UpdateKey>,
        direct: bool,
        target: Option<Target<'_>>,
        build: impl FnOnce(&GpuTensor, &mut Labels<'_>) -> Result<GpuTensor>,
    ) -> Result<Arc<Execution>> {
        let mut entries = if key.is_some() {
            self.training.borrow_mut()
        } else {
            self.inference.borrow_mut()
        };
        // In `y = model.forward(x)?` the previous y is live during the call.
        // Look for a released slot before replacing either of the two plans.
        let existing = entries.iter().position(|p| {
            p.input.shape == input.shape
                && p.key == key
                && p.lease.available()
                && match (p.input.tokens, input.tokens) {
                    (Some(a), Some(b)) => a.accepts(b),
                    (None, None) => true,
                    _ => false,
                }
        });
        if let Some(i) = existing {
            let p = &entries[i];
            if !p.direct
                || (direct
                    && input.buffer == p.input.buffer
                    && match (&p.labels, target) {
                        (None, None) => true,
                        (Some((t, rows, cols)), Some(y)) if !matches!(y, Target::Classes(_)) => {
                            y.prepare_for(&input.gpu, *rows, *cols, t.shape())?.0 == t.buffer
                        }
                        _ => false,
                    })
            {
                entries.swap(0, i);
                return Ok(entries[0].clone());
            }
        }
        // A changing batch switches once to private staging. A gather must never
        // write into read-only storage owned by a previous caller.
        let direct = direct && existing.is_none() && !matches!(target, Some(Target::Classes(_)));
        let gpu = &input.gpu;
        let bound = if direct {
            input.clone()
        } else {
            let mut x = gpu.allocate(input.shape())?;
            x.tokens = input.tokens;
            x
        };
        let mut labels = Labels {
            target: if direct { target } else { None },
            classes: key.as_ref().is_some_and(|k| k.classes),
            storage: None,
        };
        let (commands, output) = gpu.trace(|| build(&bound, &mut labels))?;
        if let Some(i) = existing {
            entries.remove(i);
        }
        let plan = Arc::new(Execution {
            lease: storage::OutputLease::default(),
            key,
            direct,
            input: bound,
            labels: labels.storage,
            output,
            commands,
        });
        // A view must alias the caller's input even when the next call uses
        // a different buffer. Never switch such a graph to private staging.
        if plan.key.is_some() || plan.output.buffer != plan.input.buffer {
            entries.truncate(1);
            entries.insert(0, plan.clone());
        }
        Ok(plan)
    }
}

impl Execution {
    pub(super) fn bind_batch(
        &self,
        gather: impl FnOnce(&GpuTensor, &GpuTensor, [usize; 2]) -> Result<Dispatch>,
    ) -> Result<(Program, GpuTensor)> {
        let (target, rows, cols) = self
            .labels
            .as_ref()
            .ok_or_else(|| invalid("training objective missing"))?;
        let op = gather(&self.input, target, [*rows, *cols])?;
        self.input.gpu.trace(|| {
            self.input.gpu.record(|enc| {
                op.encode(enc);
                self.commands.encode(enc);
                Ok(self.output.clone())
            })
        })
    }

    pub(super) fn repeat(
        &self,
        input: &GpuTensor,
        target: Target<'_>,
        opt: mlp::Update<'_>,
        count: usize,
    ) -> Result<GpuTensor> {
        let (dst, rows, cols) = self
            .labels
            .as_ref()
            .ok_or_else(|| invalid("training objective missing"))?;
        let (src, _) = target.prepare_for(&input.gpu, *rows, *cols, dst.shape())?;
        self.output.collect_losses(
            opt,
            count,
            |enc| {
                if !self.direct {
                    self.input.copy_from(enc, &input.buffer);
                    dst.copy_from(enc, &src);
                }
            },
            |enc| self.commands.encode(enc),
        )
    }

    pub(super) fn run(
        &self,
        input: &GpuTensor,
        target: Option<(Target<'_>, mlp::Update<'_>)>,
    ) -> Result<GpuTensor> {
        let gpu = &input.gpu;
        let labels = match (&self.labels, target) {
            (Some((dst, rows, cols)), Some((target, opt))) => {
                let (src, classes) = target.prepare_for(gpu, *rows, *cols, dst.shape())?;
                if classes != self.key.as_ref().is_some_and(|k| k.classes) {
                    return Err(invalid("GPU objective changed"));
                }
                Some((src, dst, opt, opt.schedule(gpu, 1)?))
            }
            (None, None) => None,
            _ => return Err(invalid("GPU target mismatch")),
        };
        let result = if labels.is_none() {
            self.lease.export(&self.output)
        } else {
            gpu.allocate(self.output.shape())?
        };
        if self.direct && labels.is_none() {
            gpu.play(&self.commands, 1)?;
            return Ok(result);
        }
        gpu.record(|enc| {
            if !self.direct {
                self.input.copy_from(enc, &input.buffer);
            }
            if let Some((src, dst, opt, params)) = labels {
                opt.set_step(enc, params.as_ref(), 0);
                if !self.direct {
                    dst.copy_from(enc, &src);
                }
            }
            self.commands.encode(enc);
            if self.key.is_some() {
                result.copy_from(enc, &self.output.buffer);
            }
            Ok(result)
        })
    }
}

impl Accelerated<'_> {
    /// Record inference against an existing GPU batch, including validated token IDs.
    /// The binding never writes into the caller's tensor. Recording submits no work.
    pub fn bind_inference(&self, input: &GpuTensor) -> Result<BoundInference<'_>> {
        self.gpu.check(input)?;
        self.bind_device_input(input.clone(), false)
    }

    /// Record an inference stream with a private, replaceable F32 input slot.
    /// Use `write_input` between batches of the same shape.
    pub fn bind_host(&self, input: &Tensor) -> Result<BoundInference<'_>> {
        let mut binding = self.bind_host_slot(input)?;
        binding.write_input(input)?;
        Ok(binding)
    }

    // Callers must write the slot before the first dispatch. A stacked
    // request supplies its own first input, so no initial upload is needed.
    pub(crate) fn bind_host_slot(&self, input: &Tensor) -> Result<BoundInference<'_>> {
        if input.dtype() != xiyiml::DType::F32 {
            return Err(invalid("host inference binding requires F32 input"));
        }
        self.bind_device_input(self.gpu.allocate(input.shape_ref())?, true)
    }

    fn bind_device_input(&self, input: GpuTensor, writable: bool) -> Result<BoundInference<'_>> {
        if !self.fallback.is_empty() {
            return Err(invalid(
                "inference binding requires device kernels for every layer",
            ));
        }
        let (commands, output) = self.gpu.trace(|| self.bound_forward(&input))?;
        self.gpu.check(&output)?;
        Ok(BoundInference::from_program(
            &self.gpu, input, writable, commands, output,
        ))
    }

    pub(super) fn bound_forward(&self, input: &GpuTensor) -> Result<GpuTensor> {
        match &self.plan {
            Plan::Mlp { model, .. } => model.bound_forward(input),
            Plan::Chain(ops) => self.device_forward(ops, None, input),
            Plan::Graph(ops, route) => self.device_forward(ops, Some(route), input),
        }
    }

    /// Release all reusable bindings and scratch space without changing weights.
    pub fn clear_cache(&mut self) {
        self.cache = Cache::default();
        if let Plan::Mlp { model, .. } = &mut self.plan {
            model.clear_cache();
        }
    }

    pub(super) fn device_forward(
        &self,
        ops: &[Kernel<'_>],
        route: Option<&graph::Routing>,
        input: &GpuTensor,
    ) -> Result<GpuTensor> {
        match route {
            Some(graph) => graph.forward(ops, input),
            None => ops.iter().try_fold(input.clone(), |x, k| k.run(&x)),
        }
    }

    pub(super) fn cached_forward(
        &self,
        ops: &[Kernel<'_>],
        route: Option<&graph::Routing>,
        input: &GpuTensor,
    ) -> Result<GpuTensor> {
        // Independent captures must own every binding that they can replay later.
        let uncached = match ops {
            [] | [Kernel::Identity | Kernel::Flatten(_) | Kernel::Parameter { .. }] => true,
            [Kernel::TemporalNorm(_)] => false,
            [op] => !op.replayable_inference(),
            _ => false,
        };
        if SEGMENT.with_borrow(Option::is_some) || (route.is_none() && uncached) {
            return self.gpu.segment(|| self.device_forward(ops, route, input));
        }
        self.cache
            .get(input, None, true, None, |x, _| {
                self.device_forward(ops, route, x)
            })?
            .run(input, None)
    }

    // Immediate readback in the same command buffer never exposes an output handle.
    pub(super) fn readback_forward(&self, input: &GpuTensor) -> Result<GpuTensor> {
        self.gpu.check(input)?;
        let (ops, route) = match &self.plan {
            Plan::Mlp { .. } => return self.forward(input),
            Plan::Chain(ops) if ops.len() <= 1 => return self.device_forward(ops, None, input),
            Plan::Chain(ops) => (ops, None),
            Plan::Graph(ops, route) => (ops, Some(route)),
        };
        let plan = self.cache.get(input, None, false, None, |x, _| {
            self.device_forward(ops, route, x)
        })?;
        self.gpu.record(|enc| {
            plan.input.copy_from(enc, &input.buffer);
            plan.commands.encode(enc);
            Ok(plan.output.clone())
        })
    }
}

/// Reusable device inference for a fixed input layout. Each replay keeps the
/// intermediate buffers and final result private. Use `snapshot` to retain a
/// result across batches or `into_output` to take the final result without copying.
#[derive(Debug)]
pub struct BoundInference<'a> {
    gpu: &'a Gpu,
    input: GpuTensor,
    writable: bool,
    ahead: Option<crate::commands::ReplayAhead>,
    commands: Program,
    output: GpuTensor,
    readback: Option<Box<readback::SyncReadback>>,
    batches: readback::BatchReadback,
    classes: Option<Box<ClassReadback>>,
    ready: bool,
}

#[derive(Debug)]
struct ClassReadback {
    program: Program,
    ids: GpuTensor,
    staging: Option<Box<readback::SyncReadback>>,
}

impl<'a> BoundInference<'a> {
    pub(crate) fn from_program(
        gpu: &'a Gpu,
        input: GpuTensor,
        writable: bool,
        commands: Program,
        output: GpuTensor,
    ) -> Self {
        Self {
            gpu,
            input,
            writable,
            ahead: commands.replay_ahead(gpu),
            commands,
            output,
            readback: None,
            batches: Default::default(),
            classes: None,
            ready: false,
        }
    }

    pub(crate) fn into_program(self) -> (Program, GpuTensor) {
        (self.commands, self.output)
    }

    pub fn input_shape(&self) -> &[usize] {
        self.input.shape()
    }

    pub fn output_shape(&self) -> &[usize] {
        self.output.shape()
    }

    /// Queue one F32 upload to a slot created by `bind_host`, without a device
    /// wait, separate submission or temporary GPU tensor. Invalidates the last result.
    pub fn write_input(&mut self, input: &Tensor) -> Result<()> {
        if !self.writable {
            return Err(invalid(
                "resident inputs are read-only. Use bind_host for streaming",
            ));
        }
        self.input.write_slot(input)?;
        self.ready = false;
        Ok(())
    }

    fn batch_shape(&self, stack: &GpuTensor) -> Result<Vec<usize>> {
        self.gpu.check(stack)?;
        if !self.writable || stack.tokens.is_some() || self.output.tokens.is_some() {
            return Err(invalid(
                "use bind_host and floating point batches for streaming",
            ));
        }
        let Some((&count, shape)) = stack.shape().split_first() else {
            return Err(invalid("expected a stack of input batches"));
        };
        if shape != self.input.shape() || count == 0 {
            return Err(invalid("expected [requests, ...bound input shape]"));
        }
        let mut output = vec![count];
        output.extend_from_slice(self.output.shape());
        Ok(output)
    }

    /// Run distinct batches from a resident stack in order. The last input and
    /// output stay bound. The returned stack owns independent storage.
    pub fn forward_batches(&mut self, stack: &GpuTensor) -> Result<GpuTensor> {
        let shape = self.batch_shape(stack)?;
        let out = self.gpu.allocate(&shape)?;
        self.gpu.record(|enc| {
            self.commands.encode_batches(
                enc,
                &stack.buffer,
                &self.input,
                &self.output,
                &out.buffer,
            );
            Ok(())
        })?;
        self.ready = true;
        Ok(out)
    }

    fn check_stream(&self) -> Result<()> {
        if !self.writable || self.output.tokens.is_some() {
            return Err(invalid(
                "use bind_host with floating point batches for streaming",
            ));
        }
        Ok(())
    }

    /// One upload and one readback for same-shaped inputs. Each forward sees
    /// the original batch size, even when the model reduces over the batch.
    pub fn predict_many(&mut self, batches: &[Tensor]) -> Result<Tensor> {
        self.check_stream()?;
        let result = self
            .batches
            .predict(&self.commands, &self.input, &self.output, batches)?;
        self.ready = true;
        Ok(result)
    }

    /// Submit a group of independent requests and return a private CPU
    /// snapshot ticket. A new group may be submitted before waiting.
    pub fn predict_many_async(&mut self, batches: &[Tensor]) -> Result<GpuReadback> {
        self.check_stream()?;
        let result =
            self.gpu
                .predict_batches(&self.commands, &self.input, &self.output, batches)?;
        self.ready = true;
        Ok(result)
    }

    /// Run once on the device, without staging the input or copying the result.
    pub fn replay(&mut self) -> Result<()> {
        if SEGMENT.with_borrow(Option::is_some) {
            // A binding may be part of a larger capture, including a template.
            self.gpu.record(|enc| {
                self.commands.encode(enc);
                Ok(())
            })?;
        } else {
            self.gpu
                .play_inner(&self.commands, 1, self.ahead.as_mut())?;
        }
        self.ready = true;
        Ok(())
    }

    /// Submit one prediction and a private snapshot without waiting. The
    /// input slot may be overwritten before the snapshot is consumed.
    pub fn predict_async(&mut self) -> Result<GpuReadback> {
        let result = self.gpu.compute_host_async(|| {
            self.gpu.record(|enc| {
                self.commands.encode(enc);
                Ok(self.output.clone())
            })
        })?;
        self.ready = true;
        Ok(result)
    }

    /// Run once and read the output directly in the same submission.
    pub fn predict(&mut self) -> Result<Tensor> {
        if self.output.tokens.is_some() {
            return self.predict_async()?.wait();
        }
        if SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid("cannot predict host output during recording"));
        }
        let result = readback::predict_bound(&mut self.readback, &self.commands, &self.output);
        self.ready = result.is_ok();
        result
    }

    /// Run once and read one class ID per row. Subsequent calls reuse the argmax binding.
    pub fn classify(&mut self) -> Result<Vec<usize>> {
        if SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid("cannot classify during GPU recording"));
        }
        let plan = match &mut self.classes {
            Some(plan) => plan,
            None => {
                let (program, ids) = self.gpu.trace(|| {
                    self.gpu.record(|enc| {
                        self.commands.encode(enc);
                        Ok(())
                    })?;
                    self.gpu.index_output(&self.output, None, false)
                })?;
                self.classes.insert(Box::new(ClassReadback {
                    program,
                    ids,
                    staging: None,
                }))
            }
        };
        let result = readback::read_bound(
            &mut plan.staging,
            &plan.program,
            &plan.ids,
            readback::decode_indices,
        );
        self.ready = result.is_ok();
        result
    }

    fn require_result(&self) -> Result<()> {
        if !self.ready {
            return Err(invalid("run inference on the current input first"));
        }
        Ok(())
    }

    /// Make an independent device copy of the last result, without another forward pass.
    pub fn snapshot(&self) -> Result<GpuTensor> {
        self.require_result()?;
        let mut owned = self.gpu.allocate(self.output.shape())?;
        owned.tokens = self.output.tokens;
        self.gpu.record(|enc| {
            owned.copy_from(enc, &self.output.buffer);
            Ok(owned)
        })
    }

    /// Finish this binding and submit pending replays without copying the result
    /// or waiting for completion.
    pub fn into_output(self) -> Result<GpuTensor> {
        self.require_result()?;
        self.gpu.flush();
        Ok(self.output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires hardware Vulkan compute"]
    fn live_previous_result_allows_two_slot_replay() -> Result<()> {
        let gpu = Gpu::new()?;
        let tensor = |value| Tensor::from_f32_values(vec![value; 6], vec![1, 1, 2, 3]);
        let x = gpu.upload(&tensor(0.)?)?;
        let layer = nn::ReflectionPad2d::new([1; 4]);
        let net = gpu.accelerate(&layer)?;
        let mut output = net.forward(&x)?;
        let first = Arc::downgrade(&net.cache.inference.borrow()[0]);
        for i in 1..=6 {
            x.write_slot(&tensor(i as f32)?)?;
            let next = net.forward(&x)?;
            assert_eq!(output.to_cpu()?.data(), vec![f64::from(i - 1); 20]);
            output = next;
            let entries = net.cache.inference.borrow();
            assert_eq!(entries.len(), 2);
            assert!(entries.iter().all(|p| p.direct));
            assert!(Arc::ptr_eq(
                &first.upgrade().unwrap(),
                &entries[i as usize % 2]
            ));
        }
        assert_eq!(output.to_cpu()?.data(), vec![6.; 20]);
        Ok(())
    }
}
