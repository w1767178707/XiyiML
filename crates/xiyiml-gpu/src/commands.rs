use super::*;

// wgpu command buffers are single-use. Retain the immutable bindings instead.
#[derive(Debug)]
enum Command {
    Compute(Vec<Dispatch>),
    Copy(Buffer, u64, Buffer, u64, u64),
}

#[derive(Default, Debug)]
pub(super) struct Program(Vec<Command>);

impl Program {
    pub(super) fn encode(&self, enc: &mut CommandEncoder) {
        for cmd in &self.0 {
            match cmd {
                Command::Compute(ops) => enc.compute(ops),
                Command::Copy(src, a, dst, b, n) => enc.copy_buffer_to_buffer(src, *a, dst, *b, *n),
            }
        }
    }
}

// The pass must end before its encoder on both normal and error exits.
pub(super) struct LiveEncoder {
    pass: Option<wgpu::ComputePass<'static>>,
    encoder: wgpu::CommandEncoder,
}

pub(super) enum CommandEncoder {
    Live(Box<LiveEncoder>),
    Plan(Program),
}

impl CommandEncoder {
    pub(super) fn new(gpu: &Gpu) -> Self {
        Self::Live(Box::new(LiveEncoder {
            pass: None,
            encoder: gpu.0.device.create_command_encoder(&Default::default()),
        }))
    }
    pub(super) fn finish(self) -> wgpu::CommandBuffer {
        let Self::Live(encoder) = self else {
            unreachable!("cannot submit a template")
        };
        drop(encoder.pass);
        encoder.encoder.finish()
    }
    pub(super) fn compute<'a>(&mut self, ops: impl IntoIterator<Item = &'a Dispatch>) {
        match self {
            Self::Live(live) => {
                let pass = live.pass.get_or_insert_with(|| {
                    live.encoder
                        .begin_compute_pass(&Default::default())
                        .forget_lifetime()
                });
                for op in ops {
                    op.run(pass);
                }
            }
            Self::Plan(program) => {
                if !matches!(program.0.last(), Some(Command::Compute(_))) {
                    program.0.push(Command::Compute(Vec::new()));
                }
                let Some(Command::Compute(batch)) = program.0.last_mut() else {
                    unreachable!()
                };
                batch.extend(ops.into_iter().cloned());
            }
        }
    }
    pub(super) fn copy_buffer_to_buffer(
        &mut self,
        src: &Buffer,
        a: u64,
        dst: &Buffer,
        b: u64,
        n: u64,
    ) {
        match self {
            Self::Live(live) => {
                live.pass = None;
                live.encoder.copy_buffer_to_buffer(src, a, dst, b, n);
            }
            Self::Plan(program) => program
                .0
                .push(Command::Copy(src.clone(), a, dst.clone(), b, n)),
        }
    }
}

impl Gpu {
    /// Submit a device-only expression as one command buffer. The result stays
    /// on this GPU. Keep host reads and stateful side effects outside the closure.
    pub fn compute(&self, run: impl FnOnce() -> Result<GpuTensor>) -> Result<GpuTensor> {
        let (encoder, result) = self.capture_tensor(run)?;
        self.submit(encoder);
        Ok(result)
    }

    pub(super) fn capture_tensor(
        &self,
        run: impl FnOnce() -> Result<GpuTensor>,
    ) -> Result<(CommandEncoder, GpuTensor)> {
        let (encoder, output) = self.capture(run)?;
        self.check(&output)?;
        Ok((encoder, output))
    }

    pub(super) fn trace<T>(&self, run: impl FnOnce() -> Result<T>) -> Result<(Program, T)> {
        struct Restore(Option<(Gpu, CommandEncoder)>);
        impl Drop for Restore {
            fn drop(&mut self) {
                SEGMENT.set(self.0.take());
            }
        }
        let plan = CommandEncoder::Plan(Program::default());
        let _restore = Restore(SEGMENT.replace(Some((self.clone(), plan))));
        let value = run()?;
        let Some((_, CommandEncoder::Plan(program))) = SEGMENT.take() else {
            unreachable!()
        };
        Ok((program, value))
    }
}

impl GpuTensor {
    pub(super) fn write_slot(&self, input: &Tensor) -> Result<()> {
        if SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid("cannot overwrite host slots during GPU recording"));
        }
        if self.shape() != input.shape() {
            return Err(Error::InvalidShape(
                "batch must match the bound input shape".into(),
            ));
        }
        input.cpu_read(
            |values| {
                let bytes = bytemuck::cast_slice(values);
                self.gpu.0.queue.write_buffer(&self.buffer, 0, bytes);
                self.gpu
                    .0
                    .counters
                    .upload
                    .fetch_add(bytes.len() as u64, Ordering::Relaxed);
                Ok(())
            },
            |_| Err(invalid("host inference binding requires F32 input")),
        )?
    }
}

/// A fixed GPU program with reusable intermediate storage. Use snapshot to
/// preserve individual results, or consume the binding to take all outputs.
#[derive(Debug)]
pub struct BoundCompute {
    gpu: Gpu,
    slots: Vec<GpuTensor>,
    program: Program,
    outputs: Vec<GpuTensor>,
    ready: bool,
}

impl Gpu {
    /// Record tensor operations and explicit VJPs once, using resident inputs.
    /// Rust control flow runs once during recording. Use device operations for
    /// data-dependent choices. Host reads and nested captures are unsupported.
    pub fn bind_compute(
        &self,
        build: impl FnOnce() -> Result<Vec<GpuTensor>>,
    ) -> Result<BoundCompute> {
        if SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid("cannot nest compute bindings"));
        }
        let (program, outputs) = self.trace(build)?;
        if outputs.is_empty() || program.0.is_empty() {
            return Err(invalid("compute binding needs device commands and outputs"));
        }
        for out in &outputs {
            self.check(out)?;
        }
        Ok(BoundCompute {
            gpu: self.clone(),
            slots: vec![],
            program,
            outputs,
            ready: false,
        })
    }

    /// Upload initial F32 inputs once. Later write_input calls replace selected
    /// inputs without rebuilding the program or re-uploading fixed parameters.
    pub fn bind_compute_host(
        &self,
        inputs: &[&Tensor],
        build: impl FnOnce(&[GpuTensor]) -> Result<Vec<GpuTensor>>,
    ) -> Result<BoundCompute> {
        let slots = inputs
            .iter()
            .map(|v| self.upload(v))
            .collect::<Result<Vec<_>>>()?;
        let mut binding = self.bind_compute(|| build(&slots))?;
        binding.slots = slots;
        Ok(binding)
    }
}

impl BoundCompute {
    pub fn write_input(&mut self, index: usize, value: &Tensor) -> Result<()> {
        self.slots
            .get(index)
            .ok_or_else(|| invalid("unknown host input slot"))?
            .write_slot(value)?;
        self.ready = false;
        Ok(())
    }

    pub fn output_shape(&self, index: usize) -> Result<&[usize]> {
        self.outputs
            .get(index)
            .map(GpuTensor::shape)
            .ok_or_else(|| invalid("unknown compute output"))
    }

    pub fn replay(&mut self) -> Result<()> {
        self.replay_steps(1, &[])
    }

    /// Submit a fixed number of steps together. Each (output, input slot) pair
    /// carries a state to the next step, including the next call. This performs
    /// no implicit differentiation across steps.
    pub fn replay_steps(&mut self, steps: usize, feedback: &[(usize, usize)]) -> Result<()> {
        if steps == 0 {
            return Err(invalid("expected at least one step"));
        }
        for (pos, &(output, input)) in feedback.iter().enumerate() {
            let dst = self
                .slots
                .get(input)
                .ok_or_else(|| invalid("unknown feedback input slot"))?;
            let src = self
                .outputs
                .get(output)
                .ok_or_else(|| invalid("unknown feedback output"))?;
            if src.shape() != dst.shape() || src.tokens.is_some() {
                return Err(Error::InvalidShape(
                    "feedback requires a matching F32 input slot".into(),
                ));
            }
            if feedback[..pos].iter().any(|&(_, i)| i == input)
                || self.outputs.iter().any(|v| v.buffer == dst.buffer)
            {
                return Err(invalid(
                    "feedback targets must be distinct and not alias outputs",
                ));
            }
        }

        if SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid("cannot replay a compute binding during recording"));
        }
        self.gpu.record(|enc| {
            for _ in 0..steps {
                self.program.encode(enc);
                for &(output, input) in feedback {
                    self.slots[input].copy_from(enc, &self.outputs[output].buffer);
                }
            }
            Ok(())
        })?;
        self.ready = true;
        Ok(())
    }

    fn check_ready(&self) -> Result<()> {
        if !self.ready {
            return Err(invalid(
                "replay the program after binding or replacing inputs",
            ));
        }
        Ok(())
    }

    pub fn snapshot(&self, index: usize) -> Result<GpuTensor> {
        self.check_ready()?;
        let shape = self.output_shape(index)?;
        let mut copy = self.gpu.allocate(shape)?;
        let src = &self.outputs[index];
        copy.tokens = src.tokens;
        self.gpu.record(|enc| {
            copy.copy_from(enc, &src.buffer);
            Ok(copy)
        })
    }

    pub fn into_outputs(self) -> Result<Vec<GpuTensor>> {
        self.check_ready()?;
        Ok(self.outputs)
    }
}
