//! Keep the tape's outputs and adjoints on the device for the next stage.
use super::*;
use crate::GraphGradients;

impl Model64<'_> {
    // Dropout and RReLU reserve their draws on the device on every replay.
    // Recorded inference never saves these masks for a later backward pass.
    // Mutable statistics and blocks with host-side state need a fresh forward.
    pub(super) fn replayable_inference(&self) -> bool {
        self.kernels.iter().all(|k| match &k.op {
            Op::Spatial(layer) => layer.stream().is_none(),
            Op::Norm(norm) => norm.mutable_state().is_none(),
            Op::Flow(_)
            | Op::Local(_)
            | Op::Cable(_)
            | Op::Embedding(_)
            | Op::Stack(_)
            | Op::Mse => false,
            Op::Random(_)
            | Op::Linear(..)
            | Op::Weight(_)
            | Op::Flex(_)
            | Op::Conv(_)
            | Op::Point(..)
            | Op::Softmax(..)
            | Op::Softmax2d
            | Op::MaskedSoftmax
            | Op::Half(..)
            | Op::Channels
            | Op::Rows(_)
            | Op::Binary(_)
            | Op::Choose
            | Op::Grid(_)
            | Op::Matrix
            | Op::Reshape(_)
            | Op::Shape(_)
            | Op::Flatten(_)
            | Op::Transpose(..)
            | Op::Reduce(..)
            | Op::Select(..)
            | Op::Narrow(..)
            | Op::Concat(_)
            | Op::Unsqueeze(_)
            | Op::Squeeze(_)
            | Op::Detach => true,
        })
    }

    fn resident_outputs(&self, tape: &Tape<'_>) -> Vec<V> {
        self.outputs
            .iter()
            .map(|&i| tape.values[i].clone())
            .collect()
    }

    pub(crate) fn predict_many(&self, batches: &[Tensor]) -> Result<Tensor> {
        let first = batches
            .first()
            .ok_or_else(|| invalid("expected at least one batch"))?;
        let shape = first.shape_ref();
        if batches
            .iter()
            .any(|x| x.shape_ref() != shape || x.dtype() != first.dtype())
        {
            return Err(invalid("expected batches of matching shape and dtype"));
        }
        if self.can_bind_predictions(first.dtype()) {
            return self.predict_host(first, Some(batches));
        }
        let outputs = batches
            .iter()
            .map(|x| self.predict(x))
            .collect::<Result<Vec<_>>>()?;
        Tensor::stack(&outputs, 0)
    }

    pub(super) fn can_bind_predictions(&self, dtype: DType) -> bool {
        dtype == DType::F64
            && self.scan.is_none()
            && self.inputs == 1
            && self.outputs.len() == 1
            && self.replayable_inference()
    }

    pub(crate) fn resident_forward(&self, x: &[&V]) -> Result<Vec<V>> {
        if let Some(scan) = self.scan {
            return self
                .expand(scan, x.iter().map(|v| v.shape()))?
                .resident_forward(x);
        }
        let run = || {
            let inputs = x.iter().copied().cloned().collect::<Vec<_>>();
            self.forward(&inputs, false)
        };
        // The input buffers and logical shapes identify a binding within this
        // model. A returned view or a captured downstream consumer pins its slot.
        if let [output] = self.outputs[..]
            && !self.steps.is_empty()
            && self.steps.len() <= 16
            && x.iter().all(|v| v.tokens.is_none() && v.numel() <= 65_536)
            && self.replayable_inference()
            && crate::SEGMENT.with_borrow(Option::is_none)
        {
            let value = self
                .resident
                .run(&self.gpu, x, &[], || Ok(run()?.values.swap_remove(output)))?;
            return Ok(vec![value]);
        }
        self.gpu.segment(|| Ok(self.resident_outputs(&run()?)))
    }

    pub(crate) fn resident_vjp(&self, x: &[&V], seeds: &[&V]) -> Result<GraphGradients<V>> {
        if let Some(scan) = self.scan {
            return self
                .expand(scan, x.iter().map(|v| v.shape()))?
                .resident_vjp(x, seeds);
        }
        self.check_flags()?;
        if seeds.iter().any(|v| v.tokens.is_some()) {
            return Err(invalid("expected F64 output gradients"));
        }
        let inputs = x.iter().copied().cloned().collect::<Vec<_>>();
        let seeds = seeds.iter().copied().cloned().collect::<Vec<_>>();
        self.gpu.segment(|| {
            let tape = self.forward(&inputs, true)?;
            let g = self.backward(&tape, &seeds)?;
            Ok(GraphGradients {
                outputs: self.resident_outputs(&tape),
                inputs: g.inputs,
                parameters: g.weights,
            })
        })
    }
}

impl Model64<'_> {
    pub(crate) fn loop_gradients(
        &self,
        initial: &[&V],
        driver: impl crate::control_flow::LoopDriver<V>,
    ) -> Result<(GraphGradients<V>, usize)> {
        if self.scan.is_some()
            || (!driver.routed()
                && (self.outputs.len() != initial.len() || self.inputs != initial.len()))
        {
            return Err(invalid(
                "bind an F64 step graph with one output per loop state",
            ));
        }
        self.check_flags()?;
        driver.run(
            &self.gpu,
            initial,
            self.params.len(),
            |state| {
                let tape = self.forward(state, true)?;
                let out = self
                    .resident_outputs(&tape)
                    .into_iter()
                    .map(|t| t.isolated_view())
                    .collect();
                Ok((out, tape))
            },
            |tape, seeds| {
                let g = self.backward(&tape, seeds)?;
                Ok(GraphGradients {
                    outputs: Vec::new(),
                    inputs: g.inputs,
                    parameters: g.weights,
                })
            },
        )
    }
}

/// One private input slot per stream. A replay reads current input and weights
/// and can only expose an independent host snapshot of its private output.
#[derive(Debug)]
pub(crate) struct Prediction64<'a> {
    model: &'a Model64<'a>,
    input: V,
    dtype: DType,
    recorded: Option<Recorded>,
}

#[derive(Debug)]
struct Recorded {
    commands: crate::commands::Program,
    output: V,
    readback: Option<Box<crate::readback::SyncReadback>>,
    batches: crate::readback::BatchReadback,
}

impl<'a> Prediction64<'a> {
    pub(crate) fn bind(model: &'a Model64<'a>, x: &Tensor) -> Result<Self> {
        let input = model.upload_input(x)?;
        if input.tokens.is_none() && model.can_bind_predictions(x.dtype()) {
            Self::record(model, input)
        } else {
            Ok(Self {
                model,
                input,
                dtype: x.dtype(),
                recorded: None,
            })
        }
    }

    fn record(model: &'a Model64<'a>, input: V) -> Result<Self> {
        let (commands, output) = model.gpu.trace(|| model.prediction_output(&input))?;
        Ok(Self {
            model,
            input,
            dtype: DType::F64,
            recorded: Some(Recorded {
                commands,
                output,
                readback: None,
                batches: Default::default(),
            }),
        })
    }

    fn check_input(&self, x: &Tensor) -> Result<()> {
        if self.input.shape() != x.shape_ref() || self.dtype != x.dtype() {
            return Err(invalid("expected bound input shape and dtype"));
        }
        Ok(())
    }

    pub(crate) fn write_input(&mut self, x: &Tensor) -> Result<()> {
        self.check_input(x)?;
        if self.dtype == DType::F64 && self.input.tokens.is_none() {
            return crate::readback::write_slot(&self.input, x);
        }
        self.input = self.model.upload_input(x)?;
        Ok(())
    }

    pub(crate) fn predict(&mut self) -> Result<Tensor> {
        let Some(plan) = &mut self.recorded else {
            return self.model.predict_prepared(&self.input);
        };
        crate::readback::predict_bound(&mut plan.readback, &plan.commands, &plan.output)
    }

    pub(crate) fn predict_many(&mut self, batches: &[Tensor]) -> Result<Tensor> {
        let gpu = &self.model.gpu;
        let fits = |v: &V| gpu.check_cable_shape(&[batches.len(), v.numel()]).is_ok();
        if let Some(plan) = &mut self.recorded
            && fits(&self.input)
            && fits(&plan.output)
        {
            return plan
                .batches
                .predict(&plan.commands, &self.input, &plan.output, batches);
        }
        // Oversized stacks and dynamic operations keep the single-request path.
        // Validate the group before mutating the slot or drawing random samples.
        for x in batches {
            self.check_input(x)?;
        }
        let mut outputs = Vec::with_capacity(batches.len());
        for x in batches {
            self.write_input(x)?;
            outputs.push(self.predict()?);
        }
        Tensor::stack(&outputs, 0)
    }
}
