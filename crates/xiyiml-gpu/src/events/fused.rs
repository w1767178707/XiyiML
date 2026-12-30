//! One-pass neuron + Linear training. The forward charge history doubles
//! as the destination for dX. No global dense or packed spike tensor.
use super::*;

// [T,K] has always denoted an unbatched sequence. Matching rank-two
// input and initial state explicitly identify one batch [M,K] instead.
pub(super) fn sequence_input(
    input: &GpuTensor,
    initial: Option<&GpuTensor>,
) -> Result<(GpuTensor, bool)> {
    let single = input.shape().len() == 2 && initial.is_some_and(|v| v.shape() == input.shape());
    Ok((
        if single {
            input.as_single_frame()?
        } else {
            input.clone()
        },
        single,
    ))
}

pub(super) fn restore(output: GpuTensor, single: bool) -> Result<GpuTensor> {
    if single {
        output.reshape(&output.shape()[1..])
    } else {
        Ok(output)
    }
}

#[derive(Debug)]
pub struct SpikeLinearVjp {
    pub output: GpuTensor,
    /// Final post-reset voltage in single-frame layout.
    pub voltage: GpuTensor,
    pub grad_input: GpuTensor,
    /// Pass this to the preceding chunk as its terminal voltage seed.
    pub grad_initial: GpuTensor,
    /// Projection gradient in CPU [out, in] layout, even for frozen weights.
    pub grad_weight: GpuTensor,
    pub grad_bias: Option<GpuTensor>,
    /// Optional scalar neuron gradient for parametric IF and LIF.
    pub grad_w: Option<GpuTensor>,
}

impl GpuSpikeLinear {
    /// Project a time-major input and differentiate both the projection and
    /// final voltage in one device submission. A rank-two input with an
    /// initial state of the same shape is a single batch. Does not update parameters.
    pub fn vjp_neuron_fused(
        &self,
        neuron: &GpuNeuron,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        dy: &GpuTensor,
        grad_final: Option<&GpuTensor>,
    ) -> Result<SpikeLinearVjp> {
        self.vjp_neuron_fused_with(neuron, input, initial, |_| {
            Ok(((), dy.clone(), grad_final.cloned()))
        })
        .map(|(_, pass)| pass)
    }

    /// Evaluate a device loss exactly once. Return user data (e.g. scalar
    /// loss), the output gradient and an optional terminal voltage gradient
    /// from the callback. Do not synchronize or download in the callback.
    pub fn vjp_neuron_fused_with<T>(
        &self,
        neuron: &GpuNeuron,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        loss: impl FnOnce(&GpuTensor) -> Result<(T, GpuTensor, Option<GpuTensor>)>,
    ) -> Result<(T, SpikeLinearVjp)> {
        let gpu = &self.weight.gpu;
        gpu.segment(|| {
            let (seq, single) = sequence_input(input, initial)?;
            let (output, charge) =
                neuron.project_fused(&seq, initial, &self.weight, self.bias.as_ref(), true)?;
            let output = restore(output, single)?;
            let (value, dy, terminal) = loss(&output)?;
            gpu.check(&dy)?;
            if dy.tokens.is_some() || dy.shape() != output.shape() {
                return Err(invalid(
                    "fused projection needs a matching floating output gradient",
                ));
            }
            let (grad_weight, grad_bias) =
                neuron.projection_gradients(&charge, &dy, self.bias.is_some())?;
            // Silent channels also need the dense surrogate gradient.
            let out = self.weight.shape()[1];
            let ds = dy
                .reshape(&[dy.numel() / out, out])?
                .matmul_transposed(&self.weight)?
                .reshape(seq.shape())?;
            let adj = neuron.projected_vjp(&seq, initial, &ds, terminal.as_ref(), charge)?;
            Ok((
                value,
                SpikeLinearVjp {
                    output,
                    voltage: adj.voltage,
                    grad_input: restore(adj.grad_input, single)?,
                    grad_initial: adj.grad_initial,
                    grad_weight,
                    grad_bias,
                    grad_w: adj.grad_w,
                },
            ))
        })
    }

    /// One SGD step for the trainable projection parameters and, if present,
    /// the scalar neuron parameter. All returned values are pre-update.
    /// For tied parameters or multiple chunks use [Self::vjp_neuron_fused]
    /// to accumulate the gradients before updating once.
    pub fn step_neuron_fused(
        &mut self,
        neuron: &mut GpuNeuron,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        dy: &GpuTensor,
        grad_final: Option<&GpuTensor>,
        lr: f32,
    ) -> Result<SpikeLinearVjp> {
        mlp::Update::sgd(lr)?;
        if !self.train_weight && !self.train_bias && neuron.w().is_none() {
            return Err(invalid("no trainable fused spike parameters"));
        }
        let mut next = neuron.clone();
        let pass = self.weight.gpu.segment(|| {
            let pass = self.vjp_neuron_fused(neuron, input, initial, dy, grad_final)?;
            if self.train_weight {
                self.weight.sgd(&pass.grad_weight.transpose(0, 1)?, lr)?;
            }
            if self.train_bias
                && let (Some(b), Some(db)) = (&self.bias, &pass.grad_bias)
            {
                b.sgd(db, lr)?;
            }
            if let Some(dw) = &pass.grad_w {
                next.step(dw, lr)?;
            }
            Ok(pass)
        })?;
        *neuron = next;
        Ok(pass)
    }
}
