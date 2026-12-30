//! Double-precision bindings for ordinary and custom spiking cells.
use super::*;
use crate::{GpuTensor64 as V, cable::CableTensor};
use xiyiml::snn::Neuron;
mod tape;
pub(crate) use tape::Dual64;
pub use tape::{SpikeDirection64, SpikeTape64, SpikeTapeGradients64};

#[derive(Debug, Clone)]
pub(crate) struct Flex64 {
    cell: Recurrence<V>,
    standard: bool,
    pub(crate) params: Vec<V>,
}

impl Flex64 {
    pub(crate) fn lower(gpu: &Gpu, any: &dyn Any) -> Result<Option<Self>> {
        let (cell, params) = if let Some(layer) = any.downcast_ref::<SpikingLayer<Neuron>>() {
            let program = crate::GpuNeuron::program64(layer.cell())?;
            let params = layer
                .parameters()
                .iter()
                .map(|p| gpu.upload_f64(p))
                .collect::<Result<Vec<_>>>()?;
            let cell = Recurrence::compile(
                gpu,
                Arc::new(program),
                params.iter().map(|v| v.shape().to_vec()).collect(),
                vec![None; params.len()],
                layer.step_mode().unwrap_or(StepMode::BatchFirst),
                layer.is_rate(),
                false,
            )?;
            (cell, params)
        } else if let Some(pair) = bind::<V>(gpu, any)? {
            pair
        } else {
            return Ok(None);
        };
        Ok(Some(Self {
            cell,
            params,
            standard: any.is::<SpikingLayer<Neuron>>(),
        }))
    }

    pub(crate) fn checkpoint_config(&self, layout: &mut Vec<i64>) -> Result<String> {
        // Immutable buffers are part of the equation, not trainable parameters.
        for t in self.cell.statics.iter().flatten() {
            layout.push(t.shape().len() as i64);
            layout.extend(t.shape().iter().map(|&v| v as i64));
            layout.extend(t.to_cpu()?.data().into_iter().map(|v| v.to_bits() as i64));
        }
        Ok(format!(
            "flex/{:?}/{:?}/{}/{:?}/{:?}",
            self.cell.program,
            self.cell.mode,
            self.cell.rate,
            self.cell.channel_axis,
            self.cell.clif_training
        ))
    }

    pub(crate) fn forward(&self, x: &V) -> Result<V> {
        Ok(self
            .cell
            .run(x, &self.params, None, None, None, Capture::None)?
            .value)
    }

    pub(crate) fn backward(&self, x: &V, g: &V) -> Result<(V, Vec<V>)> {
        let pass = self
            .cell
            .run(x, &self.params, Some(g), None, None, Capture::None)?;
        Ok((pass.value, pass.gradients))
    }

    pub(crate) fn dual<'a>(
        &self,
        gpu: &Gpu,
        mut dw: impl FnMut(usize) -> Option<&'a V>,
    ) -> Result<Dual64> {
        let dirs = self
            .params
            .iter()
            .enumerate()
            .map(|(i, w)| match dw(i) {
                Some(t) => Ok(t.clone()),
                None => V::allocate(gpu, w.shape()),
            })
            .collect::<Result<Vec<_>>>()?;
        let op = self.cell.directional(&self.params, &dirs, gpu)?;
        Ok(Dual64(op))
    }

    pub(crate) fn product<'a>(
        &self,
        x: &V,
        dx: &V,
        dw: impl FnMut(usize) -> Option<&'a V>,
        g: Option<&V>,
    ) -> Result<(V, Vec<V>)> {
        let op = self.dual(x.gpu(), dw)?.0;
        let zero = g.map(|v| V::allocate(x.gpu(), v.shape())).transpose()?;
        let pass = op.apply(
            [x, dx],
            None,
            g.zip(zero.as_ref()).map(|(a, b)| [a, b]),
            None,
            Capture::None,
        )?;
        let [_, product] = pass.value;
        Ok((product, pass.products))
    }
}
