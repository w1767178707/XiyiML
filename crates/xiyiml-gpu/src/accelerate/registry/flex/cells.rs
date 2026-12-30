//! Adapt built-in pointwise cells without copying trainable parameters.
use super::*;
use xiyiml::snn::{DiscreteNeuron, ExtendedLif};

type Lowered = (
    PortableFlex,
    Option<StepMode>,
    bool,
    Option<isize>,
    Option<bool>,
);

pub(super) fn lower(any: &dyn Any) -> Result<Option<Lowered>> {
    if let Some(layer) = any.downcast_ref::<SpikingLayer<ExtendedLif>>() {
        return Ok(layer
            .cell()
            .pointwise_cell()?
            .map(|cell| (cell, layer.step_mode(), layer.is_rate(), None, None)));
    }
    if let Some(layer) = any.downcast_ref::<SpikingLayer<DiscreteNeuron<1>>>() {
        return discrete(layer).map(Some);
    }
    if let Some(layer) = any.downcast_ref::<SpikingLayer<DiscreteNeuron<2>>>() {
        return discrete(layer).map(Some);
    }
    Ok(None)
}

fn discrete<const N: usize>(layer: &SpikingLayer<DiscreteNeuron<N>>) -> Result<Lowered> {
    let (cell, axis) = layer.cell().pointwise_cell_for_mode(true)?;
    let training = layer
        .cell()
        .eval_detaches_spike()
        .then(|| layer.is_training());
    Ok((cell, layer.step_mode(), layer.is_rate(), axis, training))
}
