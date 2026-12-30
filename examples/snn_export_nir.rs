//! Export a small native spiking network to NIR for tools/snn_hardware.py.
use xiyiml::{
    Result, Tensor,
    nn::{Linear, Sequential},
    snn::{Neuron, NeuronConfig, Reset, SpikingLayer, exchange::NirGraph},
};
fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .unwrap_or_else(|| "spikes.nir".into());
    let input = Linear::from_weights(
        Tensor::from_f32_values(vec![1., 0., -0.5, 0., 1., 0.25], vec![2, 3])?,
        None,
    )?;
    let neuron = Neuron::integrate_and_fire(NeuronConfig {
        threshold: 1.,
        reset: Reset::Hard(0.),
        ..Default::default()
    })?;
    let model = Sequential::new()
        .add(input)
        .add(SpikingLayer::sequence(neuron));
    NirGraph::from_sequential(&model, &[3], 0.001)?.save(path)
}
