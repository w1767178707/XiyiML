//! Train a PLIF cell from two chunks with spike and membrane losses.
//! The only host readback is the final parameter for display.
use xiyiml::{
    DType, Result, Tensor,
    nn::{Module, StepMode},
    snn::{Neuron, SpikingLayer},
};
use xiyiml_gpu::Gpu;

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut layer = SpikingLayer::sequence(Neuron::parametric_lif(
        2.,
        false,
        Default::default(),
        DType::F32,
    )?);
    layer.set_step_mode(StepMode::TimeMajor);
    let mut model = gpu.accelerate(&layer)?;
    let early = gpu.upload(&Tensor::from_f32_values(
        vec![0.1, 0.7, 0.5, 0.9, 0.75, 0.25],
        vec![3, 2],
    )?)?;
    let late = gpu.upload(&Tensor::from_f32_values(
        vec![0.9, 0.4, 0.1, 0.7],
        vec![2, 2],
    )?)?;
    let target = gpu.upload(&Tensor::from_f32_values(vec![1., 0., 0., 1.], vec![2, 2])?)?;

    for _ in 0..4 {
        // A new tape resets the state for the next independent sequence.
        let mut tape = model.spike_tape()?;
        let (a, va) = tape.forward_traced(&early)?;
        let (b, vb) = tape.forward_traced(&late)?;
        // Sum of squared spike errors (zero target on the first chunk)
        // plus 0.01 times the sum of squared post-reset potentials.
        let da = a.scale(2.)?;
        let db = b.sub(&target)?.scale(2.)?;
        let dva = [Some(va[0].scale(0.02)?)];
        let dvb = [Some(vb[0].scale(0.02)?)];
        let grads = tape.backward_traced(&[&da, &db], &[&dva, &dvb], &[])?;
        model.apply_gradients(&grads.parameters, 0.01)?;
    }
    model.sync_to_cpu()?;
    println!("PLIF w = {:.6}", layer.parameters()[0].item()?);
    Ok(())
}
