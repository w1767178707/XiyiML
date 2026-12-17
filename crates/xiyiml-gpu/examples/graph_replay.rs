use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Linear, Module, Silu, Tanh},
    no_grad,
    random::Rng,
};
use xiyiml_gpu::{Gpu, Target};

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(123);
    let hidden = Linear::new(8, 32, true, &mut rng)?;
    let head = Linear::new(32, 4, true, &mut rng)?;
    let mut graph = ForwardGraph::new();
    let h = graph.apply(graph.input(), &hidden)?;
    let h = graph.affine(h, 0.5, 0.1)?;
    let h = graph.apply(h, &Silu)?;
    let h = graph.square(h)?;
    let h = graph.log1p(h)?;
    let h = graph.apply(h, &Tanh)?;
    let h = graph.affine(h, 0.75, -0.1)?;
    graph.apply(h, &head)?;
    graph.to_dtype(DType::F32)?;

    let labels = (0..64).map(|i| i % 4).collect::<Vec<_>>();
    let data = labels
        .iter()
        .flat_map(|&c| (0..8).map(move |j| if j % 4 == c { 1. } else { 0. }))
        .collect();
    let x = Tensor::from_f32_values(data, vec![64, 8])?;
    let gx = gpu.upload(&x)?;
    let classes = gpu.class_labels(&labels)?;
    let mut model = gpu.accelerate_graph(&graph)?;
    println!("{} · {:?}", gpu.name(), model.fusion_report());
    let start = gpu.transfer_stats();
    let history = model.step_many(&gx, Target::Resident(&classes), 0.1, 4)?;
    println!(
        "Training transfers: {:?}",
        gpu.transfer_stats().since(start)
    );
    println!("Losses: {:?}", history.to_cpu()?.data());

    model.sync_to_cpu()?;
    let expected = no_grad(|| graph.forward(&x))?;
    let mut inference = model.bind_inference(&gx)?;
    inference.replay()?;
    let y = inference.into_output()?.to_cpu()?;
    assert_eq!(expected.shape(), y.shape());
    for (a, b) in expected.data().iter().zip(y.data()) {
        assert!((a - b).abs() <= 2e-5 * (1. + a.abs()));
    }
    Ok(())
}
