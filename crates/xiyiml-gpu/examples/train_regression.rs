//! Compare the same deterministic CPU and Vulkan training workload across revisions.
use std::{hint::black_box, time::Instant};
use xiyiml::{
    DType, Result, Tensor,
    loss::{self, Reduction},
    nn::{ForwardGraph, Linear, Module},
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Gpu, Target};

fn run(
    name: &str,
    reps: usize,
    mut step: impl FnMut() -> Result<()>,
    sync: impl Fn() -> Result<()>,
) -> Result<()> {
    for _ in 0..6 {
        step()?;
    }
    sync()?;
    let mut times = Vec::new();
    for _ in 0..9 {
        let begin = Instant::now();
        for _ in 0..reps {
            step()?;
        }
        sync()?;
        times.push(begin.elapsed().as_secs_f64() * 1e6 / (reps as f64));
    }
    times.sort_by(f64::total_cmp);
    println!("{name} median_us={:.3} min_us={:.3}", times[4], times[0]);
    Ok(())
}
fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    println!("{}", gpu.name());
    for (batch, width, out) in [(128, 32, 256), (16, 32, 4096)] {
        println!("batch={batch}, input={width}, output={out}");
        let sample = |n: usize| {
            Tensor::from_f32_values(
                (0..batch * n)
                    .map(|i| ((i * 13 + 7) % 53) as f32 / 27. - 1.)
                    .collect(),
                vec![batch, n],
            )
        };
        let (x, y) = (sample(width)?, sample(out)?);
        let (a, b) = (gpu.upload(&x)?, gpu.upload(&y)?);
        let layer = || -> Result<Linear> {
            let w = Linear::new(width, out, true, &mut Rng::new(71))?;
            w.to_dtype(DType::F32)?;
            Ok(w)
        };
        let graph_layer = layer()?;
        let graph = ForwardGraph::build_multi(2, |g, inputs| {
            let pred = g.apply(inputs[0], &graph_layer)?;
            let residual = g.sub(pred, inputs[1])?;
            let squared = g.square(residual)?;
            let flat = g.reshape(squared, &[-1])?;
            Ok(vec![g.mean_dim(flat, 0, false)?])
        })?;
        let mut net = gpu.accelerate_graph(&graph)?;
        let mut sgd = Sgd::new(graph.parameters(), 0.01)?;
        run(
            "cpu_graph_mse",
            8,
            || {
                sgd.zero_grad();
                let value = graph.forward_multi(&[&x, &y])?;
                value[0].backward()?;
                sgd.step()
            },
            || Ok(()),
        )?;
        run(
            "gpu_graph_mse",
            48,
            || {
                black_box(net.step_objective(&[&a, &b], 0.01)?);
                Ok(())
            },
            || gpu.synchronize(),
        )?;
        let linear = layer()?;
        let mut sgd = Sgd::new(linear.parameters(), 0.01)?;
        let mut resident = gpu.accelerate(&linear)?;
        run(
            "cpu_huber",
            8,
            || {
                sgd.zero_grad();
                loss::huber_loss(&linear.forward(&x)?, &y, 1., Reduction::Mean)?.backward()?;
                sgd.step()
            },
            || Ok(()),
        )?;
        run(
            "gpu_mse",
            48,
            || {
                black_box(resident.step(&a, Target::Mse(&b), 0.01)?);
                Ok(())
            },
            || gpu.synchronize(),
        )?;
    }
    Ok(())
}
