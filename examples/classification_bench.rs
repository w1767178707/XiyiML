//! Single-thread CPU classification operators. Run the same driver against
//! each revision. Tensor creation and example verification are outside timing.
use std::{hint::black_box, time::Instant};
use xiyiml::{DType, Result, Tensor, loss, no_grad};

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 5 {
        return Err("usage: classification_bench f32|f64 BATCH CLASSES SAMPLES ITERATIONS".into());
    }
    let dtype = match args[0].as_str() {
        "f32" => DType::F32,
        "f64" => DType::F64,
        _ => return Err("unknown dtype".into()),
    };
    let batch: usize = args[1].parse()?;
    let classes: usize = args[2].parse()?;
    let samples: usize = args[3].parse()?;
    let steps: usize = args[4].parse()?;
    if batch == 0 || classes < 5 || samples == 0 || steps == 0 {
        return Err(
            "need a positive batch, samples and iterations, and five or more classes".into(),
        );
    }
    let values = (0..batch.checked_mul(classes).ok_or("shape overflow")?)
        .map(|i| ((i * 1879 % 7919) as f64 - 3959.) / 257.)
        .collect();
    let x = Tensor::new_with_dtype(values, [batch, classes], dtype)?;
    x.set_requires_grad(true)?;
    let labels = (0..batch).map(|i| i * 37 % classes).collect::<Vec<_>>();
    for mode in ["ce_eval", "ce_backward", "argmax", "top5"] {
        let step = || -> Result<()> {
            match mode {
                "ce_backward" => {
                    x.zero_grad();
                    loss::cross_entropy(&x, &labels)?.backward()?;
                }
                "ce_eval" => {
                    black_box(no_grad(|| loss::cross_entropy(&x, &labels))?);
                }
                "argmax" => {
                    black_box(x.argmax(1)?);
                }
                _ => {
                    black_box(no_grad(|| x.topk(5, 1, true))?);
                }
            }
            Ok(())
        };
        for _ in 0..8 {
            step()?;
        }
        for sample in 0..samples {
            let start = Instant::now();
            for _ in 0..steps {
                step()?;
            }
            println!(
                "{mode}\t{sample}\t{:.3}",
                start.elapsed().as_secs_f64() * 1e6 / steps as f64
            );
        }
    }
    Ok(())
}
