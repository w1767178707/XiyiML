use super::{Data, Task, invalid};
use std::{fs, path::Path, time::Instant};
use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{Linear, Module, ModuleExt, Sequential},
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
    snn::{AnalogActivation, Neuron as N, NeuronConfig, Reset, SpikingLayer},
};

const WIDTH: usize = 7;
const OUT: usize = 2 * WIDTH;

struct Encoder {
    name: &'static str,
    drive: f64,
    steps: usize,
    cell: Sequential,
}
fn encoders() -> Result<Vec<Encoder>> {
    let cfg = NeuronConfig::default();
    let dtype = DType::F64;
    macro_rules! cell {
        ($name:literal,$scale:expr,$steps:expr,$neuron:expr) => {
            Encoder {
                name: $name,
                drive: $scale,
                steps: $steps,
                cell: Sequential::new().add(SpikingLayer::sequence($neuron?)),
            }
        };
    }
    Ok(vec![
        cell!("if", 1.0, 24, N::integrate_and_fire(cfg)),
        cell!("lif", 1.6, 24, N::lif(2.5, false, cfg)),
        cell!("pif", 1., 24, N::pif(Default::default())),
        cell!("parametric_if", 1., 24, N::parametric_if(1., cfg, dtype)),
        cell!("plif", 1.6, 24, N::parametric_lif(2.5, false, cfg, dtype)),
        cell!("klif", 1.6, 24, N::klif(2.5, false, false, cfg, dtype)),
        cell!(
            "liaf",
            1.6,
            24,
            N::liaf(2.5, false, false, AnalogActivation::Tanh, cfg)
        ),
        cell!("qif", 2., 24, N::qif(Default::default())),
        cell!("eif", 2., 24, N::eif(Default::default())),
        cell!("srm", 1., 24, N::srm(Default::default(), dtype)),
        cell!("ternary_if", 1., 24, N::ternary_if(cfg)),
        cell!("ternary_lif", 1.6, 24, N::ternary_lif(2.5, false, cfg)),
        cell!(
            "half_if",
            1.,
            24,
            N::half_threshold_if(1., cfg.surrogate, false)
        ),
        cell!("ilif", 4., 24, N::ilif(2.5, 1., 5, None, false)),
        cell!(
            "aware_if",
            1.,
            24,
            N::activation_aware_if(
                Tensor::ones(&[WIDTH])?,
                Tensor::zeros(&[WIDTH])?,
                1,
                Reset::Soft,
                cfg.surrogate,
                false
            )
        ),
        cell!("analog_if", 1., 24, N::non_spiking_if()),
        cell!("analog_lif", 1., 24, N::non_spiking_lif(2.5)),
        cell!("cuba_lif", 1., 24, N::cuba_lif(0.5, 0.5, cfg)),
        cell!("raf", 1.4, 24, N::raf(-0.1, 1., 0.2, cfg)),
        cell!("clif", 2., 24, N::clif(2.5, 1., cfg.surrogate)),
        cell!("alif", 2., 24, N::alif(2.5, false, 0.9, 0.5, cfg)),
        cell!("hh", 70., 96, N::hodgkin_huxley(Default::default())),
        cell!("wang_buzsaki", 75., 96, N::wang_buzsaki(Default::default())),
        cell!(
            "morris_lecar",
            850.,
            96,
            N::morris_lecar(Default::default())
        ),
        cell!(
            "morris_lecar_full",
            1650.,
            96,
            N::morris_lecar_full(Default::default())
        ),
        cell!(
            "hindmarsh_rose",
            6.,
            96,
            N::hindmarsh_rose(Default::default())
        ),
        cell!("adex", 2000., 96, N::adex(Default::default())),
        cell!("izhikevich", 35., 96, N::izhikevich(Default::default())),
        cell!("ifb", 28., 96, N::ifb(Default::default())),
        cell!("conductance", 800., 96, N::conductance(Default::default())),
    ])
}
impl Encoder {
    fn encode(&self, d: &Data) -> Result<Vec<[f64; OUT]>> {
        let mut features = Vec::new();
        for batch in d.rows.chunks(32) {
            let mut values = Vec::new();
            for row in batch {
                for _ in 0..self.steps {
                    for &z in &row[..WIDTH] {
                        let x = 1. / (1. + (-z).exp());
                        if self.name == "conductance" {
                            values.extend([self.drive * x, 6. * x, 0.5 * (1. - x)]);
                        } else if self.name.starts_with("ternary") {
                            values.push(self.drive * (2. * x - 1.));
                        } else {
                            values.push(self.drive * x);
                        }
                    }
                }
            }
            let mut shape = vec![batch.len(), self.steps, WIDTH];
            if self.name == "conductance" {
                shape.push(3);
            }
            let out = self.cell.forward(&Tensor::new(values, shape)?)?;
            if out.shape() != [batch.len(), self.steps, WIDTH] {
                return Err(invalid("unexpected cell output shape"));
            }
            for seq in out.data().chunks_exact(self.steps * WIDTH) {
                let mut row = [0.; OUT];
                for (t, step) in seq.as_chunks::<WIDTH>().0.iter().enumerate() {
                    for (i, &v) in step.iter().enumerate() {
                        if !v.is_finite() {
                            return Err(invalid("unstable cell"));
                        }
                        row[i] += v / self.steps as f64;
                        if v != 0. && row[WIDTH + i] == 0. {
                            row[WIDTH + i] = 1. - t as f64 / self.steps as f64;
                        }
                    }
                }
                features.push(row);
            }
        }
        for j in 0..OUT {
            let n = d.train.len() as f64;
            let mean = d.train.iter().map(|&i| features[i][j]).sum::<f64>() / n;
            let std = (d
                .train
                .iter()
                .map(|&i| (features[i][j] - mean).powi(2))
                .sum::<f64>()
                / n)
                .sqrt()
                .max(1e-9);
            for f in &mut features {
                f[j] = (f[j] - mean) / std;
            }
        }
        if !features.iter().flatten().any(|v| v.abs() > 0.01) {
            return Err(invalid(self.name));
        }
        Ok(features)
    }
}

pub(super) fn run(data: &Path, dir: &Path, train: bool) -> Result<()> {
    let d = Data::load(data, Task::Seeds)?;
    if train {
        fs::create_dir_all(dir)?;
    }
    for enc in encoders()? {
        let start = Instant::now();
        let f = no_grad(|| enc.encode(&d))?;
        let inputs =
            |ids: &[usize]| Tensor::new(ids.iter().flat_map(|&i| f[i]).collect(), [ids.len(), OUT]);
        let labels = |ids: &[usize]| {
            d.targets(ids)
                .into_iter()
                .map(|t| t as usize)
                .collect::<Vec<_>>()
        };
        let eval = inputs(&d.test)?;
        let path = dir.join(format!("{}.safetensors", enc.name));
        let build = || Linear::new(OUT, 3, true, &mut Rng::new(723));
        let expected = if train {
            let net = build()?;
            let mut opt = Adam::new(net.parameters(), 0.03)?;
            let x = inputs(&d.train)?;
            let y = labels(&d.train);
            for _ in 0..80 {
                opt.zero_grad();
                loss::cross_entropy(&net.forward(&x)?, &y)?.backward()?;
                opt.step()?;
            }
            net.save_weights(&path)?;
            Some(no_grad(|| net.forward(&eval))?.data())
        } else {
            None
        };
        let mut fresh = build()?;
        fresh.load_for_inference(path)?;
        let scores = no_grad(|| fresh.forward(&eval))?;
        if !scores.data().iter().all(|v| v.is_finite())
            || expected.is_some_and(|v| v != scores.data())
        {
            return Err(invalid("nonfinite output or reload mismatch"));
        }
        let correct = scores
            .argmax(1)?
            .iter()
            .zip(labels(&d.test))
            .filter(|(p, t)| **p == *t)
            .count();
        println!(
            "cell={} train={} test={} correct={correct} seconds={:.4}",
            enc.name,
            d.train.len(),
            d.test.len(),
            start.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

#[test]
fn unique_encoders() -> Result<()> {
    let models = encoders()?;
    let names: std::collections::BTreeSet<_> = models.iter().map(|m| m.name).collect();
    assert_eq!(names.len(), 30);
    Ok(())
}
