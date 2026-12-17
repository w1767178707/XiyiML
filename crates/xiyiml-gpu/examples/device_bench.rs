//! Called by tools/compare_devices.py. Only host256 includes per-batch transfers.
use std::{fs, hint::black_box, path::PathBuf, time::Instant};
use xiyiml::{
    DType, Result, Tensor, cpu, loss,
    nn::{self, ForwardGraph, Linear, Module},
    no_grad,
    optim::{Optimizer, Sgd},
    random::Rng,
    snn::{Neuron, SpikingLayer},
};
use xiyiml_gpu::{Accelerate, Dynamics, Gpu, GpuMlp, Target};

#[derive(Debug)]
struct GatedResidual {
    value: Linear,
    gate: Linear,
    head: Linear,
}

impl Module for GatedResidual {
    fn forward_graph(&self) -> Result<Option<ForwardGraph<'_>>> {
        let mut graph = ForwardGraph::new();
        let x = graph.input();
        let value = graph.apply(x, &self.value)?;
        let gate = graph.apply(x, &self.gate)?;
        let gate = graph.apply(gate, &nn::Sigmoid)?;
        let update = graph.mul(value, gate)?;
        let residual = graph.add(x, update)?;
        graph.apply(residual, &self.head)?;
        Ok(Some(graph))
    }

    fn parameters(&self) -> Vec<Tensor> {
        [&self.value, &self.gate, &self.head]
            .into_iter()
            .flat_map(Module::parameters)
            .collect()
    }
}

#[derive(Debug)]
struct AttentionClassifier {
    projection: Linear,
    head: Linear,
}

impl Module for AttentionClassifier {
    fn forward_graph(&self) -> Result<Option<ForwardGraph<'_>>> {
        let mut g = ForwardGraph::new();
        let x = g.input();
        let proj = g.apply(x, &self.projection)?;
        let q = g.narrow(proj, 2, 0, 64)?;
        let k = g.narrow(proj, 2, 64, 64)?;
        let v = g.narrow(proj, 2, 128, 64)?;
        let update = g.scaled_dot_product_attention(
            q,
            k,
            v,
            nn::AttentionOptions {
                causal: true,
                ..Default::default()
            },
        )?;
        let hidden = g.add(x, update)?;
        let pooled = g.mean_dim(hidden, 1, false)?;
        g.apply(pooled, &self.head)?;
        Ok(Some(g))
    }
    fn parameters(&self) -> Vec<Tensor> {
        [self.projection.parameters(), self.head.parameters()].concat()
    }
}

#[derive(Debug)]
struct SequenceClassifier<E> {
    encoder: E,
    head: Linear,
}

impl<E: Module + 'static> Module for SequenceClassifier<E> {
    fn forward_graph(&self) -> Result<Option<ForwardGraph<'_>>> {
        let mut g = ForwardGraph::new();
        let encoded = g.apply(g.input(), &self.encoder)?;
        let pooled = g.mean_dim(encoded, 1, false)?;
        g.apply(pooled, &self.head)?;
        Ok(Some(g))
    }

    fn parameters(&self) -> Vec<Tensor> {
        [self.encoder.parameters(), self.head.parameters()].concat()
    }

    fn train(&mut self) {
        self.encoder.train();
        self.head.train();
    }

    fn eval(&mut self) {
        self.encoder.eval();
        self.head.eval();
    }

    fn is_training(&self) -> bool {
        self.encoder.is_training()
    }
}

#[derive(Debug)]
struct SharedProjection {
    projection: Linear,
    head: Linear,
}

impl Module for SharedProjection {
    fn forward_graph(&self) -> Result<Option<ForwardGraph<'_>>> {
        let mut g = ForwardGraph::new();
        let x = g.input();
        let a = g.apply(x, &self.projection)?;
        let b = g.apply(a, &nn::Silu)?;
        let b = g.apply(b, &self.projection)?;
        let bt = g.transpose(b, 1, 2)?;
        let scores = g.matmul(a, bt)?;
        let avg = g.mean_dim(scores, 1, false)?;
        g.apply(avg, &self.head)?;
        Ok(Some(g))
    }
    fn parameters(&self) -> Vec<Tensor> {
        [self.projection.parameters(), self.head.parameters()].concat()
    }
}

struct Bench {
    dir: PathBuf,
    gpu: Option<Gpu>,
    warmup: usize,
    samples: usize,
}

impl Bench {
    fn save(&self, name: &str, value: &Tensor) -> Result<()> {
        let bytes: Vec<u8> = value
            .data_f32_bits()?
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        fs::write(self.dir.join(format!("{name}.f32")), bytes).expect("write benchmark data");
        Ok(())
    }

    fn sync(&self) -> Result<()> {
        if let Some(gpu) = &self.gpu {
            gpu.synchronize()?;
        }
        Ok(())
    }

    fn measure<T>(&self, name: &str, mut f: impl FnMut() -> Result<T>) -> Result<T> {
        self.sync()?;
        let mut last = None;
        let mut times = Vec::with_capacity(self.samples);
        for i in 0..self.warmup + self.samples {
            drop(last.take());
            let start = Instant::now();
            let value = black_box(f()?);
            self.sync()?;
            let ms = start.elapsed().as_secs_f64() * 1e3;
            if i >= self.warmup {
                times.push(ms);
            }
            last = Some(value);
        }
        times.sort_by(f64::total_cmp);
        println!("{name} {:.7}", times[self.samples / 2]);
        Ok(last.unwrap())
    }

    fn mlp(&self, [batch, input, hidden, out]: [usize; 4]) -> Result<()> {
        let mut rng = Rng::new(18);
        let layers = [
            Linear::new(input, hidden, true, &mut rng)?,
            Linear::new(hidden, out, true, &mut rng)?,
        ];
        let id = format!("mlp{batch}");
        for (i, layer) in layers.iter().enumerate() {
            layer.to_dtype(DType::F32)?;
            self.save(&format!("{id}_w{i}"), &layer.weight)?;
            self.save(&format!("{id}_b{i}"), layer.bias.as_ref().unwrap())?;
        }
        let x = random(&[batch, input], &mut rng)?;
        self.save(&format!("{id}_x"), &x)?;
        let labels: Vec<_> = (0..batch).map(|i| i % out).collect();
        let infer = format!("{id}_infer");
        let train = format!("{id}_sgd");
        let (before, after) = if let Some(gpu) = &self.gpu {
            let gx = gpu.upload(&x)?;
            let targets = gpu.class_labels(&labels)?;
            let mut net = GpuMlp::from_cpu(gpu, &layers.each_ref())?;
            let before = self.measure(&infer, || net.forward(&gx))?.to_cpu()?;
            self.measure(&train, || net.step(&gx, Target::Resident(&targets), 0.01))?;
            if batch == 256 {
                let mut host = GpuMlp::from_cpu(gpu, &layers.each_ref())?;
                let initial = self.measure("host256_infer", || host.predict(&x))?;
                let loss = self.measure("host256_sgd", || host.train_batch(&x, &labels, 0.01))?;
                self.save("host256_infer", &initial)?;
                self.save(
                    "host256_loss",
                    &Tensor::from_f32_values(vec![loss as f32], vec![])?,
                )?;
                self.save("host256_sgd", &host.predict(&x)?)?;
            }
            (before, net.forward(&gx)?.to_cpu()?)
        } else {
            let forward = || layers[1].forward(&layers[0].forward_relu(&x)?);
            let before = no_grad(|| self.measure(&infer, forward))?;
            let mut sgd = Sgd::new(layers.iter().flat_map(Module::parameters).collect(), 0.01)?;
            self.measure(&train, || {
                sgd.zero_grad();
                let cost = loss::cross_entropy(&forward()?, &labels)?;
                cost.backward()?;
                sgd.step()?;
                Ok(cost)
            })?;
            (before, no_grad(forward)?)
        };
        self.save(&infer, &before)?;
        self.save(&train, &after)
    }

    fn network(&self, id: &str, mut model: impl Module + 'static, x: Tensor) -> Result<()> {
        model.eval();
        model.to_dtype(DType::F32)?;
        self.save(&format!("{id}_x"), &x)?;
        for (i, parameter) in model.parameters().iter().enumerate() {
            self.save(&format!("{id}_p{i}"), parameter)?;
        }
        let name = format!("{id}_infer");
        let output = if let Some(gpu) = &self.gpu {
            let net = model.accelerate(gpu)?;
            assert!(net.cpu_layers().is_empty());
            let gx = gpu.upload(&x)?;
            self.measure(&name, || net.forward(&gx))?.to_cpu()?
        } else {
            no_grad(|| self.measure(&name, || model.forward(&x)))?
        };
        assert_eq!(output.shape(), [x.shape()[0], 10]);
        self.save(&name, &output)?;
        model.train();
        let name = format!("{id}_sgd");
        let labels = (0..x.shape()[0]).map(|i| i % 10).collect::<Vec<_>>();
        let after = if let Some(gpu) = &self.gpu {
            let mut net = model.accelerate(gpu)?;
            assert!(net.supports_training() && net.cpu_layers().is_empty());
            let gx = gpu.upload(&x)?;
            let target = gpu.class_labels(&labels)?;
            self.measure(&name, || net.step(&gx, Target::Resident(&target), 0.01))?;
            net.forward(&gx)?.to_cpu()?
        } else {
            let mut opt = Sgd::new(model.trainable_parameters()?, 0.01)?;
            self.measure(&name, || {
                opt.zero_grad();
                let cost = loss::cross_entropy(&model.forward(&x)?, &labels)?;
                cost.backward()?;
                opt.step()?;
                Ok(cost)
            })?;
            no_grad(|| model.forward(&x))?
        };
        self.save(&name, &after)
    }

    fn cnn(&self) -> Result<()> {
        let mut rng = Rng::new(67);
        let mut conv = |in_channels, out_channels| {
            nn::Conv2d::new(
                nn::Conv2dConfig {
                    in_channels,
                    out_channels,
                    padding: [1, 1],
                    ..Default::default()
                },
                &mut rng,
            )
        };
        let model = nn::Sequential::new()
            .add(conv(3, 16)?)
            .add(nn::Relu)
            .add(nn::MaxPool2d::new([2, 2], [2, 2], [0, 0])?)
            .add(conv(16, 32)?)
            .add(nn::Relu)
            .add(nn::AdaptiveAvgPool2d::new([1, 1])?)
            .add(nn::Flatten::default())
            .add(Linear::new(32, 10, true, &mut rng)?);
        self.network("cnn", model, random(&[16, 3, 32, 32], &mut rng)?)
    }

    fn custom(&self) -> Result<()> {
        let mut rng = Rng::new(97);
        let model = GatedResidual {
            value: Linear::new(128, 128, true, &mut rng)?,
            gate: Linear::new(128, 128, true, &mut rng)?,
            head: Linear::new(128, 10, true, &mut rng)?,
        };
        self.network("custom", model, random(&[128, 128], &mut rng)?)
    }

    fn lifnet(&self) -> Result<()> {
        let mut rng = Rng::new(79);
        let projection = Linear::new(128, 256, true, &mut rng)?;
        // Dyadic projection and input keep threshold decisions independent of GEMM ordering.
        for p in projection.parameters() {
            let values: Vec<_> = p
                .data()
                .into_iter()
                .map(|v| (64. * v).round() / 64.)
                .collect();
            p.assign(&values)?;
        }
        let model = nn::Sequential::new()
            .add(projection)
            .add(SpikingLayer::rate(Neuron::lif(
                2.,
                true,
                Default::default(),
            )?))
            .add(Linear::new(256, 10, true, &mut rng)?);
        let x = Tensor::from_f32_values(
            (0..64 * 16 * 128)
                .map(|_| if rng.uniform() < 0.5 { -2. } else { 2. })
                .collect(),
            vec![64, 16, 128],
        )?;
        self.network("lifnet", model, x)
    }

    fn attention(&self, t: usize, causal: bool) -> Result<()> {
        let mut rng = Rng::new(841);
        let mut draw = || random(&[1, 4, t, 64], &mut rng);
        let (q, k, v) = (draw()?, draw()?, draw()?);
        let id = format!("sdpa{t}_{}", if causal { "causal" } else { "full" });
        for (key, val) in [("q", &q), ("k", &k), ("v", &v)] {
            self.save(&format!("{id}_{key}"), val)?;
        }
        let y = if let Some(gpu) = &self.gpu {
            let (q, k, v) = (gpu.upload(&q)?, gpu.upload(&k)?, gpu.upload(&v)?);
            self.measure(&id, || gpu.scaled_dot_product_attention(&q, &k, &v, causal))?
                .to_cpu()?
        } else {
            no_grad(|| self.measure(&id, || nn::scaled_dot_product_attention(&q, &k, &v, causal)))?
        };
        self.save(&id, &y)
    }

    fn products(&self) -> Result<()> {
        let mut rng = Rng::new(492);
        for (name, left, right) in [
            ("gemm_infer", vec![512, 1024], vec![1024, 1024]),
            ("bmm_infer", vec![4, 256, 512], vec![4, 512, 256]),
        ] {
            let mut draw = |dims: Vec<usize>| {
                Tensor::from_f32_values(
                    (0..dims.iter().product())
                        .map(|_| ((rng.uniform() * 2. - 1.) * 64.).round() as f32 / 64.)
                        .collect(),
                    dims,
                )
            };
            let a = draw(left)?;
            let b = draw(right)?;
            self.save(&format!("{name}_a"), &a)?;
            self.save(&format!("{name}_b"), &b)?;
            let y = if let Some(gpu) = &self.gpu {
                let a = gpu.upload(&a)?;
                let b = gpu.upload(&b)?;
                self.measure(name, || a.matmul(&b))?.to_cpu()?
            } else {
                no_grad(|| self.measure(name, || a.matmul(&b)))?
            };
            self.save(name, &y)?;
        }
        Ok(())
    }

    fn attention_train(&self, causal: bool) -> Result<()> {
        let mut rng = Rng::new(841);
        let mut draw = || random(&[1, 4, 1024, 64], &mut rng);
        let (q, k, v, dy) = (draw()?, draw()?, draw()?, draw()?);
        let key = if causal {
            "sdpa1024_masked"
        } else {
            "sdpa1024_train"
        };
        for (label, tensor) in [("q", &q), ("k", &k), ("v", &v), ("dy", &dy)] {
            self.save(&format!("{key}_{label}"), tensor)?;
        }
        let results = if let Some(gpu) = &self.gpu {
            let (q, k, v, dy) = (
                gpu.upload(&q)?,
                gpu.upload(&k)?,
                gpu.upload(&v)?,
                gpu.upload(&dy)?,
            );
            let opts = nn::AttentionOptions {
                causal,
                ..Default::default()
            };
            let (out, g) = self.measure(key, || {
                let y = gpu.scaled_dot_product_attention(&q, &k, &v, causal)?;
                let g = gpu.scaled_dot_product_attention_backward(&q, &k, &v, &dy, opts)?;
                Ok((y, g))
            })?;
            [
                out.to_cpu()?,
                g.grad_query.to_cpu()?,
                g.grad_key.to_cpu()?,
                g.grad_value.to_cpu()?,
            ]
        } else {
            for x in [&q, &k, &v] {
                x.set_requires_grad(true)?;
            }
            let seed = dy.data();
            let out = self.measure(key, || {
                for x in [&q, &k, &v] {
                    x.zero_grad();
                }
                let y = nn::scaled_dot_product_attention(&q, &k, &v, causal)?;
                y.backward_with_grad(&seed)?;
                Ok(y)
            })?;
            let grad =
                |x: &Tensor| Tensor::new_with_dtype(x.grad().unwrap(), x.shape(), DType::F32);
            [out, grad(&q)?, grad(&k)?, grad(&v)?]
        };
        self.save(key, &Tensor::concat(&results, 0)?)
    }

    fn spikes(&self, lif: bool) -> Result<()> {
        let id = if lif { "lif" } else { "if" };
        let run = format!("{id}_infer");
        let grad = format!("{id}_bptt");
        let shape = vec![32, 64, 256];
        let x = Tensor::from_f32_values(
            (0..shape.iter().product())
                .map(|i| ((i * 79 + 1) % 127) as f32 / 64. - 0.25)
                .collect(),
            shape.clone(),
        )?;
        let dy = Tensor::from_f32_values(
            (0..shape.iter().product())
                .map(|i| ((i * 13 + 5) % 31) as f32 / 16. - 1.)
                .collect(),
            shape,
        )?;
        self.save("current", &x)?;
        self.save("seed", &dy)?;
        let ((s, v), dx) = if let Some(gpu) = &self.gpu {
            let (x, dy) = (gpu.upload(&x)?, gpu.upload(&dy)?);
            let d = if lif {
                Dynamics::Lif {
                    tau: 2.,
                    decay_input: true,
                }
            } else {
                Dynamics::If
            };
            let (s, v) = self.measure(&run, || gpu.spikes(&x, None, d, Default::default()))?;
            let result = self.measure(&grad, || {
                gpu.spikes_vjp(&x, None, d, Default::default(), &dy, None)
            })?;
            ((s.to_cpu()?, v.to_cpu()?), result.grad_input.to_cpu()?)
        } else {
            let n = if lif {
                Neuron::lif(2., true, Default::default())?
            } else {
                Neuron::integrate_and_fire(Default::default())?
            };
            let pair = no_grad(|| self.measure(&run, || n.multi_step_with_state(&x, None)))?;
            x.set_requires_grad(true)?;
            let seed = dy.data();
            self.measure(&grad, || {
                x.zero_grad();
                let (s, _) = n.multi_step_with_state(&x, None)?;
                s.backward_with_grad(&seed)
            })?;
            (
                pair,
                Tensor::new_with_dtype(x.grad().unwrap(), x.shape(), DType::F32)?,
            )
        };
        self.save(&run, &s)?;
        self.save(&format!("{id}_v"), &v)?;
        self.save(&grad, &dx)
    }
}

fn random(shape: &[usize], rng: &mut Rng) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|_| (2. * rng.uniform() - 1.) as f32)
            .collect(),
        shape.to_vec(),
    )
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().expect("use tools/compare_devices.py"));
    cpu::set_num_threads(args.next().unwrap().parse().unwrap())?;
    let warmup = args.next().unwrap().parse().unwrap();
    let samples = args.next().unwrap().parse().unwrap();
    assert!(samples % 2 == 1);
    let gpu = args.next().map(|name| Gpu::matching(&name)).transpose()?;
    if let Some(g) = &gpu {
        eprintln!("Vulkan: {}", g.name());
    }
    let bench = Bench {
        dir,
        gpu,
        warmup,
        samples,
    };
    cpu::with_linear_precision(cpu::LinearPrecision::Float32, || {
        for shape in [
            [32, 256, 128, 10],
            [256, 512, 512, 128],
            [512, 1024, 1024, 256],
        ] {
            bench.mlp(shape)?;
        }
        bench.cnn()?;
        bench.lifnet()?;
        bench.custom()?;
        let mut rng = Rng::new(867);
        let classifier = AttentionClassifier {
            projection: Linear::new(64, 192, true, &mut rng)?,
            head: Linear::new(64, 10, true, &mut rng)?,
        };
        bench.network("attnet", classifier, random(&[16, 32, 64], &mut rng)?)?;
        for (t, causal) in [(128, false), (512, false), (1024, false), (1024, true)] {
            bench.attention(t, causal)?;
        }
        bench.spikes(false)?;
        bench.spikes(true)?;
        let tied = SharedProjection {
            projection: Linear::new(32, 32, true, &mut rng)?,
            head: Linear::new(16, 10, true, &mut rng)?,
        };
        bench.network("tied", tied, random(&[16, 16, 32], &mut rng)?)?;
        let grunet = SequenceClassifier {
            encoder: nn::Gru::new(nn::RecurrentConfig::new(64, 64), &mut rng)?,
            head: Linear::new(64, 10, true, &mut rng)?,
        };
        bench.network("grunet", grunet, random(&[32, 32, 64], &mut rng)?)?;
        let heads = SequenceClassifier {
            encoder: nn::MultiheadAttention::new(64, 4, 0., &mut rng)?,
            head: Linear::new(64, 10, true, &mut rng)?,
        };
        bench.network("heads", heads, random(&[16, 32, 64], &mut rng)?)?;
        bench.products()?;
        bench.attention_train(false)?;
        bench.attention_train(true)
    })
}
