//! Pair with tools/compare_snn.py. Timings exclude transfers, checking and setup.
use std::{fs, hint::black_box, path::PathBuf, time::Instant};
use xiyiml::{
    DType, Result, Tensor, cpu, loss,
    nn::{Criterion, Linear, Module, Sequential, StepMode},
    no_grad,
    optim::{Optimizer, Sgd},
    snn::{
        Neuron, NeuronConfig, Reset, SpikingLayer, Surrogate, TemporalCrossEntropy,
        spike_ops::{PackedSpikes, SpikeConv2d, SpikeLinear},
    },
};
use xiyiml_gpu::{Device, Gpu, GpuNeuron, Target, losses};

struct Run {
    dir: PathBuf,
    samples: usize,
    torch_rounding: bool,
}
impl Run {
    fn time<T>(
        &self,
        name: &str,
        gpu: Option<&Gpu>,
        mut run: impl FnMut() -> Result<T>,
    ) -> Result<T> {
        if let Some(device) = gpu {
            device.synchronize()?;
        }
        let mut ns = Vec::new();
        for i in 0..self.samples + 3 {
            let start = Instant::now();
            let output = black_box(run()?);
            if let Some(device) = gpu {
                device.synchronize()?;
            }
            let elapsed = start.elapsed().as_nanos();
            if i >= 3 {
                ns.push(elapsed);
            }
            if i == self.samples + 2 {
                println!(
                    "{name},{}",
                    ns.iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(",")
                );
                return Ok(output);
            }
        }
        unreachable!()
    }
    fn record(&self, name: &str, role: &str, data: &[f64]) {
        let path = self.dir.join(format!("{name}.{role}.bin"));
        if name.contains("_f64_") {
            fs::write(path, bytemuck::cast_slice(data)).unwrap();
        } else {
            let data: Vec<f32> = data.iter().map(|&x| x as f32).collect();
            fs::write(path, bytemuck::cast_slice(&data)).unwrap();
        }
    }
    fn cell(
        &self,
        gpu: Option<&Gpu>,
        kind: &str,
        shape: [usize; 3],
        surrogate: Surrogate,
        dtype: DType,
    ) -> Result<()> {
        let [t, b, w] = shape;
        let count = t * b * w;
        let x = Tensor::from_f32_values(
            (0..count)
                .map(|i| ((i * 37 + i / 19 * 17 + 11) % 177) as f32 / 64. - 0.5)
                .collect(),
            shape.to_vec(),
        )?;
        let grad = Tensor::from_f32_values(
            (0..count)
                .map(|i| ((i * 13 + 7) % 23) as f32 / 32. - 0.34375)
                .collect(),
            shape.to_vec(),
        )?;
        let double = dtype == DType::F64;
        let weight_dtype = if double { DType::F64 } else { DType::F32 };
        let x = x.to_dtype(dtype)?;
        let grad = grad.to_dtype(dtype)?;
        let cfg = NeuronConfig {
            threshold: 1.,
            surrogate,
            reset: if kind == "if_soft" || kind == "lif_soft" {
                Reset::Soft
            } else {
                Reset::Hard(0.)
            },
            detach_reset: kind == "lif_soft",
        };
        let cell = match kind {
            "lif" => Neuron::lif(2., true, cfg)?,
            "lif_soft" => Neuron::lif(2., false, cfg)?,
            "plif" => Neuron::parametric_lif(2., true, cfg, weight_dtype)?,
            _ => Neuron::integrate_and_fire(cfg)?,
        };
        let name = format!("{kind}_{t}x{b}x{w}_{dtype:?}").to_ascii_lowercase();
        let infer = format!("{name}_infer");
        let train = format!("{name}_bptt");
        let only_grad = kind.starts_with("surr");
        if let Some(device) = gpu {
            if double {
                let mut layer = SpikingLayer::sequence(cell);
                layer.set_step_mode(StepMode::TimeMajor);
                let model = Device::Gpu(device).bind_f64(&layer)?;
                let x = device.upload_f64(&x)?;
                let grad = device.upload_f64(&grad)?;
                let (spikes, v) = self.time(&infer, gpu, || {
                    let mut tape = model.spike_tape_f64()?;
                    let spikes = tape.forward(&x)?;
                    Ok((spikes, tape.voltage().unwrap().clone()))
                })?;
                self.record(&infer, "y", &spikes.to_cpu()?.data());
                self.record(&infer, "v", &v.to_cpu()?.data());
                let (spikes, g) = self.time(&train, gpu, || {
                    let mut tape = model.spike_tape_f64()?;
                    let spikes = tape.forward(&x)?;
                    Ok((spikes, tape.backward(&[&grad], None)?))
                })?;
                self.record(&train, "y", &spikes.to_cpu()?.data());
                self.record(&train, "v", &g.voltage.to_cpu()?.data());
                self.record(&train, "dx", &g.inputs[0].to_cpu()?.data());
                if let Some(Some(dw)) = g.parameters.first() {
                    self.record(&train, "dw", &dw.to_cpu()?.data());
                }
                return Ok(());
            }
            let m = GpuNeuron::from_cpu(device, &cell)?;
            macro_rules! bench {
                ($cell:ident,$x:ident,$grad:ident) => {
                    if !only_grad {
                        let (spikes, v) =
                            self.time(&infer, gpu, || $cell.multi_step_with_state(&$x, None))?;
                        self.record(&infer, "y", &spikes.to_cpu()?.data());
                        self.record(&infer, "v", &v.to_cpu()?.data());
                    }
                    let r = self.time(&train, gpu, || $cell.spikes_vjp(&$x, None, &$grad, None))?;
                    self.record(&train, "y", &r.spikes.to_cpu()?.data());
                    self.record(&train, "v", &r.voltage.to_cpu()?.data());
                    self.record(&train, "dx", &r.grad_input.to_cpu()?.data());
                    if let Some(g) = r.grad_w {
                        self.record(&train, "dw", &g.to_cpu()?.data());
                    }
                };
            }
            if dtype == DType::F16 {
                let m = m
                    .native_f16()?
                    .with_torch_rounding(self.torch_rounding && kind == "plif")?;
                let x = device.upload16(&x)?;
                let grad = device.upload16(&grad)?;
                bench!(m, x, grad);
            } else {
                let x = device.upload(&x)?;
                let grad = device.upload(&grad)?;
                bench!(m, x, grad);
            }
        } else {
            if !only_grad {
                let (spikes, v) = self.time(&infer, None, || {
                    no_grad(|| cell.multi_step_with_state(&x, None))
                })?;
                self.record(&infer, "y", &spikes.data());
                self.record(&infer, "v", &v.data());
            }
            x.set_requires_grad(true)?;
            let grad = grad.data();
            let (spikes, v) = self.time(&train, None, || {
                x.zero_grad();
                if let Some(w) = cell.w() {
                    w.zero_grad();
                }
                let (s, v) = cell.multi_step_with_state(&x, None)?;
                s.backward_with_grad(&grad)?;
                Ok((s, v))
            })?;
            self.record(&train, "y", &spikes.data());
            self.record(&train, "v", &v.data());
            self.record(&train, "dx", &x.grad().unwrap());
            if let Some(w) = cell.w() {
                self.record(&train, "dw", &w.grad().unwrap());
            }
        }
        Ok(())
    }

    fn temporal(&self, gpu: Option<&Gpu>) -> Result<()> {
        let logits = Tensor::from_f32_values(
            (0..16 * 32 * 128)
                .map(|i| ((i * 17 + 3) % 71) as f32 / 16. - 2.)
                .collect(),
            vec![16, 32, 128],
        )?;
        let labels = Tensor::from_f32_values(
            (0..32 * 128)
                .map(|i| match (i % 128 + 128 - i / 128) % 128 {
                    0 => 0.75,
                    1 => 0.25,
                    _ => 0.,
                })
                .collect(),
            vec![32, 128],
        )?;
        let layout = TemporalCrossEntropy::TimeFirst;
        let name = "temporal_soft_16x32x128_f32_bptt";
        if let Some(device) = gpu {
            let x = device.upload(&logits)?;
            let y = device.upload(&labels)?;
            let (loss, g) = self.time(name, gpu, || {
                losses::temporal_cross_entropy_soft_targets_vjp(&x, &y, layout)
            })?;
            self.record(name, "y", &loss.to_cpu()?.data());
            self.record(name, "dx", &g[0].to_cpu()?.data());
            self.record(name, "dt", &g[1].to_cpu()?.data());
        } else {
            logits.set_requires_grad(true)?;
            labels.set_requires_grad(true)?;
            let loss = self.time(name, None, || {
                logits.zero_grad();
                labels.zero_grad();
                let loss = layout.forward(&logits, &labels)?;
                loss.backward()?;
                Ok(loss)
            })?;
            self.record(name, "y", &loss.data());
            self.record(name, "dx", &logits.grad().unwrap());
            self.record(name, "dt", &labels.grad().unwrap());
        }
        Ok(())
    }

    fn chunks(&self, gpu: Option<&Gpu>, dtype: DType) -> Result<()> {
        let config = NeuronConfig {
            surrogate: Surrogate::Sigmoid { alpha: 4. },
            ..Default::default()
        };
        let model = SpikingLayer::sequence(Neuron::lif(2., true, config)?);
        let n = 4 * 16 * 256;
        let x = Tensor::from_f32_values(
            (0..n)
                .map(|i| ((i * 13 + 1) % 93) as f32 / 32. - 0.5)
                .collect(),
            vec![16, 4, 256],
        )?
        .to_dtype(dtype)?;
        let seed =
            Tensor::from_f32_values((0..n).map(|i| (i % 8) as f32 / 8.).collect(), x.shape())?
                .to_dtype(dtype)?;
        let name = if dtype == DType::F64 {
            "chunks_lif_4x4x16x256_f64_bptt"
        } else {
            "chunks_lif_4x4x16x256_f32_bptt"
        };
        if let Some(device) = gpu {
            macro_rules! stream {
                ($model:expr, $upload:ident, $tape:ident, $state:expr, $value:expr) => {{
                    let model = $model;
                    let gx = device.$upload(&x)?;
                    let grad = device.$upload(&seed)?;
                    let (y, r) = self.time(name, gpu, || {
                        let mut tape = model.$tape()?;
                        let mut y = Vec::new();
                        for _ in 0..4 {
                            y.push(tape.forward(&gx)?);
                        }
                        Ok((y, tape.backward(&[&grad; 4], $state)?))
                    })?;
                    let mut ys = Vec::new();
                    let mut dx = Vec::new();
                    for (y, x) in y.iter().zip(r.inputs) {
                        ys.extend(y.to_cpu()?.data());
                        dx.extend($value(x).to_cpu()?.data());
                    }
                    self.record(name, "y", &ys);
                    self.record(name, "dx", &dx);
                }};
            }
            if dtype == DType::F64 {
                stream!(
                    Device::Gpu(device).bind_f64(&model)?,
                    upload_f64,
                    spike_tape_f64,
                    None,
                    std::convert::identity
                );
            } else {
                stream!(
                    device.accelerate(&model)?,
                    upload,
                    spike_tape,
                    &[],
                    Option::unwrap
                );
            }
        } else {
            let m = model.streaming()?;
            let inputs = (0..4).map(|_| x.copy()).collect::<Vec<_>>();
            for v in &inputs {
                v.set_requires_grad(true)?;
            }
            let grads = seed.data().repeat(4);
            let y = self.time(name, None, || {
                xiyiml::snn::functional::reset_net(&m);
                let mut outputs = Vec::new();
                for v in &inputs {
                    v.zero_grad();
                    outputs.push(m.forward(v)?);
                }
                let y = Tensor::stack(&outputs, 0)?;
                y.backward_with_grad(&grads)?;
                Ok(y)
            })?;
            self.record(name, "y", &y.data());
            self.record(
                name,
                "dx",
                &inputs
                    .iter()
                    .flat_map(|v| v.grad().unwrap())
                    .collect::<Vec<_>>(),
            );
        }
        Ok(())
    }
}

fn data(shape: &[usize], f: impl Fn(usize) -> f32) -> Result<Tensor> {
    Tensor::from_f32_values((0..shape.iter().product()).map(f).collect(), shape.to_vec())
}

impl Run {
    fn trajectory(&self, gpu: Option<&Gpu>, kind: &str, dtype: DType) -> Result<()> {
        let name = format!("trace_{kind}_9x5x67_{dtype:?}_bptt").to_ascii_lowercase();
        let shape = [9, 5, 67];
        let input = data(&shape, |i| {
            ((i * 37 + i / 19 * 17 + 11) % 177) as f32 / 64. - 0.5
        })?
        .to_dtype(dtype)?;
        let initial = data(&shape[1..], |i| (i % 11) as f32 / 16. - 0.25)?.to_dtype(dtype)?;
        let ds = data(&shape, |i| ((i * 13 + 7) % 23) as f32 / 32. - 0.34375)?.to_dtype(dtype)?;
        let dv = data(&shape, |i| ((i * 3 + 7) % 19) as f32 / 32. - 0.25)?.to_dtype(dtype)?;
        let cfg = NeuronConfig {
            surrogate: Surrogate::Sigmoid { alpha: 4. },
            ..Default::default()
        };
        let cell = match kind {
            "lif" => Neuron::lif(2., true, cfg)?,
            "plif" => Neuron::parametric_lif(2., true, cfg, dtype)?,
            _ => Neuron::integrate_and_fire(cfg)?,
        };
        if let Some(device) = gpu {
            if dtype == DType::F64 {
                let mut layer = SpikingLayer::sequence(cell);
                layer.set_step_mode(StepMode::TimeMajor);
                let model = Device::Gpu(device).bind_f64(&layer)?;
                let (x, init) = (device.upload_f64(&input)?, device.upload_f64(&initial)?);
                let ds = device.upload_f64(&ds)?;
                let traces = [Some(device.upload_f64(&dv)?)];
                let (y, v, g) = self.time(&name, gpu, || {
                    let mut tape = model.spike_tape_f64()?;
                    tape.set_voltage(&init)?;
                    let (y, v) = tape.forward_traced(&x)?;
                    Ok((y, v, tape.backward_traced(&[&ds], &traces, None)?))
                })?;
                self.record(&name, "y", &y.to_cpu()?.data());
                self.record(&name, "v", &v.to_cpu()?.data());
                self.record(&name, "dx", &g.inputs[0].to_cpu()?.data());
                self.record(&name, "di", &g.initial.to_cpu()?.data());
                if let Some(Some(dw)) = g.parameters.first() {
                    self.record(&name, "dw", &dw.to_cpu()?.data());
                }
                return Ok(());
            }
            let m = GpuNeuron::from_cpu(device, &cell)?;
            let (x, init) = (device.upload(&input)?, device.upload(&initial)?);
            let (ds, dv) = (device.upload(&ds)?, device.upload(&dv)?);
            let r = self.time(&name, gpu, || m.trajectory_vjp(&x, Some(&init), &ds, &dv))?;
            for (role, v) in [
                ("y", r.spikes),
                ("v", r.voltage),
                ("dx", r.grad_input),
                ("di", r.grad_initial),
            ] {
                self.record(&name, role, &v.to_cpu()?.data());
            }
            if let Some(dw) = r.grad_w {
                self.record(&name, "dw", &dw.to_cpu()?.data());
            }
        } else {
            input.set_requires_grad(true)?;
            initial.set_requires_grad(true)?;
            let (s, v) = self.time(&name, None, || {
                input.zero_grad();
                initial.zero_grad();
                if let Some(w) = cell.w() {
                    w.zero_grad();
                }
                let (s, v) = cell.multi_step_trace(&input, Some(&initial))?;
                s.mul(&ds)?.sum()?.add(&v.mul(&dv)?.sum()?)?.backward()?;
                Ok((s, v))
            })?;
            self.record(&name, "y", &s.data());
            self.record(&name, "v", &v.data());
            self.record(&name, "dx", &input.grad().unwrap());
            self.record(&name, "di", &initial.grad().unwrap());
            if let Some(w) = cell.w() {
                self.record(&name, "dw", &w.grad().unwrap());
            }
        }
        Ok(())
    }

    fn train_network(
        &self,
        gpu: Option<&Gpu>,
        [t, b, w, h, o]: [usize; 5],
        parametric: bool,
    ) -> Result<()> {
        let kind = if parametric { "plif" } else { "lif" };
        let name = format!("sgd_{kind}_{t}x{b}x{w}x{h}x{o}_f32_bptt");
        let x = data(&[t, b, w], |i| {
            ((i * 7 + i / 13 * 31 + 5) % 43) as f32 / 32.
        })?;
        let y = data(&[t, b, o], |i| ((i * 11 + 1) % 13) as f32 / 16. - 0.375)?;
        let first = data(&[h, w], |i| {
            ((i * 31 + i / 7 * 11) % 29) as f32 / 64. - 0.21875 + 1.5 / w as f32
        })?;
        let last = data(&[o, h], |i| {
            ((i * 13 + i / 23 * 3) % 17) as f32 / 128. - 0.0625
        })?;
        first.set_requires_grad(true)?;
        last.set_requires_grad(true)?;
        let cfg = NeuronConfig {
            surrogate: Surrogate::Sigmoid { alpha: 4. },
            ..Default::default()
        };
        let mut cell = SpikingLayer::sequence(if parametric {
            Neuron::parametric_lif(2., true, cfg, DType::F32)?
        } else {
            Neuron::lif(2., true, cfg)?
        });
        cell.set_step_mode(StepMode::TimeMajor);
        let network = Sequential::new()
            .add(Linear::from_weights(first, None)?)
            .add(cell)
            .add(Linear::from_weights(last, None)?);
        let infer = format!("network_{kind}_{t}x{b}x{w}x{h}x{o}_f32_infer");
        let rate = 1. / 128.;
        let loss = if let Some(device) = gpu {
            let mut plan = device.accelerate(&network)?;
            let x = device.upload(&x)?;
            let y = device.upload(&y)?;
            let out = self.time(&infer, gpu, || plan.forward(&x))?;
            self.record(&infer, "out", &out.to_cpu()?.data());
            let loss = self.time(&name, gpu, || plan.step(&x, Target::Mse(&y), rate))?;
            plan.sync_to_cpu()?;
            loss.to_cpu()?
        } else {
            let out = self.time(&infer, None, || no_grad(|| network.forward(&x)))?;
            self.record(&infer, "out", &out.data());
            let mut optimizer = Sgd::new(network.trainable_parameters()?, rate as f64)?;
            self.time(&name, None, || {
                optimizer.zero_grad();
                let loss = loss::mse(&network.forward(&x)?, &y)?;
                loss.backward()?;
                optimizer.step()?;
                Ok(loss)
            })?
        };
        self.record(&name, "loss", &loss.data());
        for (i, p) in network.parameters().iter().enumerate() {
            self.record(&name, &format!("param{i}"), &p.data());
        }
        Ok(())
    }

    fn sparse(&self, gpu: Option<&Gpu>, conv: bool, gap: usize) -> Result<()> {
        let (xs, ws, ys, kind) = if conv {
            (
                vec![8, 8, 16, 16],
                vec![16, 8, 3, 3],
                vec![8, 16, 14, 14],
                "conv",
            )
        } else {
            (vec![64, 512], vec![128, 512], vec![64, 128], "linear")
        };
        let x = data(&xs, |i| {
            if ((i * 23 + i / 17 * 41 + 13) % 1024) < (1024 / gap) {
                1.
            } else {
                0.
            }
        })?;
        let weight = data(&ws, |i| (i % 17) as f32 / 128. - 0.0625)?;
        let dy = data(&ys, |i| (i % 7) as f32 / 32. - 0.09375)?;
        weight.set_requires_grad(true)?;
        let name = format!("{kind}_{gap}");
        macro_rules! run {
            ($model:expr, $create:ident) => {
                let layer = $model;
                if let Some(device) = gpu {
                    let bits = device.upload_spikes(&PackedSpikes::pack(&x)?)?;
                    let active = bits.events()?;
                    let layer = device.$create(&layer)?;
                    let gy = device.upload(&dy)?;
                    for mode in ["packed", "event", "compact"] {
                        let f = format!("{name}_{mode}_infer");
                        let t = format!("{name}_{mode}_bptt");
                        let y = self.time(&f, gpu, || match mode {
                            "packed" => layer.forward(&bits),
                            "event" => layer.forward_events(&active),
                            _ => device.batch(|| layer.forward_events(&bits.events()?)),
                        })?;
                        self.record(&f, "y", &y.to_cpu()?.data());
                        let (y, g) = self.time(&t, gpu, || {
                            device.batch(|| {
                                if mode == "packed" {
                                    return Ok((layer.forward(&bits)?, layer.vjp(&bits, &gy)?));
                                }
                                let compact;
                                let events = if mode == "event" {
                                    &active
                                } else {
                                    compact = bits.events()?;
                                    &compact
                                };
                                Ok((
                                    layer.forward_events(events)?,
                                    layer.vjp_events(events, &gy)?,
                                ))
                            })
                        })?;
                        self.record(&t, "y", &y.to_cpu()?.data());
                        self.record(&t, "dx", &g.grad_input.to_cpu()?.data());
                        self.record(&t, "dw", &g.grad_weight.to_cpu()?.data());
                    }
                } else {
                    let f = format!("{name}_cpu_infer");
                    let t = format!("{name}_cpu_bptt");
                    let y = self.time(&f, None, || no_grad(|| layer.forward(&x)))?;
                    self.record(&f, "y", &y.data());
                    x.set_requires_grad(true)?;
                    let seed = dy.data();
                    let y = self.time(&t, None, || {
                        x.zero_grad();
                        weight.zero_grad();
                        let y = layer.forward(&x)?;
                        y.backward_with_grad(&seed)?;
                        Ok(y)
                    })?;
                    self.record(&t, "y", &y.data());
                    self.record(&t, "dx", &x.grad().unwrap());
                    self.record(&t, "dw", &weight.grad().unwrap());
                }
            };
        }
        if conv {
            run!(
                SpikeConv2d::from_parameters(weight.clone(), None, Default::default())?,
                spike_conv
            );
        } else {
            run!(
                SpikeLinear(Linear::from_weights(weight.clone(), None)?),
                spike_linear
            );
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    assert!(
        args.len() >= 5
            && matches!(args[1].as_str(), "gpu" | "cpu")
            && args[5..]
                .iter()
                .all(|flag| flag == "f64" || (flag == "torch-rounding" && args[1] == "gpu")),
        "snn_compare cpu|gpu OUTPUT_DIR SAMPLES CPU_THREADS [f64] [torch-rounding]"
    );
    let dir = PathBuf::from(&args[2]);
    fs::create_dir_all(&dir).unwrap();
    cpu::set_num_threads(args[4].parse().unwrap())?;
    let runner = Run {
        dir,
        samples: args[3].parse::<usize>().unwrap().max(1),
        torch_rounding: args[5..].iter().any(|flag| flag == "torch-rounding"),
    };
    let device = (args[1] == "gpu")
        .then(|| match std::env::var("XIYI_COMPARE_GPU") {
            Ok(name) => Gpu::matching(&name),
            Err(_) => Gpu::new(),
        })
        .transpose()?;
    if let Some(gpu) = &device {
        fs::write(runner.dir.join("adapter.txt"), gpu.name()).unwrap();
    }
    let gpu = device.as_ref();
    let f64 = args[5..].iter().any(|flag| flag == "f64") && gpu.is_none_or(Gpu::supports_cable_f64);
    use Surrogate::*;
    for shape in [[1, 1, 127], [7, 5, 67], [32, 64, 256], [129, 8, 257]] {
        for kind in ["if", "if_soft", "lif", "lif_soft", "plif"] {
            runner.cell(gpu, kind, shape, Sigmoid { alpha: 4. }, DType::F32)?;
            if f64 {
                runner.cell(gpu, kind, shape, Sigmoid { alpha: 4. }, DType::F64)?;
            }
            if gpu.is_some_and(Gpu::supports_f16) && matches!(kind, "if" | "lif" | "plif") {
                runner.cell(gpu, kind, shape, Sigmoid { alpha: 4. }, DType::F16)?;
            }
        }
    }
    for (idx, s) in [
        DeterministicPass,
        SuperSpike { alpha: 2.5 },
        Rect { alpha: 2. },
        Sigmoid { alpha: 4. },
        ATan { alpha: 3. },
        DSpike { alpha: 2. },
        PiecewiseQuadratic { alpha: 2. },
        PiecewiseExp { alpha: 3.5 },
        SoftSign { alpha: 4. },
        NonzeroSignLogAbs { alpha: 2.5 },
        Erf { alpha: 4. },
        NormalizedPiecewiseLeakyRelu {
            width: 0.5,
            leak: -0.125,
        },
        Surrogate::squarewave_fourier_series(4, 4.)?,
        S2nn {
            alpha: 3.,
            beta: 0.75,
        },
        QPseudoSpike { alpha: 2.5 },
        LeakyKRelu {
            leak: -0.25,
            k: 0.125,
        },
        FakeNumericalGradient { alpha: 10. },
        LogTailedRelu { alpha: 0.125 },
    ]
    .into_iter()
    .enumerate()
    {
        runner.cell(gpu, &format!("surr{idx}"), [1, 32, 127], s, DType::F32)?;
    }
    runner.chunks(gpu, DType::F32)?;
    if f64 {
        runner.chunks(gpu, DType::F64)?;
    }
    runner.temporal(gpu)?;
    for kind in ["if", "lif", "plif"] {
        runner.trajectory(gpu, kind, DType::F32)?;
        if f64 {
            runner.trajectory(gpu, kind, DType::F64)?;
        }
    }
    for dims in [[4, 4, 16, 32, 8], [16, 16, 128, 256, 32]] {
        for parametric in [false, true] {
            runner.train_network(gpu, dims, parametric)?;
        }
    }
    for gap in [1024, 64, 8, 2] {
        runner.sparse(gpu, false, gap)?;
        runner.sparse(gpu, true, gap)?;
    }
    Ok(())
}
