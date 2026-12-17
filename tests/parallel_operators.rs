use std::{net::TcpListener, process::Command, time::Duration};
use xiyiml::{
    DType, Result, Tensor,
    nn::{
        self, BatchNorm1d, CpuProcessGroup, DataParallel, DistributedDataParallel, Linear, Module,
        SyncBatchNorm,
    },
    random::Rng,
};

fn reference(name: &str) -> Vec<f64> {
    include_str!("fixtures/parallel_cpu.txt")
        .lines()
        .chain(include_str!("fixtures/parallel_gloo.txt").lines())
        .find_map(|line| {
            let (key, values) = line.split_once(' ')?;
            (key == name).then(|| {
                values
                    .split_whitespace()
                    .map(|v| v.parse().unwrap())
                    .collect()
            })
        })
        .unwrap()
}
fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 2e-12, "{a} vs {b}");
    }
}
fn linear() -> Result<Linear> {
    Linear::new(2, 2, true, &mut Rng::new(19))
}

#[test]
fn cpu_replica_gradients_match_pytorch() -> Result<()> {
    let model = linear()?;
    model.weight.assign(&[2., -0.5, -1., 3.])?;
    model.bias.as_ref().unwrap().assign(&[0.25, -0.75])?;
    let model = DataParallel::new(model, 3, linear)?;
    let x = Tensor::parameter(
        vec![1., -2., 0.5, 3., -1., 0.25, 2.5, 1., 4., -1.],
        vec![5, 2],
    )?;
    let y = model.forward(&x)?;
    close(&y.data(), &reference("linear_y"));
    let dy = (1..=10).map(|i| i as f64 / 8.).collect::<Vec<_>>();
    for k in [1., 2.] {
        y.backward_with_grad(&dy)?;
        close(
            &x.grad().unwrap(),
            &reference("linear_dx")
                .iter()
                .map(|v| k * v)
                .collect::<Vec<_>>(),
        );
        close(
            &model.module.weight.grad().unwrap(),
            &reference("linear_dw")
                .iter()
                .map(|v| k * v)
                .collect::<Vec<_>>(),
        );
        close(
            &model.module.bias.as_ref().unwrap().grad().unwrap(),
            &reference("linear_db")
                .iter()
                .map(|v| k * v)
                .collect::<Vec<_>>(),
        );
    }
    let inference =
        xiyiml::no_grad(|| nn::functional::data_parallel(&model.module, &x, 2, linear))?;
    close(&inference.data(), &reference("linear_y"));
    assert!(!inference.requires_grad());
    Ok(())
}

#[test]
fn replicas_refresh_matmul_precision_independently_of_linear() -> Result<()> {
    use xiyiml::cpu::{self, MatmulPrecision};

    #[derive(Debug)]
    struct Projection;
    impl Module for Projection {
        fn forward(&self, input: &Tensor) -> Result<Tensor> {
            assert_eq!(cpu::linear_precision(), cpu::LinearPrecision::Float64);
            input.matmul(&Tensor::from_f32_values(vec![1.; 64 * 64], vec![64, 64])?)
        }
        fn parameters(&self) -> Vec<Tensor> {
            Vec::new()
        }
        fn reusable_inference_replica(&self) -> bool {
            true
        }
    }

    let model = DataParallel::new(Projection, 2, || Ok(Projection))?;
    let mut row = [0.; 64];
    row[..3].copy_from_slice(&[16_777_216., 1., -16_777_216.]);
    let x = Tensor::from_f32_values(row.repeat(32), vec![32, 64])?;
    x.set_requires_grad(true)?;
    let run = |precision| cpu::with_matmul_precision(precision, || model.forward(&x));
    let training = run(MatmulPrecision::Float32)?;
    assert_eq!(training.data(), vec![0.; 32 * 64]);
    training.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), vec![64.; 32 * 64]);
    xiyiml::no_grad(|| {
        for (policy, expected) in [
            (MatmulPrecision::Float64, 1.),
            (MatmulPrecision::Float32, 0.),
            (MatmulPrecision::Float64, 1.),
        ] {
            assert_eq!(run(policy)?.data(), vec![expected; 32 * 64]);
        }
        Ok(())
    })
}

#[test]
fn replicas_use_distinct_os_threads_and_inherit_cpu_policies() -> Result<()> {
    use std::{
        collections::HashSet,
        sync::{Arc, Mutex},
        thread,
    };
    use xiyiml::cpu::{self, LinearPrecision};
    #[derive(Debug)]
    struct Probe {
        linear: Linear,
        threads: Arc<Mutex<HashSet<thread::ThreadId>>>,
        budget: usize,
    }
    impl Module for Probe {
        fn forward(&self, input: &Tensor) -> Result<Tensor> {
            assert_eq!(nn::sdpa_backend(), nn::SdpaBackend::Math);
            assert_eq!(cpu::num_threads(), self.budget);
            self.threads.lock().unwrap().insert(thread::current().id());
            self.linear.forward(input)
        }
        fn parameters(&self) -> Vec<Tensor> {
            self.linear.parameters()
        }
    }
    let ids = Arc::new(Mutex::new(HashSet::new()));
    let budget = (cpu::num_threads() / 3).max(1);
    let make = {
        let ids = ids.clone();
        move || {
            Ok(Probe {
                linear: Linear::new(3, 3, true, &mut Rng::new(41))?,
                threads: ids.clone(),
                budget,
            })
        }
    };
    let model = DataParallel::new(make()?, 3, make)?;
    model.to_dtype(DType::F32)?;
    model.module.linear.weight.assign(&[1.0; 9])?;
    model
        .module
        .linear
        .bias
        .as_ref()
        .unwrap()
        .assign(&[2.0; 3])?;
    let x = Tensor::new_with_dtype(
        [16_777_216.0, 1.0, -16_777_216.0].repeat(3),
        [3, 3],
        DType::F32,
    )?;
    x.set_requires_grad(true)?;
    let y = cpu::with_linear_precision(LinearPrecision::Float32, || {
        nn::with_sdpa_backend(nn::SdpaBackend::Math, || model.forward(&x))
    })?;
    assert_eq!(y.data(), vec![2.; 9]);
    y.backward_with_grad(&[16_777_216.0, 1.0, -16_777_216.0].repeat(3))?;
    assert_eq!(x.grad().unwrap(), vec![0.; 9]);
    let workers = ids.lock().unwrap();
    assert_eq!(workers.len(), 3);
    assert!(!workers.contains(&thread::current().id()));
    Ok(())
}

#[test]
fn typed_scatter_gather_preserves_integer_and_floating_bits_and_parameter_updates() -> Result<()> {
    let identity = DataParallel::new(nn::Identity, 3, || Ok(nn::Identity))?;
    let ints = Tensor::from_i64(vec![i64::MIN, i64::MAX, 1 << 58, (1 << 58) + 1], [2, 2])?
        .transpose(0, 1)?;
    assert_eq!(identity.forward(&ints)?.data_i64()?, ints.data_i64()?);
    let mask = Tensor::from_bool(vec![true, false, false, true], [4])?;
    assert_eq!(identity.forward(&mask)?.data_bool()?, mask.data_bool()?);
    let x = Tensor::from_f32_bits(vec![0x7f800001, 0x80000000, 0x7fc01234], [3])?;
    assert_eq!(identity.forward(&x)?.data_f32_bits()?, x.data_f32_bits()?);
    let make = || nn::Embedding::new(3, 1, &mut Rng::new(2))?.max_norm(1.0, 2.0);
    let model = DataParallel::new(make()?, 2, make)?;
    model.module.weight.assign(&[3.0, 4.0, 5.0])?;
    let indices = Tensor::from_i64(vec![0, 1, 2], [3])?;
    let y = model.forward(&indices)?;
    let updated = model.module.weight.data();
    close(&updated[..2], &y.data()[..2]);
    assert_eq!(updated[2], 5.);
    y.sum()?.backward()?;
    close(&model.module.weight.grad().unwrap(), &[1.; 3]);
    Ok(())
}

#[test]
fn single_rank_syncnorm_matches_local_gradients_and_curvature() -> Result<()> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let group = CpuProcessGroup::from_listener(listener, 1, Duration::from_secs(1))?;
    let sync = SyncBatchNorm::new(2, 1e-3, None, group)?;
    let norm = nn::BatchNorm2d::with_momentum(2, 1e-3, None)?;
    let x = Tensor::parameter(vec![2., 1., 3., 4., 1., 2., 7., 5.], [2, 2, 1, 2])?;
    let direction = Tensor::new(vec![0., 1., -2., 1., 4., -5., 1., 0.], x.shape())?;
    for _ in 0..2 {
        let a = sync.forward(&x)?;
        let b = norm.forward(&x)?;
        close(&a.data(), &b.data());
        close(
            &a.mul(&direction)?.sum()?.hvp(&x, &direction, false)?.data(),
            &b.mul(&direction)?.sum()?.hvp(&x, &direction, false)?.data(),
        );
    }
    for (key, v) in sync.named_buffers() {
        close(&v.data(), &norm.state_dict()[&key].data());
    }
    Ok(())
}

#[test]
fn primary_replica_buffers_and_eval_mode() -> Result<()> {
    let make = || BatchNorm1d::new(1, 1e-5, 1.0);
    let mut model = DataParallel::new(make()?, 2, make)?;
    let x = Tensor::new(vec![1., 3., 10., 14.], vec![4, 1])?;
    model.forward(&x)?;
    close(&model.module.running_mean.data(), &[2.0]);
    close(&model.module.running_var.data(), &[2.0]);
    assert_eq!(model.module.num_batches_tracked.data_i64()?, vec![1]);
    model.eval();
    close(
        &model.forward(&x)?.data(),
        &model.module.forward(&x)?.data(),
    );
    assert_eq!(model.module.num_batches_tracked.data_i64()?, vec![1]);
    Ok(())
}

#[test]
fn replicas_preserve_autocast_and_independent_replayable_rng() -> Result<()> {
    let model = DataParallel::new(linear()?, 2, linear)?;
    model.to_dtype(DType::F32)?;
    let x = Tensor::full(&[4, 2], 2.0, DType::F32)?;
    xiyiml::amp::autocast(Default::default(), || {
        let y = model.forward(&x)?;
        assert_eq!(y.dtype(), DType::BF16);
        assert_eq!(y.data(), model.module.forward(&x)?.data());
        Ok(())
    })?;
    let make = || nn::Dropout::new(0.5, 418);
    let model = DataParallel::new(make()?, 2, make)?;
    let original = model.rng_states();
    let x = Tensor::ones(&[2, 64])?;
    let first = model.forward(&x)?.data();
    assert_ne!(first[..64], first[64..]);
    assert_ne!(first, model.forward(&x)?.data());
    model.load_rng_states(&original)?;
    assert_eq!(first, model.forward(&x)?.data());
    Ok(())
}

#[derive(Debug)]
struct Conditional {
    weight: Tensor,
    never: Tensor,
}

#[derive(Debug)]
struct Reordered {
    scale: Tensor,
    shift: Tensor,
    reversed: bool,
}

impl Reordered {
    fn new(reversed: bool) -> Result<Self> {
        Ok(Self {
            scale: Tensor::parameter(vec![2.], [])?,
            shift: Tensor::parameter(vec![3.], [])?,
            reversed,
        })
    }
}

impl Module for Reordered {
    fn parameters(&self) -> Vec<Tensor> {
        let mut params = vec![self.scale.clone(), self.shift.clone()];
        if self.reversed {
            params.reverse();
        }
        params
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![
            ("scale".into(), self.scale.clone()),
            ("shift".into(), self.shift.clone()),
        ]
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.mul(&self.scale)?.add(&self.shift)
    }
}

#[test]
fn replica_gradients_follow_registered_names() -> Result<()> {
    let model = DataParallel::new(Reordered::new(false)?, 2, || Reordered::new(true))?;
    model
        .forward(&Tensor::new(vec![3., 5.], [2])?)?
        .sum()?
        .backward()?;
    close(&model.module.scale.grad().unwrap(), &[8.]);
    close(&model.module.shift.grad().unwrap(), &[2.]);
    Ok(())
}

#[test]
fn inference_workers_reuse_replicas_and_refresh_on_state_changes() -> Result<()> {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let created = Arc::new(AtomicUsize::new(0));
    let factory = {
        let created = created.clone();
        move || {
            created.fetch_add(1, Ordering::Relaxed);
            linear()
        }
    };
    let mut model = DataParallel::new(linear()?, 2, factory)?;
    let x = Tensor::ones(&[5, 2])?;
    for _ in 0..2 {
        let y = xiyiml::no_grad(|| model.forward(&x))?;
        assert_eq!(y.data(), model.module.forward(&x)?.data());
        assert!(!y.requires_grad());
        assert_eq!(created.load(Ordering::Relaxed), 2);
    }
    model.module.weight.assign(&[3.; 4])?;
    let y = xiyiml::no_grad(|| model.forward(&x))?;
    assert_eq!(y.data(), model.module.forward(&x)?.data());
    assert_eq!(created.load(Ordering::Relaxed), 4);
    let replacement = Tensor::parameter(vec![7.; 4], [2, 2])?;
    replacement.assign(&[9.; 4])?;
    assert_eq!(replacement.version(), model.module.weight.version());
    model.module.weight = replacement;
    let y = xiyiml::no_grad(|| model.forward(&x))?;
    assert_eq!(y.data(), model.module.forward(&x)?.data());
    assert_eq!(created.load(Ordering::Relaxed), 6);
    model.to_dtype(DType::F32)?;
    let x = x.to_dtype(DType::F32)?;
    let y = xiyiml::no_grad(|| model.forward(&x))?;
    assert_eq!(y.dtype(), DType::F32);
    let y = xiyiml::no_grad(|| xiyiml::amp::autocast(Default::default(), || model.forward(&x)))?;
    assert_eq!(y.dtype(), DType::BF16);
    assert_eq!(created.load(Ordering::Relaxed), 8);
    assert!(xiyiml::no_grad(|| model.forward(&Tensor::ones(&[5, 3])?)).is_err());
    let y = xiyiml::no_grad(|| model.forward(&x))?;
    assert_eq!(y.data(), model.module.forward(&x)?.data());
    assert_eq!(created.load(Ordering::Relaxed), 10);
    model.forward(&x)?.sum()?.backward()?;
    assert_eq!(model.module.weight.grad().unwrap(), vec![5.; 4]);
    assert_eq!(created.load(Ordering::Relaxed), 12);
    Ok(())
}

#[test]
fn empty_shards_preserve_extreme_shapes_including_forward_and_backward() -> Result<()> {
    use xiyiml::data::{OwnedTensor, OwnedTensorDataset, ThreadDataset};
    let shape = [4, usize::MAX, 2, 0];
    let x = Tensor::new(vec![], shape)?;
    x.set_requires_grad(true)?;
    let owned = OwnedTensor::from_tensor(&x)?;
    let data = OwnedTensorDataset::new(owned.clone(), owned)?;
    let row = data.get_owned(3, &mut Rng::new(11))?.input.into_tensor()?;
    assert_eq!(row.shape(), shape[1..]);
    let model = DataParallel::new(nn::Identity, 3, || Ok(nn::Identity))?;
    let y = model.forward(&x)?;
    assert_eq!(y.shape(), shape);
    y.backward_with_grad(&[])?;
    assert_eq!(x.grad().unwrap(), Vec::<f64>::new());
    Ok(())
}
impl Module for Conditional {
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone(), self.never.clone()]
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if x.data()[0] < 0. {
            Ok(x.clone())
        } else {
            x.mul(&self.weight)
        }
    }
}

fn rank_suite(group: CpuProcessGroup) -> Result<()> {
    let rank = group.rank();
    let ordered = DistributedDataParallel::new(Reordered::new(rank != 0)?, group.clone())?;
    ordered
        .forward(&Tensor::scalar(if rank == 0 { 3. } else { 5. }))?
        .backward()?;
    ordered.sync_gradients()?;
    close(&ordered.module.scale.grad().unwrap(), &[4.]);
    close(&ordered.module.shift.grad().unwrap(), &[1.]);
    let sum = group.all_reduce_sum(&[rank as f64 + 1., 4.])?;
    close(&sum, &[3., 8.]);
    let linear = Linear::new(1, 1, false, &mut Rng::new(4))?;
    linear.weight.assign(&[2. + rank as f64])?;
    let ddp = DistributedDataParallel::new(linear, group.clone())?;
    let data = if rank == 0 { vec![3., 5.] } else { vec![-2.] };
    let batch = Tensor::new(data.clone(), vec![data.len(), 1])?;
    ddp.forward(&batch)?.sum()?.backward()?;
    ddp.sync_gradients()?;
    close(&ddp.module.weight.grad().unwrap(), &reference("gloo_dw"));
    {
        use xiyiml::optim::{Optimizer, Sgd};
        Sgd::new(ddp.parameters(), 0.25)?.step()?;
    }
    close(&ddp.module.weight.data(), &reference("gloo_weight"));
    let local = Conditional {
        weight: Tensor::parameter(vec![2. + rank as f64], vec![1])?,
        never: Tensor::parameter(vec![10. + rank as f64], vec![1])?,
    };
    let model = DistributedDataParallel::new(local, group.clone())?;
    close(&model.module.weight.data(), &[2.]);
    close(&model.module.never.data(), &[10.]);
    let x = Tensor::parameter(vec![if rank == 0 { 4. } else { -1. }], vec![1])?;
    model.forward(&x)?.backward()?;
    model.sync_gradients()?;
    close(&model.module.weight.grad().unwrap(), &[2.]);
    assert!(model.module.never.grad().is_none());
    {
        use xiyiml::optim::{Optimizer, Sgd};
        let mut optimizer = Sgd::new(model.parameters(), 0.25)?;
        optimizer.step()?;
        close(&model.module.weight.data(), &[1.5]);
        close(&model.module.never.data(), &[10.]);
    }

    let mut norm = DistributedDataParallel::new(
        SyncBatchNorm::new(2, 1e-5, Some(0.25), group.clone())?,
        group.clone(),
    )?;
    let all = [1., 2., 3., -1., 7., 4.];
    let cotangent = [1., -2., 0.25, 3., -0.75, 1.];
    let range = if rank == 0 { 0..2 } else { 2..6 };
    let input = Tensor::parameter(all[range.clone()].to_vec(), vec![range.len() / 2, 2])?;
    let y = norm.forward(&input)?;
    close(&y.data(), &reference("bn_y")[range.clone()]);
    y.backward_with_grad(&cotangent[range.clone()])?;
    close(&input.grad().unwrap(), &reference("bn_dx")[range.clone()]);
    norm.sync_gradients()?;
    for (name, p) in norm.named_parameters() {
        let key = if name == "weight" { "bn_dw" } else { "bn_db" };
        close(
            &p.grad().unwrap(),
            &reference(key).iter().map(|v| v / 2.).collect::<Vec<_>>(),
        );
    }
    for (name, p) in norm.named_buffers() {
        match name.as_str() {
            "running_mean" => close(&p.data(), &reference("bn_mean")),
            "running_var" => close(&p.data(), &reference("bn_var")),
            "num_batches_tracked" => assert_eq!(p.data_i64()?, vec![1]),
            _ => panic!("unexpected buffer"),
        }
    }
    norm.eval();
    close(&norm.forward(&input)?.data(), &reference("bn_eval")[range]);

    let norm = SyncBatchNorm::new(1, 1e-5, None, group.clone())?.affine(false);
    norm.to_dtype(DType::F32)?;
    let values = if rank == 0 { vec![] } else { vec![1., 3.] };
    let x = Tensor::new_with_dtype(values.clone(), vec![values.len(), 1, 1], DType::F32)?;
    x.set_requires_grad(true)?;
    let y = norm.forward(&x)?;
    y.backward_with_grad(&vec![1.; values.len()])?;
    assert_eq!(x.grad().unwrap(), vec![0.; values.len()]);
    let state = norm.state_dict();
    close(&state["running_mean"].data(), &[2.]);
    close(&state["running_var"].data(), &[2.]);
    // A mismatch invalidates the group and wakes ranks waiting for the other end.
    assert!(group.all_reduce_sum(&vec![1.; rank + 1]).is_err());
    assert!(group.all_reduce_sum(&[]).is_err());
    Ok(())
}

#[test]
fn distributed_worker() -> Result<()> {
    if let Ok(addr) = std::env::var("XIYIML_TEST_RANK_ZERO_ADDR") {
        let group = CpuProcessGroup::connect(addr.parse().unwrap(), 1, 2, Duration::from_secs(12))?;
        rank_suite(group)?;
    }
    Ok(())
}

#[test]
fn two_process_tcp_training_matches_pytorch_full_batch() -> Result<()> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let child = Command::new(std::env::current_exe()?)
        .args(["--exact", "distributed_worker", "--nocapture"])
        .env(
            "XIYIML_TEST_RANK_ZERO_ADDR",
            listener.local_addr()?.to_string(),
        )
        .spawn()?;
    let result =
        CpuProcessGroup::from_listener(listener, 2, Duration::from_secs(12)).and_then(rank_suite);
    let finished = child.wait_with_output()?;
    assert!(
        finished.status.success(),
        "CPU rank one failed: {:?}",
        finished.status
    );
    result
}
