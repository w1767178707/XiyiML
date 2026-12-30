use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{self, Module},
    optim::{Adam, AdamConfig, Optimizer},
    random::Rng,
    snn::{
        NeuronConfig,
        layer::Dropout,
        online::{OnlineLif, OtttSequential},
    },
};
use xiyiml_gpu::{Gpu, GpuTrainingState, Target};

fn network(seed: u64) -> Result<OtttSequential> {
    let rng = &mut Rng::new(seed);
    let lif = OnlineLif::ottt(
        2.5,
        true,
        NeuronConfig {
            threshold: 0.26,
            ..Default::default()
        },
    )?;
    let net = OtttSequential::new()
        .add(nn::Linear::new(4, 6, true, rng)?)
        .add(lif)
        .add(Dropout::new(0.17, 52)?)
        .add(nn::Linear::new(6, 3, true, rng)?);
    net.to_dtype(DType::F32)?;
    Ok(net)
}

fn close(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    for (i, (x, y)) in a.data().into_iter().zip(b.data()).enumerate() {
        assert!(
            (x - y).abs() < 2e-5 * (1. + x.abs()),
            "index {i}: {x} != {y}"
        );
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn adam_accumulation_is_atomic_and_resumes_locked_stream() -> Result<()> {
    let gpu = Gpu::new()?;
    let net = network(45)?;
    let cpu = network(45)?;
    let other = network(7)?;
    let config = AdamConfig {
        amsgrad: true,
        weight_decay: 0.01,
        decoupled_weight_decay: true,
        learning_rate: 0.004,
        ..Default::default()
    };
    let mut reference = Adam::with_config(cpu.trainable_parameters()?, config.clone())?;
    let mut model = gpu.accelerate_ottt(&net)?;
    let mut opt = model.adam(config)?;
    let mut alt = gpu.accelerate_ottt(&other)?;
    let mut resumed = alt.adam(AdamConfig::default())?;
    let frame = Tensor::from_f32_slice(&[0.5, 1., -0.25, 0.75, 1.5, 0.2, -1., 2.], &[2, 4])?;
    let y = Tensor::from_f32_slice(&[1., 0., 0., 0., 1., 0.], &[2, 3])?;
    let (gx, gy) = (gpu.upload(&frame)?, gpu.upload(&y)?);
    let mut carry = None;
    let mut total = 0.;
    let mut predictions = Vec::new();
    for _ in 0..2 {
        let (out, state) = cpu.single_step_with_state(&frame, carry.as_ref())?;
        let value = loss::mse(&out.output, &y)?;
        total += value.item()?;
        value.backward()?;
        predictions.push(out.output.detach());
        carry = Some(state);
    }
    reference.step()?;
    let start = gpu.transfer_stats();
    let target = Target::Mse(&gy);
    assert!(opt.step_targets(&[&gx, &gx], &[target]).is_err());
    assert!(
        opt.step_targets(&[&gx, &gx], &[target, Target::Mse(&gx)])
            .is_err()
    );
    assert_eq!(opt.steps(), 0);
    let aborted = gpu.transfer_stats().since(start);
    assert_eq!((aborted.uploaded_bytes, aborted.submissions), (0, 0));
    let (value, outputs) = opt.step_targets(&[&gx, &gx], &[target; 2])?;
    let delta = gpu.transfer_stats().since(start);
    assert_eq!(
        (
            delta.uploaded_bytes,
            delta.downloaded_bytes,
            delta.waits,
            delta.submissions
        ),
        // Adam uploads its 12-word scalar schedule once per update.
        (12 * 4, 0, 0, 1)
    );
    assert_eq!(opt.steps(), 1);
    assert!((value.to_cpu()?.item()? - total).abs() < 2e-5);
    for (a, b) in predictions.iter().zip(&outputs) {
        close(a, &b.to_cpu()?);
    }
    opt.sync_to_cpu()?;
    for (a, b) in cpu.parameters().iter().zip(net.parameters()) {
        close(a, &b);
    }
    let file = std::env::temp_dir().join(format!("xiyi_ottt_adam_{}.nfg", std::process::id()));
    opt.save_checkpoint(
        &file,
        &GpuTrainingState {
            batch: 2,
            ..Default::default()
        },
    )?;
    assert_eq!(resumed.load_checkpoint(&file)?.batch, 2);
    std::fs::remove_file(&file).unwrap();
    assert_eq!(resumed.steps(), 1);
    assert!(resumed.config().amsgrad);
    assert_eq!(resumed.config().learning_rate, opt.config().learning_rate);
    let labels = gpu.class_labels(&[0, 1])?;
    for reset in [false, true] {
        if reset {
            opt.reset();
            resumed.reset();
        }
        let (actual, a) = opt.step(&gx, Target::Resident(&labels))?;
        let (expected, b) = resumed.step(&gx, Target::Classes(&[0, 1]))?;
        close(&actual.to_cpu()?, &expected.to_cpu()?);
        close(&a.to_cpu()?, &b.to_cpu()?);
    }
    assert_eq!(opt.steps(), 3);
    assert_eq!(resumed.steps(), 3);
    opt.sync_to_cpu()?;
    resumed.sync_to_cpu()?;
    for (a, b) in net.parameters().iter().zip(other.parameters()) {
        close(a, &b);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn builtin_sgd_mse_matches_callback() -> Result<()> {
    let gpu = Gpu::new()?;
    let (a, b) = (network(33)?, network(33)?);
    let mut first = gpu.accelerate_ottt(&a)?;
    let mut second = gpu.accelerate_ottt(&b)?;
    let x = gpu.upload(&Tensor::from_f32_slice(&[0.5, 1., -0.25, 0.75], &[1, 4])?)?;
    let target = gpu.upload(&Tensor::from_f32_slice(&[0.1, 0.5, 1.], &[1, 3])?)?;
    let (v1, y1) = first.step(&x, Target::Mse(&target), 0.01)?;
    let (v2, y2) = second.step_with_loss(&x, 0.01, |y| {
        let err = y.sub(&target)?;
        Ok((
            err.mul(&err)?.sum()?.affine(1. / 3., 0.)?,
            err.affine(2. / 3., 0.)?,
        ))
    })?;
    close(&v1.to_cpu()?, &v2.to_cpu()?);
    close(&y1.to_cpu()?, &y2.to_cpu()?);
    first.sync_to_cpu()?;
    second.sync_to_cpu()?;
    for (x, y) in a.parameters().iter().zip(b.parameters()) {
        close(x, &y);
    }
    Ok(())
}
