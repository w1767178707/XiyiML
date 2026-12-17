use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{self, ForwardGraph, Module, Sequential},
    no_grad,
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Accelerate, Gpu, Target, TransferStats};

fn sample(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 11) % 31) as f32 / 20. - 0.7)
            .collect(),
        shape.to_vec(),
    )
}

#[derive(Debug)]
struct Branched(nn::Linear, nn::Linear);
impl Module for Branched {
    fn forward_graph(&self) -> Result<Option<ForwardGraph<'_>>> {
        let mut g = ForwardGraph::new();
        let a = g.apply(g.input(), &self.0)?;
        let b = g.apply(a, &nn::Sigmoid)?;
        let c = g.mul(a, b)?;
        let avg = g.mean_dim(c, 1, false)?;
        let sum = g.sum_dim(c, 1, false)?;
        let gate = g.mean_dim(avg, -1, true)?;
        let gate = g.affine(gate, 0.3, 2.)?;
        let scaled = g.div(avg, gate)?;
        let plus = g.add(scaled, sum)?;
        let diff = g.sub(plus, avg)?;
        let z = g.concat(diff, avg, 1)?;
        let tr = g.transpose(z, 0, 1)?;
        let m = g.matmul(z, tr)?;
        let t = g.reshape(m, &[-1, 4])?;
        g.apply(t, &self.1)?;
        Ok(Some(g))
    }
    fn parameters(&self) -> Vec<Tensor> {
        [self.0.parameters(), self.1.parameters()].concat()
    }
}

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 4e-5 * (1. + x.abs()), "{x} != {y}");
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn nested_branches_and_parameter_updates() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(4);
    let net = Sequential::new()
        .add(Branched(
            nn::Linear::new(3, 5, true, &mut rng)?,
            nn::Linear::new(4, 3, true, &mut rng)?,
        ))
        .add(nn::Tanh);
    net.to_dtype(DType::F32)?;
    let mut fast = net.accelerate(&gpu)?;
    assert!(fast.supports_training());
    let x = sample(&[4, 2, 3])?;
    let labels = [2, 0, 1, 0];
    let gx = gpu.upload(&x)?;
    let gy = gpu.class_labels(&labels)?;
    let mut opt = Sgd::new(net.parameters(), 0.01)?;
    for _ in 0..3 {
        opt.zero_grad();
        let y = net.forward(&x)?;
        let cost = loss::cross_entropy(&y, &labels)?;
        cost.backward()?;
        opt.step()?;
        let start = gpu.transfer_stats();
        let loss = fast.step(&gx, Target::Resident(&gy), 0.01)?;
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                submissions: 1,
                ..Default::default()
            }
        );
        close(&cost.data(), &loss.to_cpu()?.data());
    }
    let y = no_grad(|| net.forward(&x))?;
    let start = gpu.transfer_stats();
    assert_eq!(fast.classify(&gx)?, y.argmax(1)?);
    assert_eq!(
        gpu.transfer_stats().since(start),
        TransferStats {
            downloaded_bytes: 16,
            submissions: 1,
            waits: 1,
            uploaded_bytes: 0
        }
    );
    close(&y.data(), &fast.predict(&x)?.data());
    let expected: Vec<_> = net.parameters().iter().map(Tensor::data).collect();
    fast.sync_to_cpu()?;
    for (p, r) in net.parameters().iter().zip(expected) {
        close(&p.data(), &r);
    }
    Ok(())
}

#[derive(Debug)]
struct Twice;
impl Module for Twice {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.scale(2.)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn host_boundaries_and_device_indices() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = sample(&[4, 7])?;
    let host = Sequential::new().add(Twice).add(Twice);
    let start = gpu.transfer_stats();
    close(
        &gpu.hybrid(&host)?.predict(&x)?.data(),
        &host.forward(&x)?.data(),
    );
    assert_eq!(gpu.transfer_stats().since(start), TransferStats::default());
    let mixed = Sequential::new().add(Twice).add(nn::Relu).add(Twice);
    let start = gpu.transfer_stats();
    close(
        &gpu.hybrid(&mixed)?.predict(&x)?.data(),
        &mixed.forward(&x)?.data(),
    );
    assert_eq!(
        gpu.transfer_stats().since(start),
        TransferStats {
            uploaded_bytes: 112,
            downloaded_bytes: 112,
            submissions: 1,
            waits: 1
        }
    );
    let x = Tensor::from_f32_values(vec![1., 4., 4., -1., f32::NAN, 9., 2., 2., 1.], vec![3, 3])?;
    let gx = gpu.upload(&x)?;
    for axis in 0..2 {
        assert_eq!(gx.argmax(axis)?, x.argmax(axis)?);
        assert_eq!(
            gx.argmin(axis)?,
            x.argmin(axis as isize, false)?
                .data()
                .into_iter()
                .map(|i| i as usize)
                .collect::<Vec<_>>()
        );
    }
    assert!(gx.argmax(2).is_err());
    assert!(gx.narrow(1, usize::MAX, 3).is_err());
    assert!(gx.concat(&gx, 2).is_err());
    assert!(gx.reshape_infer(&[-1, -1]).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn resident_epoch_tail_and_invalid_labels() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(24);
    let model = Sequential::new()
        .add(nn::Flatten::new(1))
        .add(nn::Linear::new(6, 7, true, &mut rng)?)
        .add(nn::Silu)
        .add(nn::Linear::new(7, 3, true, &mut rng)?);
    model.to_dtype(DType::F32)?;
    let mut device = model.accelerate(&gpu)?;
    let x = sample(&[8, 2, 3])?;
    let classes = [2, 0, 1, 1, 2, 1, 0, 0];
    let data = gpu.samples(&x, &classes)?;
    assert_eq!(data.sample_shape(), &[2, 3]);
    let order = [7, 4, 4, 2, 0, 3, 5, 1, 6, 3, 5, 2, 1];
    let batches = data.batches(&order, 3)?;
    assert!(data.batches(&order, 0).is_err());
    assert!(data.batches(&[8], 2).is_err());
    let mut opt = Sgd::new(model.parameters(), 0.01)?;
    for _ in 0..2 {
        let mut mean = 0.;
        for rows in order.chunks(3) {
            opt.zero_grad();
            let batch = x.index_select(0, rows)?;
            let y = rows.iter().map(|&i| classes[i]).collect::<Vec<_>>();
            let loss = loss::cross_entropy(&model.forward(&batch)?, &y)?;
            loss.backward()?;
            opt.step()?;
            mean += loss.item()? * rows.len() as f64 / order.len() as f64;
        }
        let start = gpu.transfer_stats();
        let result = batches.train_epoch(&mut device, 0.01)?;
        let stats = gpu.transfer_stats().since(start);
        assert_eq!(
            stats,
            TransferStats {
                uploaded_bytes: 0,
                downloaded_bytes: 20,
                waits: 1,
                submissions: 1
            }
        );
        close(&[mean], &[result]);
        let expected = no_grad(|| model.forward(&x.index_select(0, &order)?))?;
        close(
            &expected.data(),
            &batches.predict(&device)?.to_cpu()?.data(),
        );
    }
    let original = device.predict(&x)?;
    let mut bad = classes;
    bad[1] = 10;
    assert!(
        device
            .train_epoch(&gpu.samples(&x, &bad)?, &order, 3, 0.01)
            .is_err()
    );
    assert_eq!(original.data(), device.predict(&x)?.data());
    let start = gpu.transfer_stats();
    device.train_batch(&x, &classes, 0.01)?;
    assert_eq!(
        gpu.transfer_stats().since(start),
        TransferStats {
            uploaded_bytes: 224,
            downloaded_bytes: 4,
            submissions: 1,
            waits: 1
        }
    );
    Ok(())
}
