use std::{net::TcpListener, time::Duration};
use xiyiml::{
    DType, Result, Tensor,
    nn::{CpuProcessGroup, Dropout, ForwardGraph, Linear, Module, Sequential},
    random::Rng,
};
use xiyiml_gpu::{DataParallel64, Gpu, GpuTensor64};

fn layer(weight: f64) -> Result<Linear> {
    let model = Linear::new(1, 1, true, &mut Rng::new(1))?;
    model.to_dtype(DType::F64)?;
    model.weight.assign(&[weight])?;
    model.bias.as_ref().unwrap().assign(&[0.])?;
    Ok(model)
}
fn column(values: &[f64]) -> Result<Tensor> {
    Tensor::new(values.to_vec(), [values.len(), 1])
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 2e-13 * (1. + b.abs()), "{a} != {b}");
}

#[test]
#[ignore = "requires Vulkan compute with F64"]
fn uneven_batches_and_multi_output_graph() -> Result<()> {
    let devices = [Gpu::new()?, Gpu::new()?];
    let first = &devices[0];
    let w = 2.000000000123456;
    let m = layer(w)?;
    assert!(DataParallel64::new(&m, &[]).is_err());
    assert!(DataParallel64::new(&m, &[first.clone(), first.clone()]).is_err());
    let stochastic = Sequential::new().add(layer(w)?).add(Dropout::new(0.4, 88)?);
    assert!(DataParallel64::new(&stochastic, &devices).is_err());
    let mut r = DataParallel64::new(&m, &devices)?;
    let a = first.upload_f64(&column(&[1., 2.])?)?;
    let b = devices[1].upload_f64(&column(&[3.])?)?;
    assert!(r.forward_shards(&[&b, &a]).is_err());
    let ys = r.forward_shards(&[&a, &b])?;
    assert_eq!(ys[0].to_cpu()?.data(), [w, 2. * w]);
    close(ys[1].to_cpu()?.item()?, 3. * w);
    let x = column(&[1., 2., 4.])?;
    let y = column(&[1., 2., 0.])?;
    assert!(
        r.train_mse_batch(&x, &column(&[1., 2., f64::NAN])?, 0.05)
            .is_err()
    );
    let loss = r.train_mse_batch(&x, &y, 0.05)?;
    close(loss, (5. * (w - 1.).powi(2) + 16. * w * w) / 3.);
    let expected_w = w - 0.1 * (5. * (w - 1.) + 16. * w) / 3.;
    let expected_b = -0.1 * (3. * (w - 1.) + 4. * w) / 3.;
    for i in 0..2 {
        let actual = r.predict(i, &column(&[0., 1.])?)?.data();
        close(actual[0], expected_b);
        close(actual[1], expected_w + expected_b);
    }
    close(m.weight.item()?, w);
    r.sync_to_cpu()?;
    close(m.weight.item()?, expected_w);
    let model = layer(1.)?;
    model.bias.as_ref().unwrap().set_requires_grad(false)?;
    let graph = ForwardGraph::build_multi(2, |g, x| {
        let a = g.apply(x[0], &model)?;
        Ok(vec![a, g.mul(a, x[1])?])
    })?;
    let mut r = DataParallel64::from_graph(&graph, &devices)?;
    let a = first.upload_f64(&column(&[1., 2.])?)?;
    let b = devices[1].upload_f64(&column(&[3.])?)?;
    let batch: [&[&GpuTensor64]; 2] = [&[&a, &a], &[&b, &b]];
    let loss = r.step_with_loss(&batch, 0.01, |_, y| {
        let n = y[0].numel();
        Ok((
            n,
            y[0].square()?.add(&y[1].square()?)?.mean()?,
            y.iter()
                .map(|v| v.scale(2. / n as f64))
                .collect::<Result<Vec<_>>>()?,
        ))
    })?;
    close(loss, 112. / 3.);
    r.sync_to_cpu()?;
    close(model.weight.item()?, 1. - 0.02 * 112. / 3.);
    close(model.bias.as_ref().unwrap().item()?, 0.);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute with F64 and loopback TCP"]
fn process_group_unequal_counts_rejection_and_retry() -> Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let timeout = Duration::from_secs(90);
    let run = |g: CpuProcessGroup| -> Result<Vec<f64>> {
        let rank = g.rank();
        let m = Linear::new(1, 2, false, &mut Rng::new(5))?;
        m.to_dtype(DType::F64)?;
        m.weight.assign(&[rank as f64, -(rank as f64)])?;
        let gpu = Gpu::new()?;
        let mut r = DataParallel64::new(&m, &[gpu])?.with_process_group(g)?;
        assert_eq!(r.process_group().unwrap().rank(), rank);
        let x = if rank == 0 {
            column(&[1., 2.])?
        } else {
            column(&[4.])?
        };
        let mut labels = if rank == 0 { vec![0, 0] } else { vec![2] };
        assert!(r.train_batch(&x, &labels, 0.25).is_err());
        if rank == 1 {
            labels[0] = 1;
        }
        close(r.train_batch(&x, &labels, 0.25)?, 2f64.ln());
        r.sync_to_cpu()?;
        Ok(m.weight.data())
    };
    let peer = std::thread::spawn(move || run(CpuProcessGroup::connect(addr, 1, 2, timeout)?));
    let first = run(CpuProcessGroup::from_listener(listener, 2, timeout)?)?;
    assert_eq!(first, peer.join().unwrap()?);
    close(first[0], -1. / 24.);
    close(first[1], 1. / 24.);
    Ok(())
}
