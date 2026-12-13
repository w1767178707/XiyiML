use xiyiml::{
    DType, Result, Tensor,
    func::functional_call,
    nn::{Module, ModuleExt, Sequential},
    optim::{Optimizer, Sgd},
    random::Rng,
    snn::timing::*,
};
fn param(data: &[f64], shape: &[usize], dtype: DType) -> Result<Tensor> {
    let x = Tensor::new_with_dtype(data.to_vec(), shape, dtype)?;
    x.set_requires_grad(true)?;
    Ok(x)
}
fn compare(name: &str, actual: &[f64], expected: &str, tol: f64) {
    let expected = expected
        .split(',')
        .map(|v| v.parse::<f64>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(actual.len(), expected.len(), "{name}");
    for (j, (&a, b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a == b || (a - b).abs() <= tol * (1. + b.abs()),
            "{name} at {j}: {a} vs {b}"
        );
    }
}
fn check(row: &str, params: &[&Tensor], out: &[Tensor]) -> Result<()> {
    let mut parts = row.split('\t');
    let key = parts.next().unwrap();
    let tol = if params[0].dtype() == DType::F32 {
        2e-4
    } else {
        5e-11
    };
    let mut loss = None::<Tensor>;
    for (i, t) in out.iter().enumerate() {
        compare(key, &t.data(), parts.next().unwrap(), tol);
        if t.dtype().is_floating() {
            let scale = Tensor::new_with_dtype(
                (1..=t.numel()).map(|j| (j * (i + 1)) as f64).collect(),
                t.shape(),
                t.dtype(),
            )?;
            let part = t
                .masked_fill(
                    &Tensor::from_bool(
                        t.data().iter().map(|v| !v.is_finite()).collect(),
                        t.shape(),
                    )?,
                    0.,
                )?
                .mul(&scale)?
                .sum()?;
            loss = Some(match loss {
                None => part,
                Some(v) => v.add(&part)?,
            });
        }
    }
    loss.unwrap().backward()?;
    for x in params {
        compare(
            &format!("{key} gradient"),
            &x.grad().unwrap(),
            parts.next().unwrap(),
            tol,
        );
    }
    assert_eq!(parts.next(), None);
    Ok(())
}
fn triplet(y: SpikeBatch) -> Result<[Tensor; 3]> {
    let ids = |v: &[usize]| Tensor::from_i64(v.iter().map(|&i| i as i64).collect(), [v.len()]);
    Ok([y.times().clone(), ids(y.indices())?, ids(y.offsets())?])
}
#[test]
fn spikingjelly_sparse_outputs_and_full_parameter_gradients() -> Result<()> {
    let fixture = include_str!("fixtures/snn_timing.tsv");
    assert_eq!(fixture.lines().count(), 9);
    for row in fixture.lines() {
        let key = row.split('\t').next().unwrap();
        let dtype = if key.ends_with("64") {
            DType::F64
        } else {
            DType::F32
        };
        if key.starts_with("encode") {
            let x = param(
                &[0., 0.23, 1.2, -30., 0.63, 1., -0.3, 0.15],
                &[2, 2, 2],
                dtype,
            )?;
            let v = |a, b| Tensor::new_with_dtype(vec![a, b], [2], dtype);
            let enc = GaussianTuning::new(&v(0., -1.)?, &v(1., 2.)?, 5, 4.)?;
            check(row, &[&x], &triplet(enc.encode(&x)?)?)?;
        } else if key.starts_with("conv") {
            let t = param(&[0., 0.3, 0.6, 1., 0.7, 1.3], &[6], dtype)?;
            let x = SpikeBatch::new(t.clone(), vec![0, 1, 4, 11, 5, 7], vec![0, 4, 6])?;
            let w = param(
                &[1.25, 0.58, 1.7, 0.2, -0.3, 1.3, 1.15, 0.1],
                &[2, 1, 2, 2],
                dtype,
            )?;
            let y = cubic_conv2d(
                &x,
                &w,
                [3, 4],
                if key == "conv1" { 1 } else { 2 },
                1,
                CubicConfig::new(4.),
            )?;
            check(row, &[&t, &w], &triplet(y)?)?;
        } else {
            let t = param(
                &[0.54, 0.1, 0.54, 3., -1., 1.7, 0., 0.55, 1.62, 7., 1.],
                &[11],
                dtype,
            )?;
            let x = SpikeBatch::new(
                t.clone(),
                vec![1, 2, 0, 2, 1, 2, 0, 1, 1, 0, 1],
                vec![0, 5, 5, 10, 11],
            )?;
            let w = param(
                &[1.51, -0.49, 0.72, 0.55, 1.63, -0.17, -1., 0.35, -0.67],
                &[3, 3],
                dtype,
            )?;
            let y = if key.starts_with("temp") {
                let o = tempotron(
                    &x,
                    &w,
                    TempotronConfig {
                        duration: 5.,
                        tau: 2.3,
                        tau_s: 0.38,
                        threshold: 1.1,
                    },
                )?;
                [o.maximum, o.peak_time, o.spike_time]
            } else if key.starts_with("srm") {
                triplet(srm(
                    &x,
                    &w,
                    SrmConfig {
                        duration: 5.,
                        threshold: 1.1,
                        max_spikes: 32,
                    },
                )?)?
            } else {
                triplet(cubic_srm(
                    &x,
                    &w,
                    CubicConfig {
                        duration: 5.,
                        support: 1.7,
                        threshold: 1.1,
                    },
                )?)?
            };
            check(row, &[&t, &w], &y)?;
        }
    }
    Ok(())
}
#[test]
fn duplicate_times_empty_batches_silent_and_capacity() -> Result<()> {
    let w = param(&[1.], &[1, 1], DType::F64)?;
    let x = SpikeBatch::new(
        Tensor::new(vec![0., 0.], [2])?,
        vec![0, 0],
        vec![0, 0, 2, 2],
    )?;
    let mut c = SrmConfig::new(2.);
    let out = srm(&x, &w, c)?;
    assert_eq!(out.times().data(), [0.5, 1., 1.5, 2.]);
    assert_eq!(out.offsets(), [0, 0, 4, 4]);
    assert_eq!(
        out.first_times(1)?.data(),
        [f64::INFINITY, 0.5, f64::INFINITY]
    );
    c.max_spikes = 3;
    assert!(srm(&x, &w, c).is_err());
    let empty = SpikeBatch::new(Tensor::zeros(&[0])?, vec![], vec![0, 0])?;
    cubic_srm(&empty, &w, CubicConfig::new(2.))?
        .times()
        .sum()?
        .backward()?;
    assert_eq!(w.grad().unwrap(), [0.]);
    let silent = SpikeBatch::from_dense(&Tensor::new(vec![f64::INFINITY], [1, 1])?)?;
    assert_eq!(silent.indices(), []);
    assert_eq!(
        tempotron(&silent, &w, TempotronConfig::new(3.))?
            .maximum
            .data(),
        [0.]
    );
    assert!(SpikeBatch::new(Tensor::zeros(&[2])?, vec![0, 0], vec![0, 2, 1, 2]).is_err());
    assert!(SpikeBatch::new(Tensor::zeros(&[2])?, vec![0, 0], vec![0, 1]).is_err());
    assert!(cubic_conv2d(&x, &w, [2, 2], 1, 0, CubicConfig::new(1.)).is_err());
    Ok(())
}
#[test]
fn tangencies_are_not_crossings_and_tempotron_stops_accepting_events() -> Result<()> {
    let x = SpikeBatch::from_dense(&Tensor::new(vec![0., 1.], [1, 2])?)?;
    let w = param(&[1., 0.], &[1, 2], DType::F64)?;
    assert_eq!(cubic_srm(&x, &w, CubicConfig::new(4.))?.times().numel(), 0);
    let config = TempotronConfig {
        duration: 5.,
        tau: 2.,
        tau_s: 1.,
        threshold: 1.,
    };
    w.assign(&[2., -100.])?;
    let y = tempotron(&x, &w, config)?;
    assert!((y.maximum.item()? - 2.).abs() < 1e-12);
    assert!(y.spike_time.item()? < 1.);
    y.maximum.sum()?.backward()?;
    assert_eq!(w.grad().unwrap()[1], 0.);
    Ok(())
}
#[derive(Debug)]
struct Line;
impl Response for Line {
    fn evaluate(&self, t: f64, _: usize, p: &[f64]) -> (f64, f64) {
        (t * p[0] - p[1], p[0])
    }
    fn derivatives(&self, t: f64, _: usize, _: &[f64], g: &mut [f64]) {
        g.copy_from_slice(&[t, -1.]);
    }
}
#[test]
fn implicit_root_gradient_silent_rows_and_intervals() -> Result<()> {
    let p = param(&[2., 1., 4., 1., 1., 4.], &[3, 2], DType::F64)?;
    let bounds = Tensor::new(vec![0., 0.5, 1., 0., 0.1, 1., 0., 1., 2.], [3, 3])?;
    let y = first_spike_time(Line, &bounds, None, &p)?;
    assert_eq!(y.data(), [0.5, 0.25, f64::INFINITY]);
    y.backward_with_grad(&[1., 2., 1.])?;
    assert_eq!(p.grad().unwrap(), [-0.25, 0.5, -0.125, 0.5, 0., 0.]);
    Ok(())
}
#[test]
fn train_dense_module_and_reload_and_check_functional_replacements() -> Result<()> {
    let build = |seed| -> Result<Sequential> {
        let e = GaussianTuning::new(&Tensor::zeros(&[2])?, &Tensor::ones(&[2])?, 4, 5.)?;
        let m = Tempotron::new(
            8,
            3,
            TempotronConfig::new(6.),
            DType::F64,
            &mut Rng::new(seed),
        )?;
        Ok(Sequential::new().add(e).add(m))
    };
    let net = build(31)?;
    net.parameters()[0].assign(&[0.11; 24])?;
    let mut opt = Sgd::new(net.trainable_parameters()?, 0.001)?;
    let input = Tensor::new(vec![0.1, 0.35, 0.5, 0.27], [2, 2, 1])?;
    let before = net.forward(&input)?;
    before.square()?.sum()?.backward()?;
    opt.step()?;
    let y = net.forward(&input)?;
    assert!(y.sum()?.item()? < before.sum()?.item()?);
    assert_eq!(
        y.data(),
        functional_call(&net, &net.state_dict(), &input, true)?.data()
    );
    let path = std::env::temp_dir().join(format!("timing-{}.safetensors", std::process::id()));
    net.save_weights(&path)?;
    let mut other = build(82)?;
    let result = other.load_for_inference(&path);
    std::fs::remove_file(path)?;
    result?;
    assert_eq!(y.data(), other.forward(&input)?.data());
    Ok(())
}

#[test]
fn fp64_resolves_near_grazing_crossings_and_short_support() -> Result<()> {
    let w = Tensor::parameter(vec![1.0000001], [1, 1])?;
    let t = Tensor::parameter(vec![0.], [1])?;
    let x = SpikeBatch::new(t.clone(), vec![0], vec![0, 1])?;
    let y = cubic_srm(&x, &w, CubicConfig::new(4.))?;
    let z = y.times().item()? / 2.;
    assert!(z < 1. / 3.);
    assert!((6.75 * z * (1. - z).powi(2) * 1.0000001 - 1.).abs() < 1e-14);
    y.times().sum()?.backward()?;
    assert!((t.grad().unwrap()[0] - 1.).abs() < 1e-9);
    let expected = -2. * z * (1. - z) / (1.0000001 * (1. - 3. * z));
    assert!((w.grad().unwrap()[0] - expected).abs() < 1e-6);
    let y = SpikeBatch::new(Tensor::new(vec![1.], [1])?, vec![0], vec![0, 1])?;
    let config = CubicConfig {
        duration: 2.,
        support: 1e-9,
        threshold: 0.5,
    };
    let t = cubic_srm(&y, &w, config)?.times().item()?;
    assert!(t > 1. && t < 1. + 1e-9);
    Ok(())
}
