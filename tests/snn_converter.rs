use xiyiml::{
    DType, Result, Tensor,
    nn::{self, Module, Sequential},
    random::Rng,
    snn::conversion::{Calibration, ChannelVoltageScaler, ConversionGraph, Converted},
};

fn local(dim: isize) -> Calibration {
    Calibration::LocalThresholdBalancing {
        channel_dim: dim,
        eps: 1e-6,
    }
}

#[test]
fn local_thresholds_pool_reorder_half_initial_voltage_and_delays_match_spikingjelly() -> Result<()>
{
    for (dtype, name, tol) in [(DType::F32, "single", 2e-6), (DType::F64, "double", 2e-12)] {
        let row = |key: &str| -> Vec<f64> {
            let prefix = format!("{name}.{key}\t");
            include_str!("fixtures/snn_converter.tsv")
                .lines()
                .find_map(|line| line.strip_prefix(&prefix))
                .unwrap()
                .split(',')
                .map(|v| v.parse().unwrap())
                .collect()
        };
        let check = |key: &str, data: &[f64]| {
            let target = row(key);
            assert_eq!(data.len(), target.len());
            for (&x, y) in data.iter().zip(target) {
                assert!(
                    (x - y).abs() <= tol * (1. + y.abs()),
                    "{name}.{key} {x} vs {y}"
                );
            }
        };
        let dense = nn::Linear::new(4, 3, false, &mut Rng::new(11))?;
        dense.weight.assign(&[
            0.25, -0.25, 1., 0.5, 1., 0.5, -0.5, 0.25, -1., -0.5, -0.5, -0.25,
        ])?;
        let inner =
            Sequential::new()
                .add(nn::Relu)
                .add(nn::MaxPool2d::new([2, 2], [2, 2], [0, 0])?);
        let mut model = Sequential::new()
            .add(inner)
            .add(nn::Flatten::default())
            .add(dense)
            .add(nn::Relu);
        model.to_dtype(dtype)?;
        model.eval();
        let batches = [
            Tensor::new_with_dtype(row("batch0"), [3, 2, 2, 4], dtype)?,
            Tensor::new_with_dtype(row("batch1"), [2, 2, 2, 4], dtype)?,
        ];
        let mut observer = Converted::calibrator(&model, local(1), 1.)?;
        observer.observe(&batches[0])?;
        assert!(
            observer
                .observe(&Tensor::zeros(&[2, 2, 2, 6])?.to_dtype(dtype)?)
                .is_err()
        );
        assert_eq!(observer.batches(), 1);
        let mut net = observer.finish_with(&batches[1..])?;
        for i in 0..2 {
            check(&format!("threshold{i}"), net.channel_scales(i).unwrap());
        }
        let frames = Tensor::new_with_dtype(row("frames"), [7, 2, 2, 2, 4], dtype)?;
        check("out", &net.multi_step(&frames)?.data());
        for t in [4, 9, 32] {
            assert_eq!(
                net.estimate_delay_start(&batches, t)?,
                row(&format!("delay{t}"))[0] as usize
            );
        }
        check(
            "rate",
            &net.rate_after(&frames.select(0, 0)?, 16, 3)?.data(),
        );
        let v = net.voltages().unwrap();
        assert_eq!(v[0].shape(), [2, 2, 1, 2]);
        for (i, v) in v.iter().enumerate() {
            check(&format!("voltage{i}"), &v.data());
        }
        net.reset();
        check("out", &net.multi_step(&frames)?.data());
    }
    Ok(())
}

#[test]
fn balanced_dag_with_fanout_preserves_unpooled_site_and_static_residual() -> Result<()> {
    let mut g = ConversionGraph::new();
    let a = g.relu("act", g.input())?;
    let pool = nn::MaxPool2d::new([2, 2], [2, 2], [0, 0])?;
    let b = g.apply("pool", a, &pool)?;
    let sum = g.add(b, a)?;
    let end = g.add(sum, g.input())?;
    let x = Tensor::new(vec![0., 1., 2., 3.], [1, 1, 2, 2])?;
    let mut net = g.convert(end, &x, local(-3))?;
    assert_eq!(net.channel_scales(0).unwrap(), [3.]);
    assert_eq!(net.single_step(&x)?.data(), [3., 4., 8., 9.]);
    assert_eq!(net.voltages().unwrap()[0].shape(), x.shape());
    let next = net.single_step(&x)?;
    assert_eq!(net.rate_after(&x, 2, 1)?.data(), next.data());
    assert!(net.rate_after(&x, 2, 2).is_err());
    assert!(net.estimate_delay_start(&[x], 0).is_err());
    Ok(())
}

#[test]
fn channel_scaling_tracks_frame_axes_gradients_and_checked_storage() -> Result<()> {
    let s = Tensor::new(vec![1., 2., 3.], [3])?;
    let scaler = ChannelVoltageScaler::new(&s, -1)?;
    s.assign(&[0.; 3])?;
    let x = Tensor::parameter(vec![1.; 12], [2, 2, 3])?;
    let y = scaler.multi_step(&x)?;
    assert_eq!(y.data(), [1., 2., 3.].repeat(4));
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), y.data());
    assert!(scaler.forward(&Tensor::zeros(&[3, 2])?).is_err());
    assert!(ChannelVoltageScaler::new(&s, 0).is_err());
    let big = ChannelVoltageScaler::new(&Tensor::new(vec![1e8], [])?, 1)?;
    assert!(big.forward(&x.to_dtype(DType::F16)?).is_err());
    Ok(())
}

#[test]
fn scalar_delay_and_incremental_estimates_reject_invalid_calibration() -> Result<()> {
    let mut model = Sequential::new().add(nn::Relu);
    model.eval();
    let x = Tensor::new(vec![0., 4.], [1, 2])?;
    let mut obs = Converted::calibrator(&model, Calibration::Max, 0.25)?;
    obs.observe(&x)?;
    obs.observe(&x.scale(2.)?)?;
    let net = obs.finish()?;
    assert_eq!(net.scales()[0].1, 5.);
    assert!(net.channel_scales(0).is_none());
    assert_eq!(net.estimate_delay_start(std::slice::from_ref(&x), 10)?, 3);
    assert_eq!(net.estimate_delay_start(&[x.scale(0.)?], 10)?, 0);
    assert!(
        Converted::calibrator(&model, local(1), 1.)?
            .finish()
            .is_err()
    );
    assert!(Converted::new(&model, &x, local(-3)).is_err());
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let a = Tensor::new(vec![-0.5, 1., 1., 1.], [2, 2])?.to_dtype(dtype)?;
        let mut n = Converted::new(&model, &a, local(-1))?;
        assert_eq!(n.single_step(&a)?.data(), [0., 2., 1., 2.]);
        assert_eq!(n.voltages().unwrap()[0].data(), [0., 0., 0.5, 0.]);
    }
    Ok(())
}
