//! Module and functional CPU routes checked independently against PyTorch 2.16.
use xiyiml::{
    Result, Tensor,
    nn::{functional as f, *},
};

fn verify(kind: &str, rank: usize, x: &Tensor, outputs: [Tensor; 2]) -> Result<()> {
    let name = format!("{kind}{rank}d");
    let row = include_str!("fixtures/spatial_pool_pad_cpu.tsv")
        .lines()
        .find(|line| line.split_once('\t').unwrap().0 == name)
        .unwrap();
    let cols = row.split('\t').collect::<Vec<_>>();
    let shape = cols[1]
        .split(',')
        .map(|v| v.parse::<usize>().unwrap())
        .collect::<Vec<_>>();
    let compare = |actual: &[f64], column: usize| {
        let expected = cols[column]
            .split(',')
            .map(|v| v.parse::<f64>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(actual.len(), expected.len(), "{name}");
        for (i, (&a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() < 2e-12,
                "{name} column {column} element {i}: {a} vs {e}"
            );
        }
    };
    for y in outputs {
        assert_eq!(y.shape(), shape, "{name}");
        compare(&y.data(), 2);
        let seed = Tensor::new(
            (0..y.numel())
                .map(|i| ((3 * i % 11) as f64 - 4.) / 7.)
                .collect(),
            y.shape(),
        )?;
        let dx = y.gradients(std::slice::from_ref(x), Some(&seed), false)?;
        compare(&dx[0].data(), 3);
    }
    Ok(())
}

#[test]
fn non_batch_empty_axes_and_dilated_empty_windows() -> Result<()> {
    let image = Tensor::zeros(&[1, 0, 3, 3])?;
    assert!(
        MaxPool2d::new([2; 2], [2; 2], [0; 2])?
            .forward(&image)
            .is_err()
    );
    assert!(f::avg_pool2d(&image, PoolConfig::new([2; 2])).is_err());
    assert!(f::lp_pool2d(&image, 2., PoolConfig::new([2; 2])).is_err());
    assert!(f::interpolate(&image, &[2, 2], InterpolationMode::Nearest, false).is_err());
    for mode in [PaddingMode::Reflect, PaddingMode::Replicate] {
        assert!(f::pad(&image, &[1; 4], mode).is_err());
        assert!(f::pad(&Tensor::zeros(&[1, 1, 3])?, &[-3, 0], mode).is_err());
    }
    let cropped = f::pad(&Tensor::zeros(&[1, 1, 3])?, &[-3, 0], PaddingMode::Circular)?;
    assert_eq!(cropped.shape(), [1, 1, 0]);
    for rank in 1..=3 {
        let mut c = PoolConfig::new(vec![2; rank]);
        c.stride.fill(1);
        c.padding.fill(1);
        c.dilation.fill(2);
        let x = Tensor::parameter(vec![7.], vec![1; rank + 2])?;
        let (y, indices) = PoolNd::max(c)?.forward_with_indices(&x)?;
        assert_eq!(y.item()?, f64::NEG_INFINITY);
        assert_eq!(indices, [rank]);
        y.backward()?;
        assert_eq!(x.grad().unwrap(), [0.]);
    }
    let mut c = PoolConfig::new([2; 3]);
    c.padding.fill(1);
    assert!(f::avg_pool3d(&Tensor::zeros(&[1; 5])?, c).is_err());
    Ok(())
}

macro_rules! spatial {
    ($name:ident, $rank:literal, $avg:expr, $max:expr,
     $lp:ident, $unpool:ident, $adapt_avg:ident, $adapt_max:ident,
     $avg_fn:ident, $max_fn:ident, $lp_fn:ident, $unpool_fn:ident, $avg_adapt_fn:ident, $max_adapt_fn:ident,
     $reflect:ident, $replicate:ident, $circular:ident, $constant:ident, $zero:ident, $pad:expr) => {
        #[test]
        fn $name() -> Result<()> {
            let mut shape = vec![1, 1];
            shape.extend([3; $rank]);
            let x = Tensor::parameter(
                (0..shape.iter().product::<usize>())
                    .map(|i| ((7 * i % 31) as f64 - 12.) / 8.)
                    .collect(),
                shape.clone(),
            )?;
            let check = |kind, layer: &dyn Module, function: Tensor| {
                verify(kind, $rank, &x, [layer.forward(&x)?, function])
            };
            let mut config = PoolConfig::new([2; $rank]);
            check("AvgPool", &$avg, f::$avg_fn(&x, config.clone())?)?;
            check("MaxPool", &$max, f::$max_fn(&x, config.clone())?)?;
            let target = [2; $rank];
            check(
                "AdaptiveAvgPool",
                &$adapt_avg::new(target)?,
                f::$avg_adapt_fn(&x, target)?,
            )?;
            check(
                "AdaptiveMaxPool",
                &$adapt_max::new(target)?,
                f::$max_adapt_fn(&x, target)?,
            )?;

            config.ceil_mode = true;
            check(
                "LPPool",
                &$lp::new(2., config.clone())?,
                f::$lp_fn(&x, 2., config.clone())?,
            )?;
            check(
                "AvgPoolCeil",
                &PoolNd::avg(config.clone())?,
                f::$avg_fn(&x, config.clone())?,
            )?;
            let max = PoolNd::max(config.clone())?;
            check("MaxPoolCeil", &max, f::$max_fn(&x, config.clone())?)?;
            let (pooled, idx) = max.forward_with_indices(&x)?;
            let indices =
                Tensor::from_i64(idx.iter().map(|&i| i as i64).collect(), pooled.shape())?;
            config.ceil_mode = false;
            let restored = $unpool::new(config.clone())?.forward_with_index_tensor(
                &pooled,
                &indices,
                Some(&shape),
            )?;
            let functional = f::$unpool_fn(&pooled, &indices, config.clone(), Some(&shape))?;
            verify("MaxUnpool", $rank, &pooled, [restored, functional])?;

            config.stride.fill(1);
            config.padding.fill(1);
            config.count_include_pad = false;
            check(
                "AvgPoolPad",
                &PoolNd::avg(config.clone())?,
                f::$avg_fn(&x, config.clone())?,
            )?;
            config.dilation.fill(2);
            check(
                "MaxPoolDilated",
                &PoolNd::max(config.clone())?,
                f::$max_fn(&x, config)?,
            )?;

            let padding = $pad;
            use PaddingMode::*;
            check(
                "ReflectionPad",
                &$reflect::new(padding),
                f::pad(&x, &padding, Reflect)?,
            )?;
            check(
                "ReplicationPad",
                &$replicate::new(padding),
                f::pad(&x, &padding, Replicate)?,
            )?;
            check(
                "CircularPad",
                &$circular::new(padding),
                f::pad(&x, &padding, Circular)?,
            )?;
            check(
                "ConstantPad",
                &$constant::new(padding, -1.25),
                f::pad(&x, &padding, Constant(-1.25))?,
            )?;
            check(
                "ZeroPad",
                &$zero::new(padding),
                f::pad(&x, &padding, Constant(0.))?,
            )?;
            Ok(())
        }
    };
}

spatial!(
    cpu_1d,
    1,
    AvgPool1d::new(PoolConfig::new([2]))?,
    MaxPool1d::new(PoolConfig::new([2]))?,
    LpPool1d,
    MaxUnpool1d,
    AdaptiveAvgPool1d,
    AdaptiveMaxPool1d,
    avg_pool1d,
    max_pool1d,
    lp_pool1d,
    max_unpool1d,
    adaptive_avg_pool1d,
    adaptive_max_pool1d,
    ReflectionPad1d,
    ReplicationPad1d,
    CircularPad1d,
    ConstantPad1d,
    ZeroPad1d,
    [1, -1]
);
spatial!(
    cpu_2d,
    2,
    AvgPool2d::new([2; 2], [2; 2], [0; 2])?,
    MaxPool2d::new([2; 2], [2; 2], [0; 2])?,
    LpPool2d,
    MaxUnpool2d,
    AdaptiveAvgPool2d,
    AdaptiveMaxPool2d,
    avg_pool2d,
    max_pool2d,
    lp_pool2d,
    max_unpool2d,
    adaptive_avg_pool2d,
    adaptive_max_pool2d,
    ReflectionPad2d,
    ReplicationPad2d,
    CircularPad2d,
    ConstantPad2d,
    ZeroPad2d,
    [1, -1, 0, 1]
);
spatial!(
    cpu_3d,
    3,
    AvgPool3d::new(PoolConfig::new([2; 3]))?,
    MaxPool3d::new(PoolConfig::new([2; 3]))?,
    LpPool3d,
    MaxUnpool3d,
    AdaptiveAvgPool3d,
    AdaptiveMaxPool3d,
    avg_pool3d,
    max_pool3d,
    lp_pool3d,
    max_unpool3d,
    adaptive_avg_pool3d,
    adaptive_max_pool3d,
    ReflectionPad3d,
    ReplicationPad3d,
    CircularPad3d,
    ConstantPad3d,
    ZeroPad3d,
    [1, -1, 0, 1, -1, 1]
);

#[test]
fn volume_overlap_ceil_and_dilation_replay_the_same_adjoint() -> Result<()> {
    use xiyiml::DType;
    let shape = [2, 2, 4, 5, 6];
    for dt in [DType::F32, DType::F64, DType::F16, DType::BF16] {
        let x = Tensor::new_with_dtype(
            (0..480).map(|i| ((i * 11) % 23 + 1) as f64 / 32.).collect(),
            shape,
            dt,
        )?;
        x.set_requires_grad(true)?;
        let view = x.transpose_dim(-1, -2)?;
        let mut cfg = PoolConfig::new([2, 3, 2]);
        cfg.stride = vec![2, 2, 1];
        cfg.padding = vec![1, 1, 1];
        cfg.ceil_mode = true;
        let mut outputs = vec![AdaptivePoolNd::new([3, 2, 4], false)?.forward(&view)?];
        for include_pad in [false, true] {
            cfg.count_include_pad = include_pad;
            outputs.push(PoolNd::avg(cfg.clone())?.forward(&view)?);
        }
        cfg.divisor_override = Some(7);
        outputs.push(PoolNd::avg(cfg.clone())?.forward(&view)?);
        cfg.divisor_override = None;
        cfg.dilation = vec![2, 1, 2];
        let (pooled, idx) = PoolNd::max(cfg.clone())?.forward_with_indices(&view)?;
        assert_eq!(pooled.numel(), idx.len());
        let values = pooled.data();
        let source = view.data();
        for (i, &offset) in idx.iter().enumerate() {
            let plane = i / (idx.len() / 4);
            assert_eq!(values[i], source[plane * 120 + offset]);
        }
        outputs.push(pooled);
        cfg.padding.fill(0);
        cfg.dilation.fill(1);
        outputs.push(LpPoolNd::new(2., cfg)?.forward(&view)?);
        for y in outputs {
            let f = y.square()?.sum()?;
            let inputs = std::slice::from_ref(&x);
            let grad = f.gradients(inputs, None, false)?[0].data();
            let graph = f.gradients(inputs, None, true)?[0].data();
            let tol = match dt {
                DType::F64 => 1e-12,
                DType::F32 => 2e-6,
                DType::F16 => 0.003,
                _ => 0.03,
            };
            for (v, w) in grad.iter().zip(graph) {
                assert!((v - w).abs() <= tol * (1. + w.abs()), "{dt:?}: {v} vs {w}");
            }
        }
    }
    Ok(())
}

#[test]
fn lp_pool_infinite_input_preserves_indeterminate_gradient() -> Result<()> {
    let x = Tensor::new(vec![f64::INFINITY, 1., 0., 0.], [1, 1, 4])?;
    x.set_requires_grad(true)?;
    let y = LpPool1d::new(2., PoolConfig::new([2]))?.forward(&x)?;
    assert_eq!(y.data(), [f64::INFINITY, 0.]);
    y.backward_with_grad(&[1., 1.])?;
    let g = x.grad().unwrap();
    assert!(g[0].is_nan());
    assert_eq!(&g[1..], &[0., 0., 0.]);
    Ok(())
}
