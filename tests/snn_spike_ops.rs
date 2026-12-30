use xiyiml::{
    DType, Result, Tensor, func,
    nn::{self, Module},
    no_grad,
    random::Rng,
    snn::spike_ops::*,
};
#[test]
fn straight_through_rounding_and_saturated_gradient_masks() -> Result<()> {
    let x = Tensor::parameter(vec![-1.5, -0.5, 0., 0.5, 1., 1.5], [6])?;
    assert_eq!(round(&x)?.data(), [-2., 0., 0., 0., 1., 2.]);
    assert_eq!(floor(&x)?.data(), [-2., -1., 0., 0., 1., 1.]);
    assert_eq!(ceil(&x)?.data(), [-1., 0., 0., 1., 1., 2.]);
    for y in [round(&x)?, floor(&x)?, ceil(&x)?, step_quantize(&x, 0.25)?] {
        let grad = y
            .square()?
            .sum()?
            .gradients(std::slice::from_ref(&x), None, true)?;
        assert_eq!(grad[0].data(), y.scale(2.)?.data());
        assert_eq!(
            grad[0]
                .sum()?
                .gradients(std::slice::from_ref(&x), None, false)?[0]
                .data(),
            [2.; 6]
        );
    }
    let y = k_bit_quantize(&clamp(&x, 0., 1.)?, 2)?;
    assert_eq!(y.data(), [0., 0., 0., 2. / 3., 1., 1.]);
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [0., 0., 1., 1., 1., 0.]);
    x.zero_grad();
    let params = QuantizationParams::per_tensor(0.01, 0, QuantizedDType::I8)?;
    fake_quantize(&x, &params)?.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [0., 1., 1., 1., 1., 0.]);
    assert_eq!(clamp_by_linear(&Tensor::ones(&[3])?, 1e-5)?.data(), [0.; 3]);
    assert!(step_quantize(&x, 0.).is_err());
    assert!(k_bit_quantize(&x, 0).is_err());
    assert!(clamp_by_linear(&x, f64::NAN).is_err());
    Ok(())
}

#[test]
fn packed_logical_order_padding_and_bit_round_trip() -> Result<()> {
    for kind in [
        DType::Bool,
        DType::I64,
        DType::F16,
        DType::BF16,
        DType::F32,
        DType::F64,
    ] {
        let x = Tensor::new_with_dtype(vec![1., 0., 1., 1., 0., 0., 1., 0., 1., 0.], [2, 5], kind)?
            .transpose(0, 1)?;
        let packed = PackedSpikes::pack(&x)?;
        assert_eq!(packed.bytes(), [1 + 8 + 16 + 64 + 128, 0]);
        assert_eq!(packed.count(), 5);
        let y = PackedSpikes::from_bytes(packed.bytes().to_vec(), packed.shape().to_vec(), kind)?
            .unpack()?;
        assert_eq!(y.dtype(), kind);
        assert_eq!(y.data(), x.data());
        assert!(!y.requires_grad());
    }
    assert!(PackedSpikes::from_bytes(vec![255], vec![7], DType::Bool).is_err());
    assert!(PackedSpikes::from_bytes(vec![], vec![1], DType::F32).is_err());
    assert!(PackedSpikes::pack(&Tensor::scalar(0.5)).is_err());
    assert_eq!(
        PackedSpikes::pack(&Tensor::zeros(&[0, 4])?)?
            .unpack()?
            .shape(),
        [0, 4]
    );
    Ok(())
}

#[test]
fn sparse_projection_retains_silent_input_gradients_and_mixed_curvature() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(
            vec![1., 0., 1., 0., 0., 0., 0., 1., 0., 1., 1., 1.],
            [2, 2, 3],
            dtype,
        )?;
        let w = Tensor::new_with_dtype(vec![1., 2., 3., -1., 0.75, 1.25], [2, 3], dtype)?;
        let b = Tensor::new_with_dtype(vec![0.5, 1.], [2], dtype)?;
        for t in [&x, &w, &b] {
            t.set_requires_grad(true)?;
        }
        let sparse = spike_linear(&x, &w, Some(&b))?;
        let dense = func::linear(&x, &w, Some(&b))?;
        assert_eq!(sparse.data(), dense.data());
        let bits = PackedSpikes::pack(&x)?;
        assert_eq!(no_grad(|| bits.linear(&w, Some(&b)))?.data(), dense.data());
        let params = [x.clone(), w.clone(), b.clone()];
        let gradients = |y: &Tensor| -> Result<Vec<Vec<f64>>> {
            let loss = y.square()?.sum()?;
            let mut g = loss.gradients(&params, None, false)?;
            assert!(g[0].data()[3] != 0.);
            let graph = loss.gradients(&params, None, true)?;
            g.extend(graph[0].sum()?.gradients(&params, None, false)?);
            Ok(g.iter().map(Tensor::data).collect())
        };
        assert_eq!(gradients(&sparse)?, gradients(&dense)?);
        w.assign(&[0.; 6])?;
        assert!(sparse.sum()?.backward().is_err());
    }
    Ok(())
}

#[test]
fn packed_linear_replays_unaligned_silent_rows_and_mixed_curvature() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(
            (0..65)
                .map(|i| f64::from(matches!(i, 14 | 15 | 18 | 34 | 52 | 64)))
                .collect(),
            [5, 13],
            DType::Bool,
        )?;
        let packed = PackedSpikes::pack(&x)?;
        let x = x.to_dtype(dtype)?;
        let w = Tensor::new_with_dtype(
            (0..39).map(|i| (i as f64 - 15.) / 8.).collect(),
            [3, 13],
            dtype,
        )?;
        let b = Tensor::new_with_dtype(vec![1., -0.25, 0.], [3], dtype)?;
        for (weight, bias) in [(true, true), (true, false), (false, true)] {
            w.set_requires_grad(weight)?;
            b.set_requires_grad(bias)?;
            let params: Vec<_> = [w.clone(), b.clone()]
                .into_iter()
                .filter(Tensor::requires_grad)
                .collect();
            let check = |y: Tensor| -> Result<Vec<Vec<f64>>> {
                let mut values = vec![y.data()];
                let loss = y.square()?.sum()?;
                for graph in [false, true] {
                    for g in loss.gradients(&params, None, graph)? {
                        values.push(g.data());
                        if graph {
                            values.extend(
                                g.sum()?
                                    .gradients_with_zeros(&params, None, false)?
                                    .iter()
                                    .map(Tensor::data),
                            );
                        }
                    }
                }
                Ok(values)
            };
            let expected = check(func::linear(&x, &w, Some(&b))?)?;
            assert_eq!(check(packed.linear(&w, Some(&b))?)?, expected);
            assert_eq!(check(spike_linear(&x, &w, Some(&b))?)?, expected);
        }
        let y = packed.linear(&w, Some(&b))?;
        b.assign(&[0.; 3])?;
        assert!(y.sum()?.backward().is_err());
    }
    Ok(())
}

#[test]
fn nonfinite_linear_seed_propagates_through_zero_products() -> Result<()> {
    let x = Tensor::parameter(vec![0., 1., 0., 1., 0., 1.], [2, 3])?;
    let packed = PackedSpikes::pack(&x)?;
    let w = Tensor::parameter(vec![1.; 6], [2, 3])?;
    for y in [
        func::linear(&x, &w, None)?,
        spike_linear(&x, &w, None)?,
        packed.linear(&w, None)?,
    ] {
        w.zero_grad();
        y.backward_with_grad(&[f64::INFINITY, 2., 1., f64::NEG_INFINITY])?;
        let g = w.grad().unwrap();
        assert!(g[0].is_nan() && g[2].is_nan() && g[4].is_nan());
        assert_eq!(g[1], f64::INFINITY);
        assert_eq!(g[3], f64::NEG_INFINITY);
        assert_eq!(g[5], f64::NEG_INFINITY);
    }
    Ok(())
}

#[test]
fn large_silent_projection_keeps_dense_input_gradients_including_tail_rows() -> Result<()> {
    let (rows, k, n) = (65, 257, 128);
    let x = Tensor::parameter(vec![0.; rows * k], [rows, k])?;
    let weights: Vec<_> = (0..n * k).map(|i| (i % 13) as f64 - 6.).collect();
    let w = Tensor::new(weights.clone(), [n, k])?;
    let mut seed: Vec<_> = (0..rows * n).map(|i| (i % 23) as f64 / 17.).collect();
    seed[2 * n] = f64::INFINITY;
    seed[(rows - 1) * n] = f64::NAN;
    spike_linear(&x, &w, None)?.backward_with_grad(&seed)?;
    let dx = x.grad().unwrap();
    for (r, row) in dx.chunks_exact(k).enumerate() {
        for (i, &actual) in row.iter().enumerate() {
            let expected = (0..n).fold(0., |acc, j| acc + seed[r * n + j] * weights[j * k + i]);
            assert!(actual == expected || (actual.is_nan() && expected.is_nan()));
        }
    }
    Ok(())
}

#[test]
fn transposed_columns_keep_accumulation_order_and_silent_gradients() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(
            (0..19 * 17).map(|i| f64::from((i * 17 % 23) < 8)).collect(),
            [19, 17],
            dtype,
        )?
        .transpose(0, 1)?;
        let w = Tensor::new_with_dtype(
            (0..19 * 11)
                .map(|i| ((i * 3 % 11) as f64 - 5.) / 7.)
                .collect(),
            [19, 11],
            dtype,
        )?
        .transpose(0, 1)?;
        let b = Tensor::full(&[11], 0.0625, dtype)?;
        for t in [&x, &w, &b] {
            t.set_requires_grad(true)?;
        }
        let packed = PackedSpikes::pack(&x)?;
        let reference = func::linear(&x, &w, Some(&b))?;
        let plain = spike_linear(&x, &w, Some(&b))?;
        let projected = packed.linear(&w, Some(&b))?;
        for t in [&plain, &projected] {
            assert_eq!(t.data(), reference.data());
        }
        assert_eq!(
            no_grad(|| packed.linear(&w, Some(&b)))?.data(),
            reference.data()
        );
        let params = [x, w, b];
        let gradients = |t: &Tensor, args: &[Tensor]| -> Result<Vec<Vec<f64>>> {
            let seed = Tensor::new_with_dtype(
                (0..t.numel()).map(|i| (i % 11) as f64 - 5.).collect(),
                t.shape(),
                dtype,
            )?;
            Ok(t.gradients(args, Some(&seed), false)?
                .iter()
                .map(Tensor::data)
                .collect())
        };
        assert_eq!(gradients(&plain, &params)?, gradients(&reference, &params)?);
        assert_eq!(
            gradients(&projected, &params[1..])?,
            gradients(&reference, &params[1..])?
        );
    }
    Ok(())
}

#[test]
fn module_replacement_and_spike_convolution_follow_cpu_operators() -> Result<()> {
    let x = Tensor::parameter(vec![1., 0., 1., 0.], [1, 1, 4])?;
    let layer = SpikeLinear(nn::Linear::new(4, 1, false, &mut Rng::new(8))?);
    let parameters = [("weight".to_string(), Tensor::ones(&[1, 4])?)].into();
    assert_eq!(
        func::functional_call(&layer, &parameters, &x, true)?.item()?,
        2.
    );
    assert_eq!(layer.forward(&x)?.data(), layer.0.forward(&x)?.data());
    let w = Tensor::parameter(vec![2., 1.], [1, 1, 2])?;
    let y = spike_conv1d(&x, &w, None, Default::default())?;
    assert_eq!(y.data(), [2., 1., 2.]);
    y.sum()?.backward()?;
    assert_eq!(w.grad().unwrap(), [2., 1.]);
    assert_eq!(
        spike_conv2d(&x.unsqueeze(2)?, &w.unsqueeze(2)?, None, Default::default())?.data(),
        y.data()
    );
    assert_eq!(
        spike_conv3d(
            &x.unsqueeze(2)?.unsqueeze(2)?,
            &w.unsqueeze(2)?.unsqueeze(2)?,
            None,
            Default::default()
        )?
        .data(),
        y.data()
    );
    assert!(spike_conv1d(&x.scale(0.5)?, &w, None, Default::default()).is_err());
    Ok(())
}

fn compare_convolution(
    sparse: &Tensor,
    dense: &Tensor,
    packed: &Tensor,
    x: &Tensor,
    w: &Tensor,
    b: &Tensor,
) -> Result<()> {
    assert_eq!(sparse.shape(), dense.shape());
    assert_eq!(sparse.dtype(), dense.dtype());
    assert_eq!(sparse.data(), dense.data());
    assert_eq!(packed.data(), dense.data());
    let params = [x.clone(), w.clone(), b.clone()];
    let gradients = |v: &Tensor, args: &[Tensor]| -> Result<Vec<Vec<f64>>> {
        let loss = v.square()?.mean()?;
        let mut g = loss.gradients(args, None, false)?;
        let graph = loss.gradients(args, None, true)?;
        for grad in &graph {
            g.extend(grad.sum()?.gradients_with_zeros(args, None, false)?);
        }
        g.extend(graph);
        Ok(g.iter().map(Tensor::data).collect())
    };
    let expected = gradients(dense, &params)?;
    assert!(
        expected[0]
            .iter()
            .zip(x.data())
            .any(|(&v, s)| v != 0. && s == 0.)
    );
    assert_eq!(gradients(sparse, &params)?, expected);
    assert_eq!(
        gradients(packed, &params[1..])?,
        gradients(dense, &params[1..])?
    );
    Ok(())
}

#[test]
fn sparse_spatial_events_match_configured_convolutions_and_mixed_derivatives() -> Result<()> {
    use nn::{ConfiguredConvOptions, ConvPadding, functional};
    macro_rules! check {
        ($dtype:expr, $shape:expr, $kernel:expr, $opts:expr, $spike:ident,$dense:ident,$packed:ident) => {{
            let x = Tensor::new_with_dtype(
                (0..$shape.iter().product::<usize>())
                    .map(|i| f64::from(i % 13 == 0))
                    .collect(),
                $shape,
                $dtype,
            )?;
            let w = Tensor::new_with_dtype(
                (0..$kernel.iter().product::<usize>())
                    .map(|i| (i as f64 % 17. - 7.) / 7.)
                    .collect(),
                $kernel,
                $dtype,
            )?;
            let b = Tensor::new_with_dtype(vec![0.11, -0.27, 0.51, -0.89], [4], $dtype)?;
            let opts = $opts;
            let x = x.transpose(x.ndim() - 1, x.ndim() - 2)?;
            for t in [&x, &w, &b] {
                t.set_requires_grad(true)?;
            }
            let bits = PackedSpikes::pack(&x)?;
            let sparse = $spike(&x, &w, Some(&b), opts)?;
            let dense = functional::$dense(&x, &w, Some(&b), opts)?;
            let packed = bits.$packed(&w, Some(&b), opts)?;
            compare_convolution(&sparse, &dense, &packed, &x, &w, &b)?;
            assert_eq!(
                no_grad(|| $spike(&x, &w, Some(&b), opts))?.data(),
                dense.data()
            );
        }};
    }
    for dtype in [DType::F32, DType::F64] {
        check!(
            dtype,
            [11, 4],
            [4, 2, 3],
            ConfiguredConvOptions {
                stride: [3],
                dilation: [2],
                groups: 2,
                padding: ConvPadding::Explicit([[3, 2]]),
                ..Default::default()
            },
            spike_conv1d,
            conv1d_configured,
            conv1d
        );
        check!(
            dtype,
            [2, 4, 6, 5],
            [4, 2, 2, 3],
            ConfiguredConvOptions {
                groups: 2,
                padding: ConvPadding::Same,
                ..Default::default()
            },
            spike_conv2d,
            conv2d_configured,
            conv2d
        );
        check!(
            dtype,
            [2, 4, 3, 4, 3],
            [4, 1, 2, 2, 2],
            ConfiguredConvOptions {
                groups: 4,
                stride: [2, 1, 2],
                dilation: [1, 2, 1],
                padding: ConvPadding::Explicit([[0, 1], [2, 0], [1, 2]]),
                ..Default::default()
            },
            spike_conv3d,
            conv3d_configured,
            conv3d
        );
        check!(
            dtype,
            [2, 4, 3, 4, 3],
            [4, 2, 2, 3, 2],
            ConfiguredConvOptions {
                groups: 2,
                padding: ConvPadding::Explicit([[1, 0], [0, 2], [2, 1]]),
                ..Default::default()
            },
            spike_conv3d,
            conv3d_configured,
            conv3d
        );
    }
    Ok(())
}

#[test]
fn dense_dispatch_checks_every_element_including_invalid_tails() -> Result<()> {
    use nn::{ConfiguredConvOptions, ConvPadding, functional::conv1d_configured};
    for dtype in [DType::F32, DType::F64] {
        let opts = ConfiguredConvOptions {
            padding: ConvPadding::Same,
            ..Default::default()
        };
        let w = Tensor::full(&[2, 1, 3], 0.75, dtype)?;
        let mut data = vec![1.; 1031];
        for tail in [-0., 0.25, f64::INFINITY, f64::NAN] {
            data[1030] = tail;
            let x = Tensor::new_with_dtype(data.clone(), [1, 1031], dtype)?;
            if tail != 0. {
                assert!(spike_conv1d(&x, &w, None, opts).is_err());
                assert!(spike_linear(&x, &Tensor::full(&[1, 1031], 1., dtype)?, None).is_err());
            } else {
                let expected = conv1d_configured(&x, &w, None, opts)?;
                assert_eq!(spike_conv1d(&x, &w, None, opts)?.data(), expected.data());
                let bits = PackedSpikes::pack(&x.to_dtype(DType::Bool)?)?;
                assert_eq!(bits.conv1d(&w, None, opts)?.data(), expected.data());
            }
        }
    }
    Ok(())
}

#[test]
fn packed_convolution_modules_preserve_state_and_silent_gradients() -> Result<()> {
    let x = Tensor::parameter(vec![0.; 32], [2, 1, 16])?;
    let w = Tensor::parameter(vec![1., 2., 3.], [1, 1, 3])?;
    let mut layer = SpikeConv1d::from_parameters(w.clone(), None, Default::default())?;
    layer.eval();
    assert!(!layer.is_training());
    let y = layer.forward(&x)?;
    assert_eq!(
        layer
            .forward_packed(&PackedSpikes::pack(&x.to_dtype(DType::Bool)?)?)?
            .data(),
        y.data()
    );
    y.sum()?.backward()?;
    assert_eq!(w.grad().unwrap(), [0.; 3]);
    assert_eq!(&x.grad().unwrap()[0..4], &[1., 3., 6., 6.]);
    w.assign(&[0.; 3])?;
    assert!(y.sum()?.backward().is_err());
    layer.train();
    assert!(layer.is_training());
    let input = Tensor::new((0..32).map(|i| f64::from(i == 0)).collect(), [2, 1, 16])?;
    let alternate = Tensor::parameter(vec![4., 2., 1.], [1, 1, 3])?;
    let state = [("weight".to_string(), alternate.clone())].into();
    let result = func::functional_call(&layer, &state, &input, true)?;
    result.sum()?.backward()?;
    assert_eq!(alternate.grad().unwrap(), [1., 0., 0.]);
    assert_eq!(result.data()[0], 4.);
    let mut rng = Rng::new(12);
    let layer = SpikeConv2d::new(1, 2, [1, 3], Default::default(), true, &mut rng)?;
    let bits = PackedSpikes::pack(&input.unsqueeze(2)?)?;
    assert_eq!(
        layer.forward_packed(&bits)?.data(),
        layer.0.forward(&bits.unpack()?)?.data()
    );
    let layer = SpikeConv3d::new(1, 2, [1, 1, 2], Default::default(), false, &mut rng)?;
    let bits = PackedSpikes::pack(&input.unsqueeze(2)?.unsqueeze(2)?)?;
    assert_eq!(
        layer.forward_packed(&bits)?.data(),
        layer.0.forward(&bits.unpack()?)?.data()
    );
    Ok(())
}

#[test]
fn convolution_dispatch_and_nonfinite_semantics() -> Result<()> {
    use nn::{ConfiguredConvOptions, ConvPadding, ConvPaddingMode, functional::conv1d_configured};
    let x = Tensor::parameter(vec![1., 0., 0., 0., 0., 0., 0., 0., 0., 0.], [1, 10])?;
    let w = Tensor::parameter(vec![2., 3.], [1, 1, 2])?;
    let opts = ConfiguredConvOptions {
        padding: ConvPadding::Symmetric([1]),
        ..Default::default()
    };
    let s = spike_conv1d(&x, &w, None, opts)?;
    let seed = Tensor::new(
        (0..s.numel())
            .map(|i| if i == 1 { f64::INFINITY } else { 1. })
            .collect(),
        s.shape(),
    )?;
    let gw = s.gradients(std::slice::from_ref(&w), Some(&seed), false)?;
    assert_eq!(gw[0].data()[0], f64::INFINITY);
    assert!(gw[0].data()[1].is_nan());
    let nw = Tensor::new(vec![f64::INFINITY, 1.], [1, 1, 2])?;
    let y = spike_conv1d(&x, &nw, None, opts)?;
    assert!(y.data()[0].is_nan());
    for mode in [
        ConvPaddingMode::Reflect,
        ConvPaddingMode::Replicate,
        ConvPaddingMode::Circular,
    ] {
        let o = ConfiguredConvOptions {
            padding_mode: mode,
            ..opts
        };
        assert_eq!(
            spike_conv1d(&x, &w, None, o)?.data(),
            conv1d_configured(&x, &w, None, o)?.data()
        );
    }
    let f = x.to_dtype(DType::F32)?;
    let wf = w.to_dtype(DType::F32)?;
    let amp = xiyiml::amp::autocast(Default::default(), || spike_conv1d(&f, &wf, None, opts))?;
    assert_eq!(amp.dtype(), DType::BF16);
    assert_eq!(amp.data(), s.data());
    assert!(spike_conv1d(&x, &wf, None, opts).is_err());
    assert!(
        spike_conv1d(
            &x,
            &w,
            None,
            ConfiguredConvOptions {
                stride: [0],
                ..opts
            }
        )
        .is_err()
    );
    assert!(spike_conv1d(&x, &w, None, ConfiguredConvOptions { groups: 0, ..opts }).is_err());
    assert!(
        spike_conv1d(
            &x,
            &w,
            None,
            ConfiguredConvOptions {
                padding: ConvPadding::Explicit([[0, usize::MAX]]),
                ..opts
            }
        )
        .is_err()
    );
    assert_eq!(
        spike_conv1d(&Tensor::zeros(&[0, 1, 10])?, &w, None, opts)?.shape(),
        [0, 1, 11]
    );
    Ok(())
}
