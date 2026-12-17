use xiyiml::{
    DType, Result, Tensor,
    nn::{Conv2d, Conv2dConfig, ConvNd, ConvNdConfig, MaxPool2d, Module},
    no_grad,
    random::Rng,
};

// Traverse connections in output order as a scalar reference. Deliberately
// use non-dyadic values so a changed reduction order is observable in F64.
#[test]
fn grouped_stride_dilation_views_and_gradients_match_scalar_reductions() -> Result<()> {
    for (w, [kh, kw], stride, dilation, padding) in [
        (7, [2, 3], [1, 1], [1, 1], [1, 2]),
        (7, [2, 3], [2, 3], [2, 1], [0, 4]),
        (7, [2, 3], [3, 1], [1, 3], [4, 1]),
        (7, [2, 3], [2, 1], [2, 1], [3, 1]),
        (7, [2, 3], [1, 1], [1, 1], [0, 0]),
        (4, [3, 3], [1, 1], [1, 1], [0, 0]),
        (3, [3, 3], [1, 1], [1, 1], [0, 0]),
        (7, [3, 3], [2, 2], [1, 1], [1, 1]),
        (8, [3, 3], [1, 2], [2, 1], [3, 1]),
        (9, [1, 3], [1, 2], [1, 1], [0, 0]),
        (8, [3, 3], [2, 2], [1, 1], [0, 0]),
        (7, [2, 2], [2, 2], [1, 1], [0, 0]),
        (9, [4, 4], [4, 4], [1, 1], [0, 0]),
        (8, [2, 4], [1, 4], [2, 1], [1, 0]),
        (9, [1, 1], [1, 1], [1, 1], [0, 0]),
    ] {
        let (n, cin, cout, groups, h) = (2, 4, 6, 2, 5);
        let ci = cin / groups;
        let values = |len, seed| {
            (0..len)
                .map(|i: usize| ((i * 177 + seed) as f64).sin() * 2.1)
                .collect()
        };
        let layer = Conv2d::new(
            Conv2dConfig {
                in_channels: cin,
                out_channels: cout,
                kernel_size: [kh, kw],
                groups,
                stride,
                dilation,
                padding,
                bias: true,
            },
            &mut Rng::new(37),
        )?;
        let input =
            Tensor::parameter(values(n * cin * w * h, 167), vec![n, cin, w, h])?.transpose(2, 3)?;
        let bias = layer.bias.as_ref().unwrap();
        let x = input.data();
        let k = layer.weight.data();
        let b = bias.data();
        let out = layer.forward(&input)?;
        let oh = (h + 2 * padding[0] - (kh - 1) * dilation[0] - 1) / stride[0] + 1;
        let ow = (w + 2 * padding[1] - (kw - 1) * dilation[1] - 1) / stride[1] + 1;
        assert_eq!(out.shape(), [n, cout, oh, ow]);
        let seed = Tensor::new(values(out.numel(), 71), out.shape())?;
        let g = seed.data();
        let mut dx = vec![0.; x.len()];
        let mut dk = vec![0.; k.len()];
        let mut db = vec![0.; cout];
        let mut reference = Vec::new();
        for batch in 0..n {
            for channel in 0..cout {
                let group = channel / (cout / groups);
                for oy in 0..oh {
                    for ox in 0..ow {
                        let dy = g[reference.len()];
                        db[channel] += dy;
                        let mut sum = b[channel];
                        for ic in 0..ci {
                            for ky in 0..kh {
                                for kx in 0..kw {
                                    let iy = (oy * stride[0] + ky * dilation[0]) as isize
                                        - padding[0] as isize;
                                    let ix = (ox * stride[1] + kx * dilation[1]) as isize
                                        - padding[1] as isize;
                                    if !(0..h as isize).contains(&iy)
                                        || !(0..w as isize).contains(&ix)
                                    {
                                        continue;
                                    }
                                    let i = (((batch * cin + group * ci + ic) * h + iy as usize)
                                        * w)
                                        + ix as usize;
                                    let j = ((channel * ci + ic) * kh + ky) * kw + kx;
                                    sum += x[i] * k[j];
                                    dx[i] += dy * k[j];
                                    dk[j] += dy * x[i];
                                }
                            }
                        }
                        reference.push(sum);
                    }
                }
            }
        }
        assert_eq!(out.data(), reference);
        assert_eq!(no_grad(|| layer.forward(&input))?.data(), reference);
        // Freezing the input exercises the weight-only numeric adjoint.
        let frozen = layer.forward(&input.detach())?;
        let dw = frozen.gradients(std::slice::from_ref(&layer.weight), Some(&seed), false)?;
        assert_eq!(dw[0].data(), dk);
        let actual = out.gradients(&[input, layer.weight, bias.clone()], Some(&seed), false)?;
        assert_eq!(actual[0].data(), dx);
        assert_eq!(actual[1].data(), dk);
        assert_eq!(actual[2].data(), db);
    }
    Ok(())
}

#[test]
fn wide_nd_padding_and_ignored_nonfinite_taps_keep_their_semantics() -> Result<()> {
    let mut config = ConvNdConfig::new(1, 1, [1, 1]);
    config.padding = vec![usize::MAX / 2 + 4, 0];
    config.stride = vec![usize::MAX, 1];
    let wide = ConvNd::new(config, &mut Rng::new(13))?;
    let x = Tensor::parameter(vec![1.5], vec![1, 1, 1, 1])?;
    let y = wide.forward(&x)?;
    assert_eq!(y.shape(), [1, 1, 2, 1]);
    assert_eq!(y.data(), vec![wide.bias.as_ref().unwrap().item()?; 2]);
    y.backward_with_grad(&[1., 2.])?;
    assert_eq!(x.grad().unwrap(), [0.]);
    assert_eq!(wide.weight.grad().unwrap(), [0.]);
    assert_eq!(wide.bias.as_ref().unwrap().grad().unwrap(), [3.]);

    let layer = Conv2d::new(
        Conv2dConfig {
            padding: [1, 1],
            bias: false,
            ..Default::default()
        },
        &mut Rng::new(14),
    )?;
    let mut taps = vec![f64::NAN; 9];
    taps[4] = 2.5;
    layer.weight.assign(&taps)?;
    assert_eq!(layer.forward(&x)?.item()?, 3.75);
    // A width-three input enters the three-tap kernel. The left tap
    // contributes only from the second output column onward.
    let wide_x = Tensor::new(vec![2., 3., 4.], [1, 1, 1, 3])?;
    taps[5] = 0.;
    layer.weight.assign(&taps)?;
    let y = layer.forward(&wide_x)?;
    let values = y.data();
    assert_eq!(values[0], 5.);
    assert!(values[1].is_nan() && values[2].is_nan());
    y.backward_with_grad(&[f64::NAN, 1., 2.])?;
    let dw = layer.weight.grad().unwrap();
    assert_eq!(dw[3], 8.);
    assert!(dw[4].is_nan() && dw[5].is_nan());
    assert_eq!(&dw[..3], &[0.; 3]);
    assert_eq!(&dw[6..], &[0.; 3]);
    Ok(())
}

#[test]
fn numeric_adjoint_follows_current_gradient_flags_and_keeps_version_guards() -> Result<()> {
    let layer = Conv2d::new(
        Conv2dConfig {
            kernel_size: [1, 1],
            ..Default::default()
        },
        &mut Rng::new(27),
    )?;
    layer.weight.assign(&[3.0])?;
    let x = Tensor::new(vec![1., 2., 3., 4.], vec![1, 1, 2, 2])?;
    layer.forward(&x)?.sum()?.backward()?;
    assert!(x.grad().is_none());
    assert_eq!(layer.weight.grad().unwrap(), [10.]);
    let bias = layer.bias.as_ref().unwrap();
    assert_eq!(bias.grad().unwrap(), [4.]);
    layer.weight.zero_grad();
    bias.zero_grad();
    let out = layer.forward(&x)?;
    x.set_requires_grad(true)?;
    layer.weight.set_requires_grad(false)?;
    bias.set_requires_grad(false)?;
    assert!(out.sum()?.backward().is_err());
    layer.forward(&x)?.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [3.; 4]);
    assert!(layer.weight.grad().is_none() && bias.grad().is_none());
    let out = layer.forward(&x)?;
    layer.weight.assign(&[7.0])?;
    assert!(out.sum()?.backward().is_err());
    Ok(())
}

#[test]
fn maxpool_no_grad_and_selection_match_for_strided_odd_windows_and_nan_ties() -> Result<()> {
    let pool = MaxPool2d::new([2, 3], [1, 2], [1, 1])?;
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(
            vec![-0., 0., 1., 4., 4., f64::NAN, f64::NAN, 2., 2., 3., -3., 0.],
            vec![1, 1, 3, 4],
            dtype,
        )?
        .transpose(2, 3)?;
        x.set_requires_grad(true)?;
        let (with_indices, indices) = pool.forward_with_indices(&x)?;
        let no_grad = no_grad(|| pool.forward(&x))?;
        assert!(!no_grad.requires_grad());
        assert_eq!(
            with_indices
                .data()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>(),
            no_grad
                .data()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        );
        let mut expected = vec![0.; x.numel()];
        for i in indices.data_i64()? {
            expected[i as usize] += 1.;
        }
        with_indices.backward_with_grad(&vec![1.; with_indices.numel()])?;
        assert_eq!(x.grad().unwrap(), expected);
    }
    Ok(())
}

#[test]
fn adjacent_pair_pool_handles_odd_row_tail_multiple_planes_and_last_nan() -> Result<()> {
    let pool = MaxPool2d::new([2, 2], [1, 2], [0, 0])?;
    let plane = [
        -0.,
        0.,
        1.,
        2.,
        99.,
        -1.,
        -1.,
        f64::NAN,
        f64::NAN,
        99.,
        2.,
        2.,
        4.,
        4.,
        99.,
    ];
    let x = Tensor::parameter(plane.repeat(2), vec![2, 3, 5])?;
    let (out, indices) = pool.forward_with_indices(&x)?;
    assert_eq!(indices.data_i64()?, [0, 8, 10, 8].repeat(2));
    assert_eq!(out.data()[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(out.data().iter().filter(|v| v.is_nan()).count(), 4);
    assert_eq!(
        no_grad(|| pool.forward(&x))?
            .data()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        out.data().iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    out.backward_with_grad(&[1.; 8])?;
    let mut g = [0.0; 15];
    g[0] = 1.;
    g[8] = 2.;
    g[10] = 1.;
    assert_eq!(x.grad().unwrap(), g.repeat(2));
    Ok(())
}

#[test]
fn f32_pooling_quiets_the_last_selected_nan_and_preserves_its_payload() -> Result<()> {
    let x = Tensor::from_f32_bits(
        vec![0x7fc0_0001, 0x8000_0000, 0x3f80_0000, 0xff80_1234],
        [1, 2, 2],
    )?;
    let pool = MaxPool2d::new([2, 2], [2, 2], [0, 0])?;
    let (gathered, indices) = pool.forward_with_indices(&x)?;
    assert_eq!(indices.data_i64()?, [3]);
    assert_eq!(gathered.data_f32_bits()?, [0xffc0_1234]);
    assert_eq!(
        no_grad(|| pool.forward(&x))?.data_f32_bits()?,
        [0xffc0_1234]
    );
    Ok(())
}
