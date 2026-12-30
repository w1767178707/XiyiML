use xiyiml::{
    DType, Result, Tensor, cpu,
    nn::functional::{ConvOptions, conv2d},
    no_grad,
    random::Rng,
};

fn parameter(shape: &[usize], dtype: DType, rng: &mut Rng) -> Result<Tensor> {
    let values = (0..shape.iter().product())
        .map(|_| 2. * rng.uniform() - 1.)
        .collect();
    let x = Tensor::new_with_dtype(values, shape, dtype)?;
    x.set_requires_grad(true)?;
    Ok(x)
}

#[test]
fn tiled_conv_matches_scalar_with_tail_groups_strided_inputs_and_gradients() -> Result<()> {
    let mut rng = Rng::new(73);
    for (batch, groups, ci, co, h, w, padding) in [
        (2, 2, 4, 8, 9, 11, [1, 0]),
        (2, 1, 3, 12, 13, 16, [0, 1]),
        (1, 1, 8, 8, 12, 18, [0, 0]),
        (3, 2, 8, 16, 17, 24, [1, 1]),
        // Reuse worker outputs across valid convolutions and shorter groups.
        (8, 1, 8, 16, 16, 16, [0, 0]),
        (5, 2, 8, 12, 14, 13, [1, 0]),
    ] {
        let [py, px] = padding;
        let oh = h + 2 * py - 2;
        let ow = w + 2 * px - 2;
        for dtype in [DType::F32, DType::F64] {
            let x = parameter(&[batch, ci * groups, w, h], dtype, &mut rng)?
                .transpose(2, 3)?
                .detach();
            x.set_requires_grad(true)?;
            let weight = parameter(&[co * groups, ci, 3, 3], dtype, &mut rng)?;
            let bias = parameter(&[co * groups], dtype, &mut rng)?;
            let opts = ConvOptions {
                groups,
                padding,
                stride: [1, 1],
                dilation: [1, 1],
            };
            let run = || conv2d(&x, &weight, Some(&bias), opts);
            let values = x.data();
            let kernel = weight.data();
            let biases = bias.data();
            let mut result = Vec::new();
            let mut seed = Vec::new();
            let mut dx = vec![0.; x.numel()];
            let mut dw = vec![0.; weight.numel()];
            let mut db = vec![0.; bias.numel()];
            for n in 0..batch {
                for oc in 0..groups * co {
                    for y in 0..oh {
                        for z in 0..ow {
                            let mut v = biases[oc];
                            let g = rng.uniform() - 0.5;
                            db[oc] += g;
                            for ic in 0..ci {
                                let channel = (n * groups + oc / co) * ci + ic;
                                for ky in 0..3 {
                                    let iy = (y + ky).wrapping_sub(py);
                                    for kx in 0..3 {
                                        let ix = (z + kx).wrapping_sub(px);
                                        if iy >= h || ix >= w {
                                            continue;
                                        }
                                        let i = (channel * h + iy) * w + ix;
                                        let k = ((oc * ci + ic) * 3 + ky) * 3 + kx;
                                        v += values[i] * kernel[k];
                                        dx[i] += g * kernel[k];
                                        dw[k] += g * values[i];
                                    }
                                }
                            }
                            result.push(if dtype == DType::F32 {
                                v as f32 as f64
                            } else {
                                v
                            });
                            seed.push(g);
                        }
                    }
                }
            }
            cpu::set_num_threads(1)?;
            assert_eq!(no_grad(run)?.data(), result);
            cpu::set_num_threads(4)?;
            let out = run()?;
            assert_eq!(out.data(), result);
            out.backward_with_grad(&seed)?;
            assert_eq!(x.grad().unwrap(), dx);
            assert_eq!(weight.grad().unwrap(), dw);
            assert_eq!(bias.grad().unwrap(), db);
        }
    }
    Ok(())
}

#[test]
fn skipped_padding_preserves_nonfinite_weight_and_upstream_semantics() -> Result<()> {
    let x = Tensor::new(vec![1.; 2 * 8 * 8], [1, 2, 8, 8])?;
    let mut w = vec![1.; 8 * 2 * 9];
    w[0] = f64::INFINITY;
    let options = ConvOptions {
        padding: [1, 1],
        stride: [1, 1],
        dilation: [1, 1],
        groups: 1,
    };
    let shape = [8, 2, 3, 3];
    let y = conv2d(&x, &Tensor::new(w, shape)?, None, options)?;
    assert_eq!(y.data()[0], 8.);
    assert_eq!(y.data()[9], f64::INFINITY);
    let weight = Tensor::parameter(vec![1.; 8 * 2 * 9], shape)?;
    let y = conv2d(&x, &weight, None, options)?;
    let mut seed = vec![1.; y.numel()];
    seed[0] = f64::INFINITY;
    y.backward_with_grad(&seed)?;
    let dw = weight.grad().unwrap();
    assert_eq!(dw[0], 49.);
    assert_eq!(dw[4], f64::INFINITY);
    Ok(())
}

#[test]
fn bias_gradient_preserves_per_channel_order_for_partial_blocks() -> Result<()> {
    let mut rng = Rng::new(21);
    let input = Tensor::from_f32_values(vec![1.; 3 * 5 * 9], vec![3, 1, 5, 9])?;
    let opts = ConvOptions {
        padding: [0; 2],
        stride: [1; 2],
        dilation: [1; 2],
        groups: 1,
    };
    for channels in [1, 3, 4, 5, 7, 8, 11, 16] {
        let weight = Tensor::from_f32_values(vec![1.; channels], vec![channels, 1, 1, 1])?;
        let bias = parameter(&[channels], DType::F32, &mut rng)?;
        let y = conv2d(&input, &weight, Some(&bias), opts)?;
        let mut expected = vec![0.; channels];
        let mut seed = Vec::new();
        for _ in 0..3 {
            for channel in &mut expected {
                for _ in 0..45 {
                    let v = rng.uniform() - 0.5;
                    *channel += v;
                    seed.push(v);
                }
            }
        }
        y.backward_with_grad(&seed)?;
        assert_eq!(bias.grad().unwrap(), expected);
    }
    Ok(())
}
