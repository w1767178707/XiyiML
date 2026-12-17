use xiyiml::{
    DType, Result, Tensor,
    nn::{ConvNd, ConvNdConfig, LazyConv2d, LazyConvConfig, LazyConvTranspose2d, Module},
    random::Rng,
};

#[test]
fn output_padding_requires_transpose_in_eager_and_lazy_layers() -> Result<()> {
    let mut cfg = ConvNdConfig::new(4, 4, [3, 3]);
    cfg.stride = vec![2, 2];
    cfg.output_padding = vec![1, 0];
    let mut rng = Rng::new(7);
    let before = rng.snapshot();
    assert!(ConvNd::new(cfg.clone(), &mut rng).is_err());
    assert_eq!(before, rng.snapshot());
    cfg.transposed = true;
    let x = Tensor::ones(&[1, 4, 3, 3])?;
    let expected = ConvNd::new(cfg, &mut rng)?.forward(&x)?;
    assert_eq!(expected.shape(), [1, 4, 8, 7]);

    let mut lazy = LazyConvConfig::new(4, [3, 3]);
    lazy.stride = [2, 2];
    lazy.output_padding = [1, 0];
    assert!(LazyConv2d::new(lazy.clone(), 7).is_err());
    let actual = LazyConvTranspose2d::new(lazy, 7)?.forward(&x)?;
    assert_eq!(actual.shape(), expected.shape());
    Ok(())
}

fn coordinates(mut offset: usize, shape: &[usize]) -> Vec<usize> {
    let mut result = vec![0; shape.len()];
    for (coord, &extent) in result.iter_mut().zip(shape).rev() {
        *coord = offset % extent;
        offset /= extent;
    }
    result
}

fn values(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| ((i % 13) as f64 - 6.) * (1. / 7.) + ((i % 3) as f64 - 1.) * 0.03)
        .collect()
}

fn reference(
    rank: usize,
    transposed: bool,
    dtype: DType,
    centered_width: Option<usize>,
) -> Result<()> {
    let first = 3 - rank;
    let mut cfg = ConvNdConfig::new(4, 6, &[2, 3, 2][first..]);
    cfg.groups = 2;
    cfg.transposed = transposed;
    cfg.padding = vec![1; rank];
    cfg.stride = [1, 2, 2][first..].to_vec();
    cfg.dilation = [1, 2, 1][first..].to_vec();
    if transposed {
        cfg.output_padding = [0, 1, 1][first..].to_vec();
    }
    if centered_width.is_some() {
        cfg.kernel_size[rank - 1] = 3;
        cfg.stride[rank - 1] = 1;
        cfg.output_padding[rank - 1] = 0;
    }
    let mut model = ConvNd::new(cfg.clone(), &mut Rng::new(11))?;
    model.weight = model.weight.to_dtype(dtype)?.detach();
    model.weight.set_requires_grad(true)?;
    let bias = model.bias.as_ref().unwrap().to_dtype(dtype)?.detach();
    bias.set_requires_grad(true)?;
    model.bias = Some(bias.clone());
    let shape = [&[2, 4][..], &[4, 5, centered_width.unwrap_or(7)][first..]].concat();
    let input = Tensor::new_with_dtype(values(shape.iter().product()), shape.clone(), dtype)?;
    input.set_requires_grad(true)?;
    let out = model.forward(&input)?;
    let os = out.shape();
    let seed = Tensor::new_with_dtype(values(out.numel()), os.clone(), dtype)?;
    let gradients = out.gradients(
        &[input.clone(), model.weight.clone(), bias.clone()],
        Some(&seed),
        false,
    )?;
    let (x, w, b, g) = (input.data(), model.weight.data(), bias.data(), seed.data());
    let (ni, no, nk) = (
        shape[2..].iter().product::<usize>(),
        os[2..].iter().product::<usize>(),
        cfg.kernel_size.iter().product::<usize>(),
    );
    let mut y: Vec<_> = (0..out.numel()).map(|i| b[(i / no) % 6]).collect();
    let mut dx = vec![0.; x.len()];
    let mut dw = vec![0.; w.len()];
    let mut db = vec![0.; b.len()];
    let (channels, group_inputs, group_outputs, pos_shape, mapped_shape) = if transposed {
        (4, 2, 3, &shape[2..], &os[2..])
    } else {
        (6, 3, 2, &os[2..], &shape[2..])
    };
    for n in 0..shape[0] {
        for channel in 0..channels {
            for p in 0..pos_shape.iter().product() {
                let position = coordinates(p, pos_shape);
                for inner in 0..group_outputs {
                    'tap: for tap in 0..nk {
                        let kernel = coordinates(tap, &cfg.kernel_size);
                        let mut mapped = 0;
                        for a in 0..rank {
                            let padded = position[a] * cfg.stride[a] + kernel[a] * cfg.dilation[a];
                            if padded < cfg.padding[a] || padded - cfg.padding[a] >= mapped_shape[a]
                            {
                                continue 'tap;
                            }
                            mapped = mapped * mapped_shape[a] + padded - cfg.padding[a];
                        }
                        let other = channel / group_inputs * group_outputs + inner;
                        let (xi, yi) = if transposed {
                            ((n * 4 + channel) * ni + p, (n * 6 + other) * no + mapped)
                        } else {
                            ((n * 4 + other) * ni + mapped, (n * 6 + channel) * no + p)
                        };
                        let wi = (channel * group_outputs + inner) * nk + tap;
                        y[yi] += x[xi] * w[wi];
                        dx[xi] += g[yi] * w[wi];
                        dw[wi] += g[yi] * x[xi];
                    }
                }
            }
        }
    }
    for (i, &v) in g.iter().enumerate() {
        db[(i / no) % 6] += v;
    }
    for (tensor, expected) in [&out, &gradients[0], &gradients[1], &gradients[2]]
        .into_iter()
        .zip([y, dx, dw, db])
    {
        let reference = Tensor::new_with_dtype(expected, tensor.shape(), dtype)?;
        assert_eq!(tensor.data(), reference.data());
    }
    Ok(())
}

#[test]
fn dilated_grouped_kernels_and_gradients_match_scalar_order() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        for (rank, transposed) in [(1, false), (1, true), (2, true), (3, false), (3, true)] {
            for width in [None, Some(2), Some(7)] {
                reference(rank, transposed, dtype, width)?;
            }
        }
    }
    Ok(())
}
