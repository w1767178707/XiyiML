use xiyiml::{
    Result, Tensor,
    nn::{self, AttentionOptions, SdpaBackend},
    no_grad,
    random::Rng,
};
use xiyiml_gpu::Gpu;

fn random(shape: &[usize], rng: &mut Rng) -> Result<Tensor> {
    let values = (0..shape.iter().product::<usize>())
        .map(|_| (2. * rng.uniform() - 1.) as f32)
        .collect();
    Tensor::from_f32_values(values, shape.to_vec())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn tiled_attention_matches_cpu_math() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(73);
    let comparisons: &[(&[_], &[_], &[_], AttentionOptions)] = &[
        (&[1, 1], &[1, 1], &[1, 1], Default::default()),
        (&[64, 64], &[64, 64], &[64, 64], Default::default()),
        (
            &[2, 65, 64],
            &[2, 71, 64],
            &[2, 71, 64],
            AttentionOptions::causal_upper_left(),
        ),
        (
            &[3, 193, 64],
            &[3, 257, 64],
            &[3, 257, 64],
            AttentionOptions::causal_lower_right(193, 257)?,
        ),
        (
            &[2, 128, 64],
            &[2, 256, 64],
            &[2, 256, 64],
            Default::default(),
        ),
        (
            &[1, 4, 288, 64],
            &[1, 2, 256, 64],
            &[1, 2, 256, 64],
            AttentionOptions {
                enable_gqa: true,
                scale: Some(-0.125),
                ..AttentionOptions::causal_lower_right(288, 256)?
            },
        ),
        (
            &[2, 5, 32],
            &[2, 64, 32],
            &[2, 64, 32],
            AttentionOptions::causal_lower_right(5, 64)?,
        ),
        (
            &[2, 3, 17, 67],
            &[3, 73, 67],
            &[2, 1, 73, 69],
            Default::default(),
        ),
        (
            &[31, 15],
            &[17, 15],
            &[17, 129],
            AttentionOptions::causal_lower_right(31, 17)?,
        ),
        (
            &[32, 64],
            &[32, 64],
            &[32, 64],
            AttentionOptions::causal_upper_left(),
        ),
        (
            &[2, 1, 33, 8],
            &[3, 65, 8],
            &[3, 65, 11],
            AttentionOptions {
                scale: Some(-0.5),
                ..Default::default()
            },
        ),
        (
            &[2, 6, 19, 127],
            &[1, 2, 37, 127],
            &[2, 2, 37, 5],
            AttentionOptions {
                enable_gqa: true,
                ..AttentionOptions::causal_lower_right(19, 37)?
            },
        ),
        (
            &[1, 4, 27, 128],
            &[1, 1, 64, 128],
            &[1, 1, 64, 128],
            AttentionOptions {
                enable_gqa: true,
                scale: Some(0.),
                ..Default::default()
            },
        ),
    ];
    for &(qs, ks, vs, opts) in comparisons {
        let q = random(qs, &mut rng)?;
        let k = random(ks, &mut rng)?;
        let v = random(vs, &mut rng)?;
        let expected = no_grad(|| {
            nn::with_sdpa_backend(SdpaBackend::Math, || {
                nn::scaled_dot_product_attention_with_options(&q, &k, &v, None, opts, None)
            })
        })?;
        let actual = gpu
            .scaled_dot_product_attention_with_options(
                &gpu.upload(&q)?,
                &gpu.upload(&k)?,
                &gpu.upload(&v)?,
                opts,
            )?
            .to_cpu()?;
        assert_eq!(actual.shape(), expected.shape());
        for (i, (a, b)) in actual.data().into_iter().zip(expected.data()).enumerate() {
            assert!(
                (a - b).abs() < 2e-5,
                "shape {qs:?}, {ks:?}, {vs:?}, at {i}: {a} vs {b}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn stable_running_max_and_masked_rows() -> Result<()> {
    let gpu = Gpu::new()?;
    let q = gpu.upload(&Tensor::from_f32_values(vec![1.; 33], vec![33, 1])?)?;
    let mut keys = vec![-2000.; 65];
    keys[31] = 1000.;
    keys[32] = 1001.;
    keys[64] = 1002.;
    let k = gpu.upload(&Tensor::from_f32_values(keys, vec![65, 1])?)?;
    let v = gpu.upload(&Tensor::from_f32_values(
        (0..65).map(|i| i as f32).collect(),
        vec![65, 1],
    )?)?;
    let out = gpu
        .scaled_dot_product_attention(&q, &k, &v, false)?
        .to_cpu()?;
    let expected =
        (31. * (-2f64).exp() + 32. * (-1f64).exp() + 64.) / ((-2f64).exp() + (-1f64).exp() + 1.);
    assert!(out.data().iter().all(|y| (y - expected).abs() < 2e-5));
    let masked = gpu.scaled_dot_product_attention_with_options(
        &q,
        &k,
        &v,
        AttentionOptions {
            causal: true,
            causal_offset: isize::MIN,
            ..Default::default()
        },
    )?;
    assert_eq!(masked.to_cpu()?.data(), vec![0.; 33]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn attention_rejects_incompatible_shapes_and_options() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(7);
    let x = gpu.upload(&random(&[2, 3, 8], &mut rng)?)?;
    for bad in [&[8][..], &[4, 3, 8], &[2, 3, 7], &[2, 4, 8]] {
        let k = gpu.upload(&random(bad, &mut rng)?)?;
        assert!(gpu.scaled_dot_product_attention(&x, &k, &x, false).is_err());
    }
    let bad_gqa = gpu.upload(&random(&[3, 3, 8], &mut rng)?)?;
    assert!(
        gpu.scaled_dot_product_attention_with_options(
            &bad_gqa,
            &x,
            &x,
            AttentionOptions {
                enable_gqa: true,
                ..Default::default()
            }
        )
        .is_err()
    );
    for options in [
        AttentionOptions {
            scale: Some(f64::NAN),
            ..Default::default()
        },
        AttentionOptions {
            scale: Some(f64::MAX),
            ..Default::default()
        },
        AttentionOptions {
            causal_offset: 1,
            ..Default::default()
        },
    ] {
        assert!(
            gpu.scaled_dot_product_attention_with_options(&x, &x, &x, options)
                .is_err()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn attention_gradients_match_cpu() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(120);
    type Case<'a> = (&'a [usize], &'a [usize], &'a [usize], AttentionOptions);
    let settings: &[Case<'_>] = &[
        (&[7, 9], &[13, 9], &[13, 5], Default::default()),
        (
            &[2, 37, 35],
            &[2, 1024, 35],
            &[2, 1024, 66],
            AttentionOptions::causal_lower_right(37, 1024)?,
        ),
        (&[35, 33], &[1025, 33], &[1025, 31], Default::default()),
        (
            &[2, 3, 35, 17],
            &[3, 48, 17],
            &[1, 1, 48, 65],
            AttentionOptions::causal_upper_left(),
        ),
        (
            &[1, 2, 21, 23],
            &[2, 1, 13, 23],
            &[2, 13, 35],
            AttentionOptions::causal_lower_right(21, 13)?,
        ),
        (
            &[1, 4, 67, 64],
            &[1, 2, 33, 64],
            &[1, 2, 33, 64],
            AttentionOptions {
                enable_gqa: true,
                scale: Some(-0.25),
                ..AttentionOptions::causal_lower_right(67, 33)?
            },
        ),
        (
            &[1, 6, 5, 25],
            &[2, 2, 31, 25],
            &[1, 2, 31, 7],
            AttentionOptions {
                enable_gqa: true,
                ..Default::default()
            },
        ),
        (
            &[4, 5],
            &[3, 5],
            &[3, 2],
            AttentionOptions {
                scale: Some(0.),
                ..Default::default()
            },
        ),
    ];
    for &(qs, ks, vs, options) in settings {
        let q = random(qs, &mut rng)?;
        let k = random(ks, &mut rng)?;
        let v = random(vs, &mut rng)?;
        for t in [&q, &k, &v] {
            t.set_requires_grad(true)?;
        }
        let y = nn::with_sdpa_backend(SdpaBackend::Math, || {
            nn::scaled_dot_product_attention_with_options(&q, &k, &v, None, options, None)
        })?;
        let dy = random(&y.shape(), &mut rng)?;
        y.backward_with_grad(&dy.data())?;
        let (a, b, c, d) = (
            gpu.upload(&q)?,
            gpu.upload(&k)?,
            gpu.upload(&v)?,
            gpu.upload(&dy)?,
        );
        let before = gpu.transfer_stats();
        let g = gpu.scaled_dot_product_attention_backward(&a, &b, &c, &d, options)?;
        let stats = gpu.transfer_stats().since(before);
        assert_eq!(
            (stats.submissions, stats.waits, stats.downloaded_bytes),
            (1, 0, 0)
        );
        if qs[0] == 1 && options.enable_gqa && ks[0] == 1 {
            assert_eq!(stats.uploaded_bytes, 0);
        }
        let copies = gpu.download(&[&g.grad_query, &g.grad_key, &g.grad_value])?;
        for (src, actual) in [&q, &k, &v].into_iter().zip(copies) {
            assert_eq!(src.shape(), actual.shape());
            for (i, (du, dv)) in src
                .grad()
                .unwrap()
                .into_iter()
                .zip(actual.data())
                .enumerate()
            {
                assert!(
                    (du - dv).abs() < 2e-5 * (1. + du.abs()),
                    "{qs:?}, {ks:?}, {vs:?} {:?}[{i}] {du} != {dv}",
                    src.shape()
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn shifted_mask_zero_gradient_and_shape_checks() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = gpu.upload(&random(&[32, 4], &mut Rng::new(3))?)?;
    let dx = gpu.scaled_dot_product_attention_backward(
        &x,
        &x,
        &x,
        &x,
        AttentionOptions {
            causal: true,
            causal_offset: isize::MIN,
            ..Default::default()
        },
    )?;
    for t in [dx.grad_query, dx.grad_key, dx.grad_value] {
        assert_eq!(t.to_cpu()?.data(), vec![0.; 128]);
    }
    assert!(
        gpu.scaled_dot_product_attention_backward(
            &x,
            &x,
            &x,
            &x.reshape(&[128])?,
            Default::default()
        )
        .is_err()
    );

    // Uniform probabilities and alternating keys give an exact check across a 16 MiB stripe.
    let q = gpu.upload(&Tensor::from_f32_values(vec![0.; 2049], vec![2049, 1])?)?;
    let k = gpu.upload(&Tensor::from_f32_values(
        [1., -1.].repeat(1024),
        vec![2048, 1],
    )?)?;
    let dy = gpu.upload(&Tensor::from_f32_values(vec![1.; 2049], vec![2049, 1])?)?;
    let grad = gpu.scaled_dot_product_attention_backward(&q, &k, &k, &dy, Default::default())?;
    assert_eq!(grad.grad_query.to_cpu()?.data(), vec![1.; 2049]);
    assert_eq!(grad.grad_key.to_cpu()?.data(), vec![0.; 2048]);
    assert_eq!(grad.grad_value.to_cpu()?.data(), vec![2049. / 2048.; 2048]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn wide_attention_with_interleaved_heads_matches_cpu() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut graph = nn::ForwardGraph::new();
    let x = graph.input();
    let q = graph.split_heads(x, 2)?;
    let k = graph.split_heads(x, 2)?;
    let v = graph.split_heads(x, 2)?;
    let s = graph.scaled_dot_product_attention(
        q,
        k,
        v,
        AttentionOptions {
            causal: true,
            causal_offset: -7,
            ..Default::default()
        },
    )?;
    graph.merge_heads(s)?;
    let net = gpu.accelerate_graph(&graph)?;
    let input = random(&[2, 160, 128], &mut Rng::new(45))?;
    let reference = no_grad(|| nn::Module::forward(&graph, &input))?;
    let got = net.predict(&input)?;
    assert_eq!(got.shape(), input.shape());
    for (x, y) in got.data().into_iter().zip(reference.data()) {
        assert!((x - y).abs() < 2e-5 * (1. + y.abs()), "{x} versus {y}");
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn causal_stripes_accumulate_across_query_boundaries() -> Result<()> {
    let gpu = Gpu::new()?;
    let (m, n) = (1031usize, 2051usize);
    let q = gpu.upload(&Tensor::from_f32_values(vec![0.; m], vec![m, 1])?)?;
    let k = gpu.upload(&Tensor::from_f32_values(vec![0.; n], vec![n, 1])?)?;
    let dy = gpu.upload(&Tensor::from_f32_values(vec![1.; m], vec![m, 1])?)?;
    let opts = AttentionOptions {
        causal: true,
        causal_offset: 121,
        ..Default::default()
    };
    let start = gpu.transfer_stats();
    let grads = gpu.scaled_dot_product_attention_backward(&q, &k, &k, &dy, opts)?;
    let stats = gpu.transfer_stats().since(start);
    assert_eq!(
        (
            stats.submissions,
            stats.downloaded_bytes,
            stats.uploaded_bytes
        ),
        (1, 0, 0)
    );
    let values = gpu.download(&[&grads.grad_query, &grads.grad_key, &grads.grad_value])?;
    for t in &values[..2] {
        assert!(t.data().iter().all(|&x| x == 0.));
    }
    let mut expected = vec![0.; n];
    for i in 0..m {
        let visible = i + 122;
        for p in &mut expected[..visible] {
            *p += 1. / visible as f64;
        }
    }
    for (a, b) in values[2].data().into_iter().zip(expected) {
        assert!((a - b).abs() < 2e-5 * (1. + b.abs()), "{a} versus {b}");
    }
    Ok(())
}
