use xiyiml::{
    DType, Result, Tensor,
    nn::{self, AttentionOptions, SdpaBackend},
    random::Rng,
};
use xiyiml_gpu::Gpu;

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn graph_reuses_mask_in_packed_head_training() -> Result<()> {
    use xiyiml::{
        loss,
        nn::Module,
        optim::{Optimizer, Sgd},
    };
    use xiyiml_gpu::Target;
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(251);
    let labels = [2, 5, 1];
    let resident = gpu.class_labels(&labels)?;
    for mask in [
        Tensor::from_bool((0..49).map(|i| i % 4 != 1).collect(), vec![7, 7])?,
        random(&[1, 2, 1, 7], &mut rng)?,
        random(&[3, 1, 7, 7], &mut rng)?,
        random(&[1, 2, 1, 256], &mut rng)?,
    ] {
        let len = *mask.shape().last().unwrap();
        let width = if len == 256 { 128 } else { 8 };
        let x = random(&[3, len, width], &mut rng)?;
        let gx = gpu.upload(&x)?;
        let h = nn::Linear::new(width, width, true, &mut rng)?;
        let mut g = nn::ForwardGraph::new();
        let a = g.apply(g.input(), &h)?;
        let q = g.split_heads(a, 2)?;
        let k = g.split_heads(a, 2)?;
        let v = g.split_heads(a, 2)?;
        let z = g.scaled_dot_product_attention_masked(q, k, v, &mask, Default::default())?;
        let y = g.merge_heads(z)?;
        g.mean_dim(y, 1, false)?;
        g.to_dtype(DType::F32)?;
        let mut net = gpu.accelerate_graph(&g)?;
        let mut sgd = Sgd::new(g.parameters(), 0.05)?;
        assert_eq!(net.fusion_report().packed_attention, 1);
        for _ in 0..3 {
            sgd.zero_grad();
            let pred = g.forward(&x)?;
            let loss = loss::cross_entropy(&pred, &labels)?;
            loss.backward()?;
            sgd.step()?;
            let start = gpu.transfer_stats();
            let actual = net.forward(&gx)?;
            let cost = net.step(&gx, Target::Resident(&resident), 0.05)?;
            let stats = gpu.transfer_stats().since(start);
            assert_eq!(
                (stats.uploaded_bytes, stats.downloaded_bytes, stats.waits),
                (0, 0, 0)
            );
            assert!((cost.to_cpu()?.item()? - loss.item()?).abs() < 3e-5);
            for (p, q) in pred.data().iter().zip(actual.to_cpu()?.data()) {
                assert!((p - q).abs() < 3e-5);
            }
        }
        let params = g.parameters().iter().map(Tensor::copy).collect::<Vec<_>>();
        net.sync_to_cpu()?;
        for (a, b) in g.parameters().iter().zip(params) {
            for (p, q) in a.data().iter().zip(b.data()) {
                assert!((p - q).abs() < 3e-5);
            }
        }
    }
    Ok(())
}

fn random(shape: &[usize], rng: &mut Rng) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product::<usize>())
            .map(|_| (2. * rng.uniform() - 1.) as f32)
            .collect(),
        shape.to_vec(),
    )
}

fn check(
    gpu: &Gpu,
    [qs, ks, vs]: [&[usize]; 3],
    mask: Tensor,
    options: AttentionOptions,
    compact: bool,
) -> Result<()> {
    let mut rng = Rng::new(111);
    let (q, k, v) = (
        random(qs, &mut rng)?,
        random(ks, &mut rng)?,
        random(vs, &mut rng)?,
    );
    for t in [&q, &k, &v] {
        t.set_requires_grad(true)?;
    }
    let y = nn::with_sdpa_backend(SdpaBackend::Math, || {
        nn::scaled_dot_product_attention_with_options(&q, &k, &v, Some(&mask), options, None)
    })?;
    let dy = random(&y.shape(), &mut rng)?;
    y.backward_with_grad(&dy.data())?;
    let (a, b, c, g) = (
        gpu.upload(&q)?,
        gpu.upload(&k)?,
        gpu.upload(&v)?,
        gpu.upload(&dy)?,
    );
    let m = gpu.upload_attention_mask(&mask)?;
    let stats = gpu.transfer_stats();
    let out = gpu.scaled_dot_product_attention_masked(&a, &b, &c, &m, options)?;
    let grad = gpu.scaled_dot_product_attention_masked_backward(&a, &b, &c, &m, &g, options)?;
    let counts = gpu.transfer_stats().since(stats);
    assert_eq!(
        (counts.submissions, counts.waits, counts.downloaded_bytes),
        (2, 0, 0)
    );
    if compact {
        assert_eq!(counts.uploaded_bytes, 0);
    }
    let actual = gpu.download(&[&out, &grad.grad_query, &grad.grad_key, &grad.grad_value])?;
    for ((src, expected), got) in [
        (&y, y.data()),
        (&q, q.grad().unwrap()),
        (&k, k.grad().unwrap()),
        (&v, v.grad().unwrap()),
    ]
    .into_iter()
    .zip(actual)
    {
        assert_eq!(src.shape(), got.shape());
        for (i, (a, b)) in expected.into_iter().zip(got.data()).enumerate() {
            assert!(
                (a - b).abs() <= 2e-5 * (1. + a.abs()),
                "{qs:?} mask {:?} at {i}: {a} != {b}",
                mask.shape()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn bool_masks_cover_grouped_heads_and_empty_rows() -> Result<()> {
    let gpu = Gpu::new()?;
    let mask = Tensor::from_bool(
        (0..131 * 157)
            .map(|i| i / 157 != 43 && i % 157 >= 35 && i % 7 != 2)
            .collect(),
        [131, 157],
    )?;
    check(
        &gpu,
        [&[1, 4, 131, 64], &[1, 2, 157, 64], &[1, 2, 157, 64]],
        mask,
        AttentionOptions {
            enable_gqa: true,
            causal: true,
            causal_offset: -5,
            scale: Some(-0.125),
        },
        true,
    )?;
    check(
        &gpu,
        [&[33, 5], &[13, 5], &[13, 65]],
        Tensor::from_bool(vec![false], vec![])?,
        Default::default(),
        true,
    )
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn additive_masks_match_cpu_for_all_broadcast_axes() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(777);
    check(
        &gpu,
        [&[2, 1, 145, 64], &[1, 2, 161, 64], &[1, 2, 161, 64]],
        random(&[1, 2, 145, 161], &mut rng)?,
        Default::default(),
        false,
    )?;
    for shape in [
        vec![19],
        vec![2, 1, 7, 1],
        vec![3, 7, 19],
        vec![2, 3, 1, 19],
    ] {
        let mask = random(&shape, &mut rng)?;
        check(
            &gpu,
            [&[2, 1, 7, 17], &[3, 19, 17], &[1, 3, 19, 9]],
            mask,
            AttentionOptions::causal_lower_right(7, 19)?,
            false,
        )?;
    }
    let mask = Tensor::from_f32_values(
        (0..2 * 67 * 129)
            .map(|i| {
                if i % 13 == 0 || i / 129 % 67 == 15 {
                    f32::NEG_INFINITY
                } else {
                    (i % 5) as f32 * 0.3
                }
            })
            .collect(),
        vec![2, 129, 67],
    )?
    .transpose_dim(-1, -2)?;
    check(
        &gpu,
        [&[2, 67, 16], &[2, 129, 16], &[2, 129, 16]],
        mask,
        Default::default(),
        true,
    )
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn invalid_masks_are_rejected() -> Result<()> {
    let gpu = Gpu::new()?;
    let t = random(&[5, 5], &mut Rng::new(122))?;
    assert!(gpu.upload_attention_mask(&t.to_dtype(DType::I64)?).is_err());
    let x = gpu.upload(&t)?;
    for shape in [vec![1, 5, 5], vec![3, 1], vec![4]] {
        let bad = gpu.upload(&random(&shape, &mut Rng::new(1))?)?;
        assert!(
            gpu.scaled_dot_product_attention_masked(&x, &x, &x, &bad, Default::default())
                .is_err()
        );
        assert!(
            gpu.scaled_dot_product_attention_masked_backward(
                &x,
                &x,
                &x,
                &bad,
                &x,
                Default::default()
            )
            .is_err()
        );
    }
    Ok(())
}
