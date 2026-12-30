use xiyiml::{
    Result, Tensor,
    nn::{self, VarlenAttentionOptions},
};
use xiyiml_gpu::{Gpu, GpuTensor};

fn data(shape: &[usize], offset: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| (((i * 23 + offset) % 103) as f32 - 51.) / 54.)
            .collect(),
        shape.to_vec(),
    )
}

fn close(x: &GpuTensor, expected: &[f64]) -> Result<()> {
    assert_eq!(x.numel(), expected.len());
    for (i, (&a, &b)) in x.to_cpu()?.data().iter().zip(expected).enumerate() {
        assert!(
            a == b || (a - b).abs() <= 5e-5 * (1. + b.abs()),
            "element {i}: {a} vs {b}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn packed_forward_backward_and_windows() -> Result<()> {
    let gpu = Gpu::new()?;
    for (dim, width) in [(7, 5), (65, 67)] {
        for window in [[-1, -1], [-1, 0], [1, 2]] {
            let q = data(&[10, 4, dim], 2)?;
            let k = data(&[78, 2, dim], 4)?;
            let v = data(&[78, 2, width], 9)?;
            for x in [&q, &k, &v] {
                x.set_requires_grad(true)?;
            }
            let mut options = VarlenAttentionOptions::new(&[0, 4, 4, 7, 10], &[0, 2, 5, 75, 78]);
            options.enable_gqa = true;
            options.window_size = window;
            let (y, logs) = nn::varlen_attn_with_lse(&q, &k, &v, options)?;
            let dy = data(&y.shape(), 1)?;
            let dl = data(&logs.shape(), 8)?;
            y.mul(&dy)?.sum()?.add(&logs.mul(&dl)?.sum()?)?.backward()?;
            let qg = gpu.upload(&q)?;
            let kg = gpu.upload(&k)?;
            let vg = gpu.upload(&v)?;
            let (yg, lg) = gpu.varlen_attn_with_lse(&qg, &kg, &vg, options)?;
            assert_eq!(yg.shape(), y.shape());
            assert_eq!(lg.shape(), logs.shape());
            close(&yg, &y.data())?;
            close(&lg, &logs.data())?;
            let g = gpu.varlen_attn_backward(
                &qg,
                &kg,
                &vg,
                &gpu.upload(&dy)?,
                Some(&gpu.upload(&dl)?),
                options,
            )?;
            close(&g.grad_query, &q.grad().unwrap())?;
            close(&g.grad_key, &k.grad().unwrap())?;
            close(&g.grad_value, &v.grad().unwrap())?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn paged_cache_and_invalid_bounds() -> Result<()> {
    let gpu = Gpu::new()?;
    let q = data(&[7, 2, 3], 7)?;
    let k = data(&[5, 3, 2, 3], 17)?;
    let v = data(&[5, 3, 2, 4], 8)?;
    let pages = Tensor::from_i64(vec![4, 1, -1, 0, 3, 2], [2, 3])?;
    let mut options = VarlenAttentionOptions::paged(&[0, 4, 7], &[5, 8], &pages);
    options.window_size = [2, 0];
    if gpu.supports_cable_f64() {
        let double = |x: &Tensor| x.to_dtype(xiyiml::DType::F64);
        let (q, k, v) = (double(&q)?, double(&k)?, double(&v)?);
        let mut f64_options = options;
        f64_options.scale = Some(0.3924731944321);
        let expected = nn::varlen_attn(&q, &k, &v, f64_options)?;
        let (q, k, v) = (
            gpu.upload_f64(&q)?,
            gpu.upload_f64(&k)?,
            gpu.upload_f64(&v)?,
        );
        let actual = gpu.varlen_attn_f64(&q, &k, &v, f64_options)?.to_cpu()?;
        assert_eq!(actual.shape(), expected.shape());
        for (x, y) in actual.data().into_iter().zip(expected.data()) {
            assert!((x - y).abs() <= 1e-11 * (1. + y.abs()), "{x} != {y}");
        }
        f64_options.seqused_k = Some(&[7, 8]);
        assert!(gpu.varlen_attn_f64(&q, &k, &v, f64_options).is_err());
    }
    let expected = nn::varlen_attn(&q, &k, &v, options)?;
    let (q, k, v) = (gpu.upload(&q)?, gpu.upload(&k)?, gpu.upload(&v)?);
    close(&gpu.varlen_attn(&q, &k, &v, options)?, &expected.data())?;
    options.seqused_k = Some(&[7, 8]);
    assert!(gpu.varlen_attn(&q, &k, &v, options).is_err());
    options.cu_seq_q = &[0, 1, 6];
    assert!(gpu.varlen_attn(&q, &k, &v, options).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn flex_grouped_heads_and_fully_masked_queries() -> Result<()> {
    let gpu = Gpu::new()?;
    let mask = nn::BlockMask::new([1, 4, 5, 6], [2, 2], |_, h, i, j| {
        i != 0 && (j + h) % 3 != i % 3 && j <= i + 1
    })?;
    let options = nn::AttentionOptions {
        enable_gqa: true,
        scale: Some(0.25),
        ..Default::default()
    };
    let graph = nn::ForwardGraph::build(|g, x| g.tanh(x))?;
    let model = gpu.accelerate_graph(&graph)?;
    let gm = gpu.upload_block_mask(&mask)?;
    for modified in [true, false] {
        let q = data(&[2, 4, 5, 3], 4)?;
        let k = data(&[2, 2, 6, 3], 9)?;
        let v = data(&[2, 2, 6, 4], 11)?;
        for x in [&q, &k, &v] {
            x.set_requires_grad(true)?;
        }
        let f = |s: &Tensor, _: nn::ScoreTile<'_>| s.tanh();
        let y = nn::flex_attention(
            &q,
            &k,
            &v,
            modified.then_some(&f as &nn::ScoreMod<'_>),
            Some(&mask),
            options,
        )?;
        let dy = data(&y.shape(), 1)?;
        y.backward_with_grad(&dy.data())?;
        let qg = gpu.upload(&q)?;
        let kg = gpu.upload(&k)?;
        let vg = gpu.upload(&v)?;
        let modifier = modified.then_some(&model);
        let yg = gpu.flex_attention(&qg, &kg, &vg, modifier, Some(&gm), options)?;
        close(&yg, &y.data())?;
        let grad = gpu
            .flex_attention_backward(
                &qg,
                &kg,
                &vg,
                &gpu.upload(&dy)?,
                modifier,
                Some(&gm),
                options,
            )?
            .attention;
        close(&grad.grad_query, &q.grad().unwrap())?;
        close(&grad.grad_key, &k.grad().unwrap())?;
        close(&grad.grad_value, &v.grad().unwrap())?;
    }
    Ok(())
}

#[test]
#[ignore = "run with python tools/check_torch_gpu_attention_ext.py"]
fn torch_cuda_reference() -> Result<()> {
    let double = std::env::var_os("XIYIML_CUDA_ATTENTION_EXT64");
    let tolerance = if double.is_some() { 1e-10 } else { 5e-5 };
    let Some(path) = double
        .clone()
        .or_else(|| std::env::var_os("XIYIML_CUDA_ATTENTION_EXT"))
    else {
        eprintln!("No CUDA fixtures supplied. Run python tools/check_torch_gpu_attention_ext.py");
        return Ok(());
    };
    let text = std::fs::read_to_string(path).unwrap();
    let gpu = Gpu::new()?;
    let shape = |s: &str| {
        s.split(',')
            .map(|i| i.parse::<usize>().unwrap())
            .collect::<Vec<_>>()
    };
    let graph = nn::ForwardGraph::build(|g, x| g.tanh(x))?;
    let mask = nn::BlockMask::new([1, 4, 7, 9], [2, 2], |_, h, i, j| {
        i != 0 && (j + h) % 3 != i % 3 && j <= i + 1
    })?;
    let gm = double
        .is_none()
        .then(|| gpu.upload_block_mask(&mask))
        .transpose()?;
    let gm64 = double
        .is_some()
        .then(|| gpu.upload_block_mask_f64(&mask))
        .transpose()?;
    let model = double
        .is_none()
        .then(|| gpu.accelerate_graph(&graph))
        .transpose()?;
    let mut total = 0;
    let mut peak = 0f64;
    for (n, line) in text.lines().enumerate() {
        let r: Vec<_> = line.split('\t').collect();
        macro_rules! evaluate {
            ($ty:ty,$ctor:ident,$upload:ident,$model:expr,$mask:expr,$flex_attention:ident,$flex_attention_backward:ident,$varlen_attn_with_lse:ident,$varlen_attn_backward:ident) => {{
                let upload = |s: &str, dims: Vec<usize>| {
                    let data = s.split(',').map(|i| i.parse::<$ty>().unwrap()).collect();
                    gpu.$upload(&Tensor::$ctor(data, dims)?)
                };
                let q = upload(r[5], shape(r[2]))?;
                let k = upload(r[6], shape(r[3]))?;
                let v = upload(r[7], shape(r[4]))?;
                let mut out = q.shape().to_vec();
                *out.last_mut().unwrap() = *v.shape().last().unwrap();
                let dy = upload(r[8], out)?;
                let (y, g, logs) = match r[0] {
                    "flex" => {
                        let opt = nn::AttentionOptions {
                            enable_gqa: true,
                            ..Default::default()
                        };
                        let f = (r[1] == "1").then_some($model);
                        let y = gpu.$flex_attention(&q, &k, &v, f, $mask, opt)?;
                        let g = gpu.$flex_attention_backward(&q, &k, &v, &dy, f, $mask, opt)?;
                        (y, g.attention, None)
                    }
                    "packed" => {
                        let mut args = r[1].splitn(3, ',');
                        let l = args.next().unwrap().parse().unwrap();
                        let h = args.next().unwrap().parse().unwrap();
                        let bounds = shape(args.next().unwrap());
                        let (a, b) = bounds.split_at(bounds.len() / 2);
                        let mut opt = VarlenAttentionOptions::new(a, b);
                        opt.enable_gqa = true;
                        opt.window_size = [l, h];
                        let (y, logs) = gpu.$varlen_attn_with_lse(&q, &k, &v, opt)?;
                        let dl = upload(r[9], logs.shape().to_vec())?;
                        let g = gpu.$varlen_attn_backward(&q, &k, &v, &dy, Some(&dl), opt)?;
                        (y, g, Some(logs))
                    }
                    _ => unreachable!(),
                };
                [y, g.grad_query, g.grad_key, g.grad_value]
                    .into_iter()
                    .chain(logs)
                    .map(|v| v.to_cpu())
                    .collect::<Result<Vec<_>>>()?
            }};
        }
        let result = if double.is_some() {
            evaluate!(
                f64,
                new,
                upload_f64,
                &graph,
                gm64.as_ref(),
                flex_attention_f64,
                flex_attention_backward_f64,
                varlen_attn_with_lse_f64,
                varlen_attn_backward_f64
            )
        } else {
            evaluate!(
                f32,
                from_f32_values,
                upload,
                model.as_ref().unwrap(),
                gm.as_ref(),
                flex_attention,
                flex_attention_backward,
                varlen_attn_with_lse,
                varlen_attn_backward
            )
        };
        for (slot, x) in result.into_iter().enumerate() {
            let expected: Vec<_> = r[10 + slot]
                .split(',')
                .map(|i| i.parse::<f64>().unwrap())
                .collect();
            let actual = x.data();
            assert_eq!(actual.len(), expected.len());
            total += actual.len();
            for (i, (&a, b)) in actual.iter().zip(expected).enumerate() {
                if a == b {
                    continue;
                }
                let error = (a - b).abs();
                peak = peak.max(error);
                assert!(
                    error <= tolerance * (1. + b.abs()),
                    "CUDA case {n} output {slot} element {i}: {a} vs {b}"
                );
            }
        }
    }
    println!(
        "CUDA attention: {} cases, {total} scalar comparisons, max absolute error {peak:e}",
        text.lines().count()
    );
    assert!(total > 0);
    Ok(())
}
