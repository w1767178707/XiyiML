use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{ForwardGraph, Linear, Module},
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Gpu, Target, TransferStats};

fn data(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 31 + 9) % 97) as f32 / 64. - 0.8)
            .collect(),
        shape.to_vec(),
    )
}
fn close(id: usize, x: &Tensor, y: &Tensor) {
    assert_eq!(x.shape(), y.shape());
    for (j, (a, b)) in x.data().into_iter().zip(y.data()).enumerate() {
        assert!(
            (a - b).abs() < 4e-5 * (1. + b.abs()),
            "op {id} element {j}: {a} vs {b}"
        );
    }
}
fn step(gpu: &Gpu, id: usize, g: ForwardGraph<'_>, x: &Tensor) -> Result<()> {
    g.to_dtype(DType::F32)?;
    let mut fast = gpu.accelerate_graph(&g)?;
    assert!(fast.cpu_layers().is_empty());
    let gx = gpu.upload(x)?;
    let labels = (0..x.shape()[0]).map(|i| i % 4).collect::<Vec<_>>();
    let resident = gpu.class_labels(&labels)?;
    let mut opt = Sgd::new(g.parameters(), 0.08)?;
    for _ in 0..2 {
        opt.zero_grad();
        let cpu = g.forward(x)?;
        let l = loss::cross_entropy(&cpu, &labels)?;
        l.backward()?;
        opt.step()?;
        let start = gpu.transfer_stats();
        let result = fast.forward(&gx)?;
        let value = fast.step(&gx, Target::Resident(&resident), 0.08)?;
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                submissions: 2,
                ..Default::default()
            }
        );
        close(id, &cpu, &result.to_cpu()?);
        close(id, &l, &value.to_cpu()?);
    }
    let expected = g.parameters().iter().map(Tensor::copy).collect::<Vec<_>>();
    fast.sync_to_cpu()?;
    for (a, b) in expected.iter().zip(g.parameters()) {
        close(id, a, &b);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn branch_programs_preserve_shared_slots_and_choice_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(871);
    let x = data(&[29, 4])?;
    for i in 0..3 {
        let p = Linear::new(4, 4, true, &mut rng)?;
        let g = ForwardGraph::build(|g, x| {
            let h = g.apply_named(x, "projection", &p)?;
            match i {
                0 => {
                    let a = g.relu(h)?;
                    let b = g.silu(h)?;
                    let c = g.logaddexp(a, b)?;
                    let d = g.logaddexp2(b, a)?;
                    let v = g.hypot(c, d)?;
                    g.powf(v, 1.5)
                }
                1 => {
                    let a = g.affine(h, 0.2, 1.1)?;
                    let b = g.mul(a, a)?;
                    let c = g.div(h, b)?;
                    let d = g.sub(c, a)?;
                    let e = g.maximum(d, c)?;
                    let f = g.minimum(e, e)?;
                    let z = g.atan2(f, b)?;
                    g.add(z, z)
                }
                _ => {
                    let a = g.affine(h, 0., 0.)?;
                    let b = g.square(a)?;
                    let c = g.atan2(b, a)?;
                    g.add(c, h)
                }
            }
        })?;
        g.to_dtype(DType::F32)?;
        let model = gpu.accelerate_graph(&g)?;
        assert_eq!(model.fusion_report().pointwise_eliminated, [5, 7, 3][i]);
        step(&gpu, i, g, &x)?;
    }
    let mask = Linear::new(4, 4, true, &mut rng)?;
    let graph = ForwardGraph::build(|g, x| {
        let m = g.apply(x, &mask)?;
        let neg = g.neg(x)?;
        g.where_positive(m, x, neg)
    })?;
    graph.to_dtype(DType::F32)?;
    let mut model = gpu.accelerate_graph(&graph)?;
    assert!(!model.supports_training());
    assert!(model.train_batch(&x, &[0; 29], 0.01).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn scalar_functions_in_custom_training_graphs() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(1234);
    let x = data(&[9, 4])?;
    for i in 0..24 {
        let p = Linear::new(4, 4, true, &mut rng)?;
        let mut g = ForwardGraph::new();
        let raw = g.apply(g.input(), &p)?;
        let a = g.affine(raw, 0.08, if i == 21 { 1.5 } else { 0.45 })?;
        match i {
            0 => g.reciprocal(a)?,
            1 => g.floor(a)?,
            2 => g.ceil(a)?,
            3 => g.round(a)?,
            4 => g.sign(a)?,
            5 => g.trunc(a)?,
            6 => g.frac(a)?,
            7 => g.neg(a)?,
            8 => g.exp2(a)?,
            9 => g.log2(a)?,
            10 => g.log10(a)?,
            11 => g.log1p(a)?,
            12 => g.expm1(a)?,
            13 => g.tan(a)?,
            14 => g.atan(a)?,
            15 => g.sinh(a)?,
            16 => g.cosh(a)?,
            17 => g.erf(a)?,
            18 => g.asin(a)?,
            19 => g.acos(a)?,
            20 => g.asinh(a)?,
            21 => g.acosh(a)?,
            22 => g.atanh(a)?,
            _ => g.clamp(a, 0.4, 0.48)?,
        };
        step(&gpu, i, g, &x)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn reductions_broadcast_and_tied_extrema_train() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(74);
    let x = data(&[9, 4])?;
    for i in 0..13 {
        let p = Linear::new(4, 4, true, &mut rng)?;
        let h = Linear::new(4, 1, true, &mut rng)?;
        let mut g = ForwardGraph::new();
        let a = g.apply(g.input(), &p)?;
        if i <= 4 {
            let b = g.apply(g.input(), &h)?;
            let b = g.affine(b, 0.12, 1.3)?;
            let a = g.affine(a, 0.6, 1.3)?;
            match i {
                0 => g.minimum(a, b)?,
                1 => g.maximum(b, a)?,
                2 => g.atan2(a, b)?,
                3 => g.mul(a, b)?,
                _ => g.div(a, b)?,
            };
        } else if i <= 9 {
            let b = g.affine(a, -0.3, 0.15)?;
            let a2 = g.concat(a, a, 1)?;
            let y = g.concat(a2, b, 1)?;
            let y = g.reshape(y, &[-1, 3, 4])?;
            match i {
                5 => g.amax(y, -2, false)?,
                6 => g.amin(y, 1, false)?,
                7 => g.var_dim(y, -2, 1, false)?,
                8 => g.std_dim(y, 1, 0, false)?,
                _ => g.logsumexp(y, 1, false)?,
            };
        } else {
            match i {
                10 => g.softmax(a, 1)?,
                11 => g.log_softmax(a, 1)?,
                _ => g.cumsum(a, -1)?,
            };
        }
        step(&gpu, i, g, &x)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn strided_scan_crosses_workgroup_size_and_logsumexp_is_stable() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = data(&[3, 267, 4])?;
    let v = gpu.upload(&x)?;
    for d in [-1, 0, 1] {
        close(0, &x.cumsum(d)?, &v.cumsum(d)?.to_cpu()?);
    }
    let x = x.add_scalar(130.)?;
    let v = gpu.upload(&x)?;
    close(
        1,
        &x.logsumexp(-2, true)?,
        &v.logsumexp(-2, true)?.to_cpu()?,
    );
    assert!(v.cumsum(-4).is_err());
    assert!(
        v.std_dim(2, 4, false)?
            .to_cpu()?
            .data()
            .iter()
            .all(|x| !x.is_finite())
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn mamba_graph_routes_all_three_trainable_branches() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(477);
    let x = data(&[7, 4])?;
    for i in 0..3 {
        let input = Linear::new(4, 8, true, &mut rng)?;
        let duration = Linear::new(4, 4, true, &mut rng)?;
        let extra = Linear::new(4, 4, true, &mut rng)?;
        let mut g = ForwardGraph::new();
        let z = g.apply(g.input(), &input)?;
        let d = g.apply(g.input(), &duration)?;
        let dt = g.heavy_tail_activation(d)?;
        let state = g.apply(g.input(), &extra)?;
        if i == 0 {
            let adt = g.narrow(z, 1, 0, 4)?;
            let coeffs = g.mamba3_coefficients(adt, dt, state)?;
            g.mean_dim(coeffs, -1, false)?;
        } else {
            let raw = g.reshape(state, &[-1, 2, 2, 1])?;
            let dt = g.reshape(dt, &[-1, 2, 2])?;
            let p = g.narrow(z, 1, 0, 2)?;
            let p = g.reshape(p, &[-1, 2, 1])?;
            let angles = g.mamba3_angles(raw, dt, Some(p))?;
            let value = g.reshape(z, &[-1, 2, 2, 1, 2])?;
            let y = g.mamba3_rotary(value, angles, i == 2)?;
            let y = g.mean_dim(y, 1, false)?;
            g.reshape(y, &[-1, 4])?;
        }
        step(&gpu, i, g, &x)?;
    }
    Ok(())
}
