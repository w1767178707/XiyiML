use xiyiml::{DType, Result, Tensor, no_grad};

#[test]
fn strided_reshape_matches_pytorch_view_chunks_and_gradients() -> Result<()> {
    let x = Tensor::parameter((0..12).map(f64::from).collect(), [3, 4])?;
    let stepped = x.slice(1, Some(1), None, 2)?;
    for y in [stepped.view(&[6])?, stepped.reshape(&[6])?] {
        assert_eq!((y.storage_id(), y.storage_offset()), (x.storage_id(), 1));
        assert_eq!(y.strides(), [2]);
        assert_eq!(y.data(), [1., 3., 5., 7., 9., 11.]);
        let loss = y.square()?.sum()?;
        for graph in [false, true] {
            let dx = loss.gradients(std::slice::from_ref(&x), None, graph)?;
            assert_eq!(
                dx[0].data(),
                [0., 2., 0., 6., 0., 10., 0., 14., 0., 18., 0., 22.]
            );
        }
    }
    let t = x.transpose(0, 1)?;
    assert_eq!(t.view(&[4, 3, 1])?.strides(), [1, 4, 4]);
    assert!(t.view(&[12]).is_err());
    assert_ne!(t.reshape(&[12])?.storage_id(), t.storage_id());
    let scalar = Tensor::scalar(2.).expand(&[3, 4])?.view(&[12])?;
    assert_eq!(scalar.strides(), [0]);
    Ok(())
}

#[test]
fn zero_length_reductions_validate_the_output_before_multiplication() -> Result<()> {
    for dtype in [DType::I64, DType::F64] {
        let x = Tensor::full(&[0, 2, usize::MAX, 3], 0., dtype)?;
        assert_eq!(x.sum_axis(1, false)?.shape(), [0, usize::MAX, 3]);
        assert!(x.sum_axis(0, false).is_err());
        if dtype.is_floating() {
            assert_eq!(x.mean_axis(1, true)?.shape(), [0, 1, usize::MAX, 3]);
        }
    }
    assert!(Tensor::ones(&[1; 32])?.unsqueeze(0).is_err());
    Ok(())
}

fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1.0 + b.abs()),
            "index{i}: {a} != {b}"
        );
    }
}

#[test]
fn pytorch_cpu_forward_and_backward_fixtures() -> Result<()> {
    for line in include_str!("fixtures/torch_cpu.tsv")
        .lines()
        .filter(|s| !s.starts_with('#') && !s.is_empty())
    {
        let fields: Vec<_> = line.split('\t').collect();
        let dtype = if fields[1] == "f32" {
            DType::F32
        } else {
            DType::F64
        };
        let x = Tensor::new_with_dtype(vec![-1.2, -0.4, 0.3, 0.8, 1.1, 2.0], vec![2, 3], dtype)?;
        x.set_requires_grad(true)?;
        let y = match fields[0] {
            "transpose" => x.transpose(0, 1)?,
            "reshape" => x.reshape(&[3, 2])?,
            "narrow" => x.narrow(1, 1, 2)?,
            "expand" => x.unsqueeze(0)?.expand(&[4, 2, 3])?,
            "softmax" => x.softmax_dim(-1)?,
            "log_softmax" => x.log_softmax_dim(-1)?,
            "logsumexp" => x.logsumexp(-1, false)?,
            "sigmoid" => x.sigmoid()?,
            "tanh" => x.tanh()?,
            "relu" => x.relu()?,
            "gelu" => x.gelu()?,
            "gelu_tanh" => x.gelu_tanh()?,
            "silu" => x.silu()?,
            "softplus" => x.softplus(1.0, 20.0)?,
            "var" => x.var_dim(-1, 1, false)?,
            "std" => x.std_dim(-1, 1, false)?,
            "cumsum" => x.cumsum(-1)?,
            "norm" => x.norm(2.0, -1, false)?,
            "topk" => x.topk(2, -1, true)?.0,
            "gather" => x.gather(1, &Tensor::from_i64(vec![2, 0, 1, 1], vec![2, 2])?)?,
            "masked_fill" => x.masked_fill(&x.gt(&Tensor::full(&[], 0.0, dtype)?)?, 0.125)?,
            "einsum" => Tensor::einsum(
                "ij,jk->ik",
                &[
                    x.clone(),
                    Tensor::new_with_dtype(
                        vec![0.2, 0.7, -0.4, 0.5, 0.8, -0.6],
                        vec![3, 2],
                        dtype,
                    )?,
                ],
            )?,
            name => panic!("unknown fixture {name}"),
        };
        let shape: Vec<usize> = if fields[2].is_empty() {
            vec![]
        } else {
            fields[2].split(',').map(|v| v.parse().unwrap()).collect()
        };
        assert_eq!(y.shape(), shape, "{}", fields[0]);
        assert_eq!(y.dtype(), dtype);
        let expected: Vec<f64> = fields[3].split(',').map(|v| v.parse().unwrap()).collect();
        let expected_grad: Vec<f64> = fields[4].split(',').map(|v| v.parse().unwrap()).collect();
        let tol = if dtype == DType::F32 { 3e-5 } else { 1e-10 };
        close(&y.data(), &expected, tol);
        y.square()?.mean()?.backward()?;
        close(&x.grad().unwrap(), &expected_grad, tol);
    }
    Ok(())
}

#[test]
fn shared_strides_detach_copy_and_versioning() -> Result<()> {
    let x = Tensor::parameter(vec![1., 2., 3., 4., 5., 6.], vec![2, 3])?;
    let trans = x.transpose(0, 1)?;
    assert_eq!(trans.strides(), vec![1, 3]);
    assert!(!trans.is_contiguous());
    assert_eq!(x.storage_id(), trans.storage_id());
    assert!(trans.view(&[6]).is_err());
    let reshaped = trans.reshape(&[6])?;
    assert_ne!(x.storage_id(), reshaped.storage_id());
    let detached = x.detach();
    let independent = x.copy().detach();
    let y = x.square()?.sum()?;
    detached.assign(&[7., 2., 3., 4., 5., 6.])?;
    assert!(y.backward().is_err());
    assert_eq!(x.data()[0], 7.);
    assert_eq!(independent.data()[0], 1.);
    let slice = detached.narrow(1, 1, 1)?;
    slice.assign(&[9., 8.])?;
    assert_eq!(x.data(), vec![7., 9., 3., 4., 8., 6.]);
    let expanded = Tensor::scalar(2.).expand(&[3])?;
    assert!(expanded.assign(&[1., 2., 3.]).is_err());
    Ok(())
}

#[test]
fn higher_order_gradients_hessian_and_jvp() -> Result<()> {
    let x = Tensor::parameter(vec![0.2, -0.4, 0.7], vec![3])?;
    let y = x.powf(3.0)?.add(&x.square()?)?.sum()?;
    let first = y.gradients(std::slice::from_ref(&x), None, true)?;
    close(&first[0].data(), &[0.52, -0.32, 2.87], 1e-12);
    assert!(x.grad().is_none());
    let second = first[0]
        .sum()?
        .gradients(std::slice::from_ref(&x), None, false)?;
    close(&second[0].data(), &[3.2, -0.4, 6.2], 1e-12);
    close(
        &y.hessian(&x)?.data(),
        &[3.2, 0., 0., 0., -0.4, 0., 0., 0., 6.2],
        1e-12,
    );
    let output = x.square()?;
    let tangent = Tensor::new(vec![1., 2., 3.], vec![3])?;
    close(
        &output.jvp(&x, &tangent, false)?.data(),
        &[0.4, -1.6, 4.2],
        1e-12,
    );
    let custom = Tensor::operation(vec![1.], vec![], vec![x.clone()], |_| Ok(vec![vec![1.; 3]]))?;
    assert!(custom.gradients(&[x], None, true).is_err());
    Ok(())
}

#[test]
fn higher_order_network_derivative_matches_finite_difference() -> Result<()> {
    let x = Tensor::parameter(vec![0.2, 0.7], vec![1, 2])?;
    let w = Tensor::parameter(vec![0.3, -0.4, 0.5, 0.9], vec![2, 2])?;
    let f = || x.matmul(&w)?.tanh()?.square()?.sum();
    let h = f()?.hessian(&x)?.data();
    let original = x.data();
    let mut numeric = vec![0.; 4];
    for j in 0..2 {
        let mut p = original.clone();
        p[j] += 1e-5;
        x.assign(&p)?;
        let gp = f()?.gradients(std::slice::from_ref(&x), None, false)?[0].data();
        p[j] -= 2e-5;
        x.assign(&p)?;
        let gm = f()?.gradients(std::slice::from_ref(&x), None, false)?[0].data();
        for i in 0..2 {
            numeric[i * 2 + j] = (gp[i] - gm[i]) / 2e-5;
        }
    }
    x.assign(&original)?;
    close(&h, &numeric, 1e-7);
    Ok(())
}

#[test]
fn vector_matmul_and_empty_tensors() -> Result<()> {
    let a = Tensor::new(vec![1., 2., 3.], vec![3])?;
    assert_eq!(a.matmul(&a)?.shape(), vec![]);
    assert_eq!(a.matmul(&a)?.item()?, 14.);
    let b = Tensor::ones(&[2, 3])?;
    assert_eq!(b.matmul(&a)?.data(), vec![6., 6.]);
    assert_eq!(a.matmul(&b.transpose(0, 1)?)?.data(), vec![6., 6.]);
    let empty = Tensor::zeros(&[2, 0, 3])?;
    assert_eq!(empty.numel(), 0);
    assert_eq!(empty.sum()?.item()?, 0.);
    assert!(empty.mean()?.item()?.is_nan());
    assert_eq!(empty.transpose(0, 2)?.shape(), vec![3, 0, 2]);
    assert_eq!(
        empty.add(&Tensor::ones(&[1, 1, 3])?)?.shape(),
        vec![2, 0, 3]
    );
    assert!(empty.reshape_infer(&[0, -1]).is_err());
    Ok(())
}

#[test]
fn f32_storage_and_safe_parallel_kernel() -> Result<()> {
    let x = Tensor::new_with_dtype(vec![0.1, 0.2], vec![2], DType::F32)?;
    assert_eq!(x.data()[0], f64::from(0.1f32));
    assert_eq!(x.square()?.dtype(), DType::F32);
    let a = Tensor::new(
        (0..4096).map(|i| (i % 17) as f64 / 17.).collect(),
        vec![64, 64],
    )?;
    let b = a.transpose(0, 1)?;
    xiyiml::cpu::set_num_threads(1)?;
    let serial = no_grad(|| a.matmul(&b))?.data();
    xiyiml::cpu::set_num_threads(2)?;
    let parallel = no_grad(|| a.matmul(&b))?.data();
    assert_eq!(serial, parallel);
    Ok(())
}

#[test]
fn logical_reads_cover_offset_transposed_and_expanded_storage() -> Result<()> {
    for dtype in [
        DType::F16,
        DType::BF16,
        DType::F32,
        DType::F64,
        DType::I64,
        DType::Bool,
    ] {
        let base = Tensor::new_with_dtype(
            (0..24).map(|i| (i % 7) as f64 - 3.0).collect(),
            [4, 6],
            dtype,
        )?;
        let sliced = base.narrow(0, 1, 3)?;
        let two_axes = sliced.narrow(1, 1, 3)?.transpose(0, 1)?;
        let broadcast = two_axes.narrow(0, 1, 1)?.expand(&[4, 3])?;
        let three_axes = base.reshape(&[2, 3, 4])?.permute(&[2, 0, 1])?;
        for view in [
            base.clone(),
            sliced,
            two_axes,
            broadcast,
            three_axes,
            base.narrow(0, 4, 0)?,
        ] {
            let expected = (0..view.numel())
                .map(|i| view.value_f64(i))
                .collect::<Result<Vec<_>>>()?;
            assert_eq!(view.data(), expected);
            match dtype {
                DType::I64 => assert_eq!(
                    view.data_i64()?,
                    expected.iter().map(|&x| x as i64).collect::<Vec<_>>()
                ),
                DType::Bool => assert_eq!(
                    view.data_bool()?,
                    expected.iter().map(|&x| x != 0.).collect::<Vec<_>>()
                ),
                DType::F32 => assert_eq!(
                    view.data_f32_bits()?,
                    expected
                        .iter()
                        .map(|&x| (x as f32).to_bits())
                        .collect::<Vec<_>>()
                ),
                DType::F16 | DType::BF16 => {
                    let packed = Tensor::new_with_dtype(expected, view.shape(), dtype)?;
                    if dtype == DType::F16 {
                        assert_eq!(view.data_f16_bits()?, packed.data_f16_bits()?);
                    } else {
                        assert_eq!(view.data_bf16_bits()?, packed.data_bf16_bits()?);
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

#[test]
fn inverse_permute_vjp_is_correct_for_a_cycle_on_a_sliced_view() -> Result<()> {
    let x = Tensor::new((0..30).map(|i| i as f64 - 7.).collect(), [2, 5, 3])?;
    x.set_requires_grad(true)?;
    let y = x.narrow(1, 1, 3)?.permute(&[2, 0, 1])?;
    assert_eq!(x.storage_id(), y.storage_id());
    let seed = Tensor::new((1..=18).map(f64::from).collect(), [3, 2, 3])?;
    seed.set_requires_grad(true)?;
    let mut expected = vec![0.; 30];
    for a in 0..2 {
        for b in 0..3 {
            for c in 0..3 {
                expected[a * 15 + (b + 1) * 3 + c] = (c * 6 + a * 3 + b + 1) as f64;
            }
        }
    }
    y.backward_with_grad(&seed.data())?;
    assert_eq!(x.grad().unwrap(), expected);
    let dx = y
        .gradients(std::slice::from_ref(&x), Some(&seed), true)?
        .remove(0);
    assert_eq!(dx.data(), expected);
    let dseed = dx
        .square()?
        .sum()?
        .gradients(std::slice::from_ref(&seed), None, false)?;
    assert_eq!(dseed[0].data(), seed.scale(2.)?.data());
    Ok(())
}

#[test]
fn matmul_handles_empty_matrix_and_contraction_on_broadcast_batches() -> Result<()> {
    let view = Tensor::zeros(&[0, usize::MAX, 2])?.permute(&[1, 2, 0])?;
    assert_eq!(view.numel(), 0);
    assert!(view.data().is_empty());
    let a = Tensor::zeros(&[100_003, 0, 2])?;
    let b = Tensor::ones(&[1, 2, 3])?;
    b.set_requires_grad(true)?;
    let y = a.matmul(&b)?;
    assert_eq!(y.shape(), [100_003, 0, 3]);
    y.backward_with_grad(&[])?;
    assert_eq!(b.grad().unwrap(), [0.; 6]);
    for dtype in [DType::I64, DType::F64] {
        let a = Tensor::zeros(&[2, 1, 3, 0])?.to_dtype(dtype)?;
        let b = Tensor::zeros(&[1, 4, 0, 5])?.to_dtype(dtype)?;
        let y = a.matmul(&b)?;
        assert_eq!(y.shape(), [2, 4, 3, 5]);
        assert_eq!(y.data(), vec![0.; 120]);
    }
    Ok(())
}

#[test]
fn batched_matmul_accumulates_both_vjps_across_distinct_broadcast_axes() -> Result<()> {
    let values = |count, period, scale| {
        (0..count)
            .map(|i| ((i % period) as f64 - 3.) * scale)
            .collect::<Vec<_>>()
    };
    let a = Tensor::new(values(42, 9, 0.5), [2, 1, 3, 7])?;
    let b = Tensor::new(values(105, 11, 0.25), [1, 3, 5, 7])?;
    let seed = Tensor::new(values(90, 13, 0.125), [2, 3, 3, 5])?;
    a.set_requires_grad(true)?;
    b.set_requires_grad(true)?;
    let y = a.matmul(&b.transpose(2, 3)?)?;
    let (a_values, b_values, g) = (a.data(), b.data(), seed.data());
    let mut y_ref = vec![0.; 90];
    let mut da = vec![0.; 42];
    let mut db = vec![0.; 105];
    for u in 0..2 {
        for v in 0..3 {
            for i in 0..3 {
                for j in 0..5 {
                    let ij = ((u * 3 + v) * 3 + i) * 5 + j;
                    for k in 0..7 {
                        let ik = (u * 3 + i) * 7 + k;
                        let kj = (v * 5 + j) * 7 + k;
                        y_ref[ij] += a_values[ik] * b_values[kj];
                        da[ik] += g[ij] * b_values[kj];
                        db[kj] += g[ij] * a_values[ik];
                    }
                }
            }
        }
    }
    assert_eq!(y.data(), y_ref);
    for create_graph in [false, true] {
        let vjp = y.gradients(&[a.clone(), b.clone()], Some(&seed), create_graph)?;
        assert_eq!(vjp[0].data(), da);
        assert_eq!(vjp[1].data(), db);
    }
    Ok(())
}
