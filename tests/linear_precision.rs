use xiyiml::{
    DType, Result, Tensor,
    cpu::{
        self,
        LinearPrecision::{Float32, Float64},
        with_linear_precision,
    },
    func::linear,
    nn::{Linear, Module},
    no_grad,
    random::Rng,
};

fn f32_tensor(values: Vec<f64>, shape: &[usize]) -> Result<Tensor> {
    let t = Tensor::new_with_dtype(values, shape.to_vec(), DType::F32)?;
    t.set_requires_grad(true)?;
    Ok(t)
}

#[test]
fn scope_restores_across_nesting_panic_and_threads() {
    assert_eq!(cpu::linear_precision(), Float64);
    let result = std::panic::catch_unwind(|| {
        with_linear_precision(Float32, || {
            assert_eq!(cpu::linear_precision(), Float32);
            assert_eq!(
                std::thread::spawn(cpu::linear_precision).join().unwrap(),
                Float64
            );
            with_linear_precision(Float64, || assert_eq!(cpu::linear_precision(), Float64));
            assert_eq!(cpu::linear_precision(), Float32);
            panic!("unwind")
        })
    });
    assert!(result.is_err());
    assert_eq!(cpu::linear_precision(), Float64);
}

#[test]
fn cancellation_exposes_forward_policy_and_saved_backward_policy() -> Result<()> {
    let x = f32_tensor(vec![16_777_216., 1., -16_777_216.], &[1, 3])?;
    let w = f32_tensor(vec![1.; 9], &[3, 3])?;
    let b = f32_tensor(vec![2.; 3], &[3])?;
    let regular = linear(&x, &w, Some(&b))?;
    let single = with_linear_precision(Float32, || linear(&x, &w, Some(&b)))?;
    assert_eq!(regular.data(), [3.; 3]);
    assert_eq!(single.data(), [2.; 3]);
    let seed = [16_777_216., 1., -16_777_216.];
    single.backward_with_grad(&seed)?;
    assert_eq!(x.grad().unwrap(), [0.; 3]);
    let graph_dx = single.gradients(
        std::slice::from_ref(&x),
        Some(&Tensor::new(seed.to_vec(), [1, 3])?),
        true,
    )?;
    assert_eq!(graph_dx[0].data(), [0.; 3]);
    x.zero_grad();
    with_linear_precision(Float32, || regular.backward_with_grad(&seed))?;
    assert_eq!(x.grad().unwrap(), [1.; 3]);

    let x = f32_tensor(vec![1.; 3], &[3, 1])?;
    let w = f32_tensor(vec![1.], &[1, 1])?;
    let b = f32_tensor(vec![0.], &[1])?;
    let single = with_linear_precision(Float32, || linear(&x, &w, Some(&b)))?;
    let seed = f32_tensor(seed.to_vec(), &[3, 1])?;
    for graph in [false, true] {
        let grads = single.gradients(&[w.clone(), b.clone()], Some(&seed), graph)?;
        assert_eq!(grads[0].data(), [0.]);
        assert_eq!(grads[1].data(), [0.]);
    }
    Ok(())
}

#[test]
fn cached_weights_switch_precision_follow_versions_and_public_replacement() -> Result<()> {
    let mut l = Linear::new(3, 17, true, &mut Rng::new(2))?;
    l.to_dtype(DType::F32)?;
    l.weight.assign(&[1.; 51])?;
    l.bias.as_ref().unwrap().assign(&[2.; 17])?;
    let x = f32_tensor(vec![16_777_216., 1., -16_777_216.], &[3])?;
    let forward = |l: &Linear, p| with_linear_precision(p, || no_grad(|| l.forward(&x)));
    assert_eq!(forward(&l, Float64)?.data(), [3.; 17]);
    assert_eq!(forward(&l, Float32)?.data(), [2.; 17]);
    l.weight.detach().assign(&[0.; 51])?;
    assert_eq!(forward(&l, Float64)?.data(), [2.; 17]);
    l.weight = f32_tensor([0., 1., 0.].repeat(17), &[17, 3])?;
    assert_eq!(forward(&l, Float32)?.data(), [3.; 17]);
    assert_eq!(forward(&l, Float64)?.data(), [3.; 17]);
    Ok(())
}

#[test]
fn panels_tails_offset_views_and_weight_gradient_match_scalar_f32() -> Result<()> {
    for (m, k, n) in [(1, 3, 5), (5, 7, 19), (65, 67, 71)] {
        let make = |r, c, phase| {
            f32_tensor(
                (0..r * c)
                    .map(|i| (((i * 7 + phase) % 17) as f64 - 8.) / 16.)
                    .collect(),
                &[r, c],
            )
        };
        let x = make(k, m + 1, 3)?.transpose(0, 1)?.narrow(0, 1, m)?;
        let w = make(k, n, 2)?.transpose(0, 1)?;
        let b = make(1, n + 1, 1)?.reshape(&[n + 1])?.narrow(0, 1, n)?;
        let xs = x.data();
        let ws = w.data();
        let bs = b.data();
        let upstream = make(m, n, 7)?;
        let gs = upstream.data();
        let mut dx = vec![0f32; m * k];
        let mut dw = vec![0f32; n * k];
        let mut db = vec![0f32; n];
        let mut expected = vec![];
        for r in 0..m {
            for j in 0..n {
                let mut v = 0f32;
                let g = gs[r * n + j] as f32;
                for p in 0..k {
                    let a = xs[r * k + p] as f32;
                    let b = ws[j * k + p] as f32;
                    v += a * b;
                    dx[r * k + p] += g * b;
                    dw[j * k + p] += g * a;
                }
                db[j] += g;
                expected.push(f64::from(v + bs[j] as f32));
            }
        }
        let out = with_linear_precision(Float32, || linear(&x, &w, Some(&b)))?;
        assert_eq!(out.data(), expected);
        let got = out.gradients(&[x, w, b], Some(&upstream), false)?;
        for (actual, oracle) in got.into_iter().zip([dx, dw, db]) {
            assert_eq!(
                actual.data(),
                oracle.into_iter().map(f64::from).collect::<Vec<_>>()
            );
        }
    }
    Ok(())
}

#[test]
fn empty_rows_higher_order_frozen_and_dtype_fallback() -> Result<()> {
    let x = f32_tensor(vec![1., 2., 3., 4.], &[2, 2])?;
    let w = f32_tensor(vec![3., 4.], &[1, 2])?;
    let out = with_linear_precision(Float32, || linear(&x, &w, None))?;
    let g = out.sum()?.gradients(std::slice::from_ref(&x), None, true)?;
    assert_eq!(g[0].data(), [3., 4., 3., 4.]);
    assert_eq!(
        g[0].sum()?
            .gradients(std::slice::from_ref(&w), None, false)?[0]
            .data(),
        [2., 2.]
    );
    w.set_requires_grad(false)?;
    let x = f32_tensor(vec![], &[2, 0, 2])?;
    let z = with_linear_precision(Float32, || linear(&x, &w, None))?;
    assert_eq!(z.shape(), [2, 0, 1]);
    z.backward_with_grad(&[])?;
    assert_eq!(x.grad(), Some(vec![]));
    assert!(w.grad().is_none());
    let x = Tensor::new(vec![16_777_216., 1., -16_777_216.], [3])?;
    let w = Tensor::ones(&[1, 3])?;
    assert_eq!(
        with_linear_precision(Float32, || linear(&x, &w, None))?.data(),
        [1.]
    );
    Ok(())
}

#[test]
fn borrowed_f32_data_keeps_order_bits_and_live_storage() -> Result<()> {
    let mut values = vec![0_f32; 65536];
    values[..3].copy_from_slice(&[-0., f32::from_bits(0x7fc0_1543), 5.]);
    let first = Tensor::from_f32_slice(&values, &[128, 512])?;
    let held = first.transpose(0, 1)?;
    drop(first);
    values.fill(1.);
    let second = Tensor::from_f32_slice(&values, &[256, 256])?;
    assert_eq!(second.shape_ref(), &[256, 256]);
    assert_eq!(held.shape_ref(), &[512, 128]);
    held.cpu_read(
        |v| {
            assert_eq!(v[0].to_bits(), (-0_f32).to_bits());
            assert_eq!(v[128].to_bits(), 0x7fc0_1543);
            assert_eq!(v[256], 5.);
        },
        |_| unreachable!(),
    )?;
    assert!(Tensor::from_f32_slice(&values, &[1]).is_err());
    assert!(Tensor::from_f32_slice(&[1.], &[usize::MAX, 2]).is_err());
    Ok(())
}
