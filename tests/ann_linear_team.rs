use xiyiml::{
    DType, Result, Tensor, cpu,
    nn::{Linear, Module},
    optim::{Optimizer, Sgd},
    random::Rng,
};

#[test]
fn tracked_affine_is_bit_stable_with_uneven_worker_tiles_and_updated_weights() -> Result<()> {
    let (m, k, n) = (43, 129, 193);
    let layer = Linear::new(k, n, true, &mut Rng::new(293))?;
    layer.to_dtype(DType::F32)?;
    let x = Tensor::new_with_dtype(
        (0..m * k).map(|i| (i % 71) as f64 / 49. - 0.7).collect(),
        [m, k],
        DType::F32,
    )?;
    x.set_requires_grad(true)?;
    let bias = layer.bias.as_ref().unwrap();
    let g = (0..m * n)
        .map(|i| (i % 89) as f64 / 55. - 0.6)
        .collect::<Vec<_>>();
    let run = |workers| -> Result<_> {
        cpu::set_num_threads(workers)?;
        x.zero_grad();
        layer.weight.zero_grad();
        bias.zero_grad();
        let y = layer.forward(&x)?;
        y.backward_with_grad(&g)?;
        let bits = |a: &Tensor| {
            a.grad()
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        };
        Ok((
            y.data_f32_bits()?,
            bits(&x),
            bits(&layer.weight),
            bits(bias),
        ))
    };
    for scale in [-0.75, 0.25] {
        layer.weight.detach().assign(
            &(0..n * k)
                .map(|i| scale * ((i % 97) as f64 / 47. - 0.5))
                .collect::<Vec<_>>(),
        )?;
        let parallel = run(4)?;
        assert_eq!(parallel, run(1)?);
        assert_eq!(parallel, run(2)?);
    }
    // The worker count is process-wide. Exercise the padded case serially.
    check_trimmed_weight_vjp()?;
    check_retained_panels_after_alias_writes([128, 512, 512])?;
    // A 513-wide weight exceeds half the shared panel budget. Exercise
    // the same workers with a new reduction length and a one-row tail.
    check_retained_panels_after_alias_writes([129, 513, 513])?;
    check_balanced_panel_writes([129, 513, 513])?;
    check_weight_only_sgd()?;
    // Both adjoints fit the panel cache, including a partial output panel.
    check_balanced_panel_writes([257, 385, 511])
}

// A training batch usually has no input gradient. Verify the weight-only
// contraction and the next projection after an optimizer update.
fn check_weight_only_sgd() -> Result<()> {
    let (m, k, n) = (128, 512, 512);
    let x = Tensor::from_f32_values(
        (0..m * k).map(|i| (i % 43) as f32 / 23. - 1.).collect(),
        vec![m, k],
    )?;
    let seed: Vec<_> = (0..m * n).map(|i| (i % 31) as f64 / 17. - 0.75).collect();
    let step = |threads| -> Result<_> {
        cpu::set_num_threads(threads)?;
        let layer = Linear::new(k, n, true, &mut Rng::new(128))?;
        layer.to_dtype(DType::F32)?;
        layer.forward(&x)?.backward_with_grad(&seed)?;
        assert!(x.grad().is_none());
        let grad = layer.weight.grad().unwrap();
        Sgd::new(layer.parameters(), 0.015625)?.step()?;
        Ok((
            grad,
            layer.weight.data_f32_bits()?,
            layer.forward(&x)?.data_f32_bits()?,
        ))
    };
    assert_eq!(step(1)?, step(20)?);
    Ok(())
}

// Both packed VJP operands fit the per-thread retention limit. Mutate them
// independently through aliases, then replace an operand with a fresh tensor.
fn check_retained_panels_after_alias_writes([m, k, n]: [usize; 3]) -> Result<()> {
    let layer = Linear::new(k, n, false, &mut Rng::new(347))?;
    layer.to_dtype(DType::F32)?;
    let x = Tensor::full(&[m, k], 0.5, DType::F32)?;
    let seed = vec![1.; m * n];
    let check = |input: &Tensor, value: f64, weight: f64| -> Result<()> {
        input.set_requires_grad(true)?;
        input.zero_grad();
        layer.weight.zero_grad();
        let y = layer.forward(input)?;
        y.backward_with_grad(&seed)?;
        assert!(y.data().iter().all(|&v| v == k as f64 * value * weight));
        assert!(
            input
                .grad()
                .unwrap()
                .iter()
                .all(|&v| v == n as f64 * weight)
        );
        assert!(
            layer
                .weight
                .grad()
                .unwrap()
                .iter()
                .all(|&v| v == m as f64 * value)
        );
        Ok(())
    };
    cpu::set_num_threads(20)?;
    layer.weight.detach().assign(&vec![0.25; k * n])?;
    check(&x, 0.5, 0.25)?;
    layer.weight.detach().assign(&vec![-0.75; k * n])?;
    check(&x, 0.5, -0.75)?;
    cpu::set_num_threads(4)?;
    x.detach().assign(&vec![0.125; m * k])?;
    check(&x, 0.125, -0.75)?;
    cpu::set_num_threads(20)?;
    let replacement = Tensor::full(&[m, k], -0.25, DType::F32)?;
    check(&replacement, -0.25, -0.75)
}

fn check_trimmed_weight_vjp() -> Result<()> {
    let (m, k, n) = (128, 160, 192);
    for dtype in [DType::F32, DType::F64] {
        let layer = Linear::new(k, n, false, &mut Rng::new(111))?;
        layer.to_dtype(dtype)?;
        let x = Tensor::new_with_dtype(
            (0..m * k).map(|i| (i % 71) as f64 / 49. - 0.7).collect(),
            [m, k],
            dtype,
        )?;
        x.set_requires_grad(true)?;
        let seed: Vec<_> = (0..m * n).map(|i| (i % 61) as f64 / 37. - 0.4).collect();
        let mut padded = seed.clone();
        padded[..7 * n].fill(0.);
        padded[(m - 9) * n..].fill(0.);
        let run = |threads, upstream: &[f64]| -> Result<_> {
            cpu::set_num_threads(threads)?;
            x.zero_grad();
            layer.weight.zero_grad();
            layer.forward(&x)?.backward_with_grad(upstream)?;
            Ok((x.grad().unwrap(), layer.weight.grad().unwrap()))
        };
        let dense = run(1, &seed)?;
        let trimmed = run(1, &padded)?;
        let changed = {
            let _frame = cpu::cache_online_input(&x);
            assert_eq!(run(4, &seed)?, dense);
            assert_eq!(run(4, &padded)?, trimmed);
            assert_eq!(run(4, &seed)?, dense);
            x.detach().assign(&vec![0.5; m * k])?;
            run(4, &seed)?
        };
        // An aliased update makes the previous frame ineligible for reuse.
        assert_eq!(changed, run(1, &seed)?);
    }
    Ok(())
}

// The matrix crosses the dynamic scheduling threshold on all three
// contractions and has both an odd last row and a partial output panel.
fn check_balanced_panel_writes([m, k, n]: [usize; 3]) -> Result<()> {
    let layer = Linear::new(k, n, true, &mut Rng::new(34))?;
    layer.to_dtype(DType::F32)?;
    let x = Tensor::from_f32_values(
        (0..m * k).map(|i| (i % 23) as f32 / 13. - 0.5).collect(),
        vec![m, k],
    )?;
    x.set_requires_grad(true)?;
    let seed = (0..m * n)
        .map(|i| (i % 29) as f64 / 19. - 0.75)
        .collect::<Vec<_>>();
    let run = |threads| -> Result<_> {
        cpu::set_num_threads(threads)?;
        x.zero_grad();
        layer.weight.zero_grad();
        let y = layer.forward(&x)?;
        y.backward_with_grad(&seed)?;
        Ok((
            y.data_f32_bits()?,
            x.grad().unwrap(),
            layer.weight.grad().unwrap(),
        ))
    };
    let serial = run(1)?;
    // A scheduling comparison alone cannot detect errors shared by both
    // kernels. Check interior and tail lanes against scalar ordered dots.
    let input = x.data();
    let weight = layer.weight.data();
    let bias = layer.bias.as_ref().unwrap().data();
    for (row, feature, channel) in [(0, 0, 0), (3, 4, 7), (4, 7, 8), (m - 1, k - 1, n - 1)] {
        let y = (0..k).fold(0., |s, j| s + input[row * k + j] * weight[channel * k + j]);
        let dx = (0..n).fold(0., |s, j| s + seed[row * n + j] * weight[j * k + feature]);
        let dw = (0..m).fold(0., |s, i| {
            s + seed[i * n + channel] * input[i * k + feature]
        });
        assert_eq!(
            serial.0[row * n + channel],
            (y as f32 + bias[channel] as f32).to_bits()
        );
        assert_eq!(serial.1[row * k + feature].to_bits(), dx.to_bits());
        assert_eq!(serial.2[channel * k + feature].to_bits(), dw.to_bits());
    }
    // Exercise both resident and borrowed output paths on larger hosts.
    assert_eq!(run(20)?, serial);
    assert_eq!(run(4)?, serial);
    Ok(())
}
