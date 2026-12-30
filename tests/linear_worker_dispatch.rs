use xiyiml::{
    DType, Result, Tensor, cpu,
    nn::{Linear, Module},
    no_grad,
    random::Rng,
};

#[test]
fn wide_weight_gradients_refill_all_blocks_and_preserve_f64_seeds() -> Result<()> {
    let (m, k, n) = (16, 33, 4097);
    let layer = Linear::new(k, n, true, &mut Rng::new(15))?;
    layer.to_dtype(DType::F32)?;
    let x = Tensor::from_f32_values(
        (0..m * k).map(|i| (i % 29) as f32 / 17. - 1.).collect(),
        vec![m, k],
    )?;
    let y = layer.forward(&x)?;
    let values = x.data();
    for sign in [1., -1.] {
        let seed: Vec<_> = (0..m * n)
            .map(|i| sign * ((i % 47) as f64 / 13. - 2.))
            .collect();
        layer.weight.zero_grad();
        y.backward_with_grad(&seed)?;
        let dw = layer.weight.grad().unwrap();
        assert_eq!(dw.len(), n * k);
        for (j, &result) in dw.iter().enumerate() {
            let expected = (0..m).fold(0., |sum, i| {
                sum + seed[i * n + j / k] * values[i * k + j % k]
            });
            assert_eq!(result.to_bits(), expected.to_bits());
        }
    }
    Ok(())
}

#[test]
fn medium_batched_forward_matches_one_thread_after_an_aliased_update() -> Result<()> {
    let (m, k, n) = (65, 129, 193);
    let input = Tensor::new_with_dtype(
        (0..k * m).map(|i| (i % 73) as f64 / 31. - 1.).collect(),
        [k, m],
        DType::F32,
    )?
    .transpose(0, 1)?;
    let contiguous = input.contiguous();
    let layer = Linear::new(k, n, true, &mut Rng::new(9))?;
    layer.to_dtype(DType::F32)?;
    let alias = layer.weight.detach();
    let seed = (0..m * n)
        .map(|i| (i % 19) as f64 / 17.)
        .collect::<Vec<_>>();
    for scale in [1., -0.75] {
        alias.assign(
            &(0..n * k)
                .map(|i| scale * (i % 43) as f64 / 29.)
                .collect::<Vec<_>>(),
        )?;
        cpu::set_num_threads(1)?;
        let expected = no_grad(|| layer.forward(&input))?.data_f32_bits()?;
        let y = layer.forward(&input)?;
        layer.weight.zero_grad();
        y.backward_with_grad(&seed)?;
        let dw = layer.weight.grad().unwrap();
        for threads in [2, 4] {
            cpu::set_num_threads(threads)?;
            assert_eq!(
                no_grad(|| layer.forward(&input))?.data_f32_bits()?,
                expected
            );
            assert_eq!(
                no_grad(|| layer.forward(&contiguous))?.data_f32_bits()?,
                expected
            );
            let y = layer.forward(&input)?;
            assert_eq!(y.data_f32_bits()?, expected);
            layer.weight.zero_grad();
            y.backward_with_grad(&seed)?;
            assert_eq!(layer.weight.grad().unwrap(), dw);
        }
    }
    Ok(())
}

#[test]
fn wide_worker_inputs_follow_strides_and_alias_versions() -> Result<()> {
    let (m, k, n) = (128, 160, 128);
    let layer = Linear::new(k, n, false, &mut Rng::new(26))?;
    layer.to_dtype(DType::F64)?;
    let x = Tensor::full(&[m, k], 0., DType::F64)?;
    let storage = Tensor::full(&[k, m], 0., DType::F64)?;
    let view = storage.transpose(0, 1)?;
    let threads = cpu::num_threads();
    for sign in [1., -1.] {
        let values: Vec<_> = (0..m * k)
            .map(|i| sign * ((i % 79) as f64 - 37.) / 32.)
            .collect();
        storage.detach().assign(&values)?;
        x.detach().assign(&view.data())?;
        cpu::set_num_threads(1)?;
        let expected = no_grad(|| layer.forward(&x))?.data();
        cpu::set_num_threads(4)?;
        for input in [&x, &view, &x] {
            assert_eq!(no_grad(|| layer.forward(input))?.data(), expected);
        }
    }
    cpu::set_num_threads(threads)?;
    Ok(())
}
