use xiyiml::{
    DType, Result, Tensor,
    func::FunctionalState,
    nn::{self, DataParallel, Module, functional},
    random::Rng,
};

fn affine() -> Result<nn::Linear> {
    let layer = nn::Linear::new(2, 2, true, &mut Rng::new(13))?;
    layer.weight.assign(&[0.75, -0.5, -1., 0.25])?;
    layer.bias.as_ref().unwrap().assign(&[0.25, -0.75])?;
    Ok(layer)
}

#[test]
fn uneven_shards_joint_hessian_matches_torch_cpu() -> Result<()> {
    for (dtype, suffix, tol) in [(DType::F64, "64", 1e-11), (DType::F32, "32", 2e-5)] {
        let model = DataParallel::new(affine()?, 3, affine)?;
        model.to_dtype(dtype)?;
        let input = Tensor::new_with_dtype(
            vec![1., -2., 0.5, 3., -1., 0.25, 2.5, 1., 4., -1.],
            [5, 2],
            dtype,
        )?;
        input.set_requires_grad(true)?;
        let params = [
            input.clone(),
            model.module.weight.clone(),
            model.module.bias.clone().unwrap(),
        ];
        let y = model.forward_higher(&input)?.tanh()?;
        let grads = y.square()?.sum()?.gradients(&params, None, true)?;
        let mut dot = grads[0].sum()?;
        for (i, g) in grads.iter().enumerate().skip(1) {
            dot = dot.add(&g.sum()?.scale((i + 1) as f64)?)?;
        }
        let hvps = dot.gradients(&params, None, false)?;
        for (i, tensor) in std::iter::once(&y).chain(&grads).chain(&hvps).enumerate() {
            let prefix = format!("{suffix}.{i} ");
            let expected = include_str!("fixtures/parallel_higher_cpu.txt")
                .lines()
                .find_map(|line| line.strip_prefix(&prefix))
                .unwrap()
                .split_whitespace()
                .map(|v| v.parse::<f64>().unwrap())
                .collect::<Vec<_>>();
            assert_eq!(expected.len(), tensor.numel());
            for (a, b) in tensor.data().into_iter().zip(expected) {
                assert!((a - b).abs() <= tol * (1. + b.abs()), "{prefix}{a} != {b}");
            }
        }
        assert!(params.iter().all(|p| p.grad().is_none()));
    }
    Ok(())
}

fn stateful() -> Result<nn::Sequential> {
    Ok(nn::Sequential::new()
        .add(nn::Dropout::new(0.25, 474)?)
        .add(nn::BatchNorm1d::new(2, 1e-5, 0.25)?))
}

#[test]
fn higher_shards_match_threaded_streams_and_commit_only_primary_statistics() -> Result<()> {
    let threaded = DataParallel::new(stateful()?, 2, stateful)?;
    let local = DataParallel::new(stateful()?, 2, stateful)?;
    let x = Tensor::parameter((1..=10).map(|i| i as f64).collect(), [5, 2])?;
    let y = local.forward_higher(&x)?;
    assert_eq!(y.data(), threaded.forward(&x)?.data());
    assert_eq!(local.rng_states(), threaded.rng_states());
    for ((n, a), (m, b)) in local
        .named_buffers()
        .into_iter()
        .zip(threaded.named_buffers())
    {
        assert_eq!(n, m);
        assert_eq!(a.data(), b.data());
    }
    let grad = y
        .square()?
        .sum()?
        .gradients(std::slice::from_ref(&x), None, true)?;
    let hvp = grad[0]
        .sum()?
        .gradients(std::slice::from_ref(&x), None, false)?;
    assert!(hvp[0].data().iter().all(|v| v.is_finite()));
    let before = local.rng_states();
    let buffers = local
        .named_buffers()
        .into_iter()
        .map(|(_, t)| (t.version(), t.data()))
        .collect::<Vec<_>>();
    // The second shard only contains one example, so training BN rejects it.
    assert!(local.forward_higher(&x.narrow(0, 0, 3)?).is_err());
    assert_eq!(local.rng_states(), before);
    for ((_, b), (v, data)) in local.named_buffers().into_iter().zip(buffers) {
        assert_eq!(b.version(), v);
        assert_eq!(b.data(), data);
    }
    Ok(())
}

#[derive(Debug)]
struct RowSum;
impl Module for RowSum {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.square()?.sum()
    }
    fn forward_with_state(&self, x: &Tensor, _: &FunctionalState<'_>) -> Result<Tensor> {
        self.forward(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

#[test]
fn scalar_shards_stack_and_invalid_batch_inputs_are_rejected() -> Result<()> {
    let x = Tensor::parameter(vec![1., 2., 3., 4., 5.], [5])?;
    let y = functional::data_parallel_higher(&RowSum, &x, 3)?;
    assert_eq!(y.data(), [5., 25., 25.]);
    let g = y.sum()?.gradients(std::slice::from_ref(&x), None, true)?;
    assert_eq!(
        g[0].sum()?
            .gradients(std::slice::from_ref(&x), None, false)?[0]
            .data(),
        [2.; 5]
    );
    assert!(functional::data_parallel_higher(&RowSum, &x, 0).is_err());
    assert!(functional::data_parallel_higher(&RowSum, &Tensor::scalar(1.), 2).is_err());
    Ok(())
}
