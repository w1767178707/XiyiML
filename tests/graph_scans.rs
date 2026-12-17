use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Module},
    random::Rng,
    snn::layer::MultiDimensionalAttention,
};

#[test]
fn first_extrema_and_shape_guards_preserve_the_requested_axes() -> Result<()> {
    let x = Tensor::from_f32_values(vec![3., 3., 1., 1., -2., 4., 4., -2.], vec![2, 4])?;
    x.set_requires_grad(true)?;
    let mut g = ForwardGraph::new();
    let v = g.expect_rank(g.input(), 2)?;
    let lo = g.min_first(v, -1, true)?;
    let hi = g.max_first(v, 1, true)?;
    g.add(lo, hi)?;
    let y = g.forward(&x)?;
    assert_eq!(y.data(), [4., 2.]);
    y.backward_with_grad(&[1., 2.])?;
    assert_eq!(x.grad().unwrap(), [1., 0., 1., 0., 2., 2., 0., 0.]);
    assert!(g.forward(&x.unsqueeze(0)?).is_err());
    assert!(x.flatten_range(1, 0).is_err());
    assert_eq!(
        x.transpose(0, 1)?.flatten_range(0, -1)?.data(),
        [3., -2., 3., 4., 1., 4., 1., -2.]
    );
    Ok(())
}

#[test]
fn prefix_and_diagonal_graphs_keep_zeros_and_gradients() -> Result<()> {
    let x = Tensor::from_f32_values(vec![2., 0., 3., 4., 0., 0.], vec![2, 3])?;
    x.set_requires_grad(true)?;
    let mut g = ForwardGraph::new();
    let y = g.cumprod(g.input(), 1)?;
    let m = g.diag_embed(y, -1, 1, 2)?;
    let m = g.triu(m, -1)?;
    let m = g.tril(m, -1)?;
    g.diagonal(m, -1, 1, 2)?;
    let output = g.forward(&x)?;
    assert_eq!(output.data(), [2., 0., 0., 4., 0., 0.]);
    output.backward_with_grad(&[1.; 6])?;
    assert_eq!(x.grad().unwrap(), [1., 8., 0., 1., 4., 0.]);
    let mut g = ForwardGraph::new();
    g.logcumsumexp(g.input(), -1)?;
    assert_eq!(g.forward(&x)?.data(), x.logcumsumexp(1)?.data());
    Ok(())
}

#[test]
fn attention_graph_matches_native_names_forward_and_tied_peak_gradients() -> Result<()> {
    for mask in 1..8 {
        let model = MultiDimensionalAttention::with_axes(
            3,
            4,
            1,
            2,
            3,
            [mask & 1 != 0, mask & 2 != 0, mask & 4 != 0],
            &mut Rng::new(367),
        )?;
        model.to_dtype(DType::F32)?;
        let graph = model.forward_graph()?.unwrap();
        assert_eq!(
            model
                .named_parameters()
                .into_iter()
                .map(|v| v.0)
                .collect::<Vec<_>>(),
            graph
                .named_parameters()
                .into_iter()
                .map(|v| v.0)
                .collect::<Vec<_>>()
        );
        let x = Tensor::full(&[2, 3, 4, 3, 5], 0.75, DType::F32)?;
        x.set_requires_grad(true)?;
        let direct = model.forward(&x)?;
        let y = graph.forward(&x)?;
        assert_eq!(direct.data(), y.data());
        let seed = vec![1.; x.numel()];
        direct.backward_with_grad(&seed)?;
        let dx = x.grad().unwrap();
        x.zero_grad();
        y.backward_with_grad(&seed)?;
        assert_eq!(dx, x.grad().unwrap());
        assert!(graph.forward(&x.flatten_range(3, 4)?).is_err());
    }
    Ok(())
}

#[test]
fn detached_prefix_and_masks_preserve_eager_rounding() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let input = Tensor::from_f32_values(
            (0..210)
                .map(|i| ((i * 19 % 61) as f32 - 29.) / 13.)
                .collect(),
            vec![5, 7, 6],
        )?
        .to_dtype(dtype)?
        .transpose(0, 2)?;
        for d in [-1, 0, 1] {
            let outputs = |x: &Tensor| -> Result<_> {
                Ok([x.cumprod(d)?, x.logcumsumexp(d)?, x.tril(d)?, x.triu(d)?])
            };
            let direct = outputs(&input)?;
            input.set_requires_grad(true)?;
            let tracked = outputs(&input)?;
            input.set_requires_grad(false)?;
            for (a, b) in direct.iter().zip(tracked) {
                assert_eq!(a.shape(), b.shape());
                assert_eq!(a.data(), b.data());
            }
        }
    }
    Ok(())
}
