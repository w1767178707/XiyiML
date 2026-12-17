use xiyiml::{
    Result, Tensor,
    nn::{self, ForwardGraph, Module},
};

#[derive(Debug)]
struct Residual;

impl Module for Residual {
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
    fn forward_graph(&self) -> Result<Option<ForwardGraph<'_>>> {
        let mut g = ForwardGraph::new();
        let x = g.input();
        let r = g.apply(x, &nn::Relu)?;
        let p = g.mul(r, x)?;
        g.add(x, p)?;
        Ok(Some(g))
    }
}

#[test]
fn shared_values_and_eager_gradients() -> Result<()> {
    let x = Tensor::from_f32_values(vec![-1., 2., 3.], vec![1, 3])?;
    x.set_requires_grad(true)?;
    let y = Residual.forward(&x)?;
    assert_eq!(y.data(), vec![-1., 6., 12.]);
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), vec![1., 5., 7.]);
    Ok(())
}

#[test]
fn graph_ownership_and_layouts() -> Result<()> {
    let mut g = ForwardGraph::new();
    let x = g.input();
    assert!(g.add(x, ForwardGraph::new().input()).is_err());
    let a = g.reshape(x, &[-1, 2])?;
    let b = g.transpose(a, 0, 1)?;
    let y = g.matmul(a, b)?;
    let z = g.concat(y, y, 1)?;
    let total = g.sum_dim(z, -1, true)?;
    let mean = g.mean_dim(z, -1, true)?;
    let diff = g.sub(total, mean)?;
    let r = g.div(diff, mean)?;
    g.affine(r, 2., 0.5)?;
    assert_eq!(
        g.forward(&Tensor::from_f32_values(vec![1., 2., 3., 4.], vec![4])?)?
            .data(),
        vec![6.5; 2]
    );
    Ok(())
}
