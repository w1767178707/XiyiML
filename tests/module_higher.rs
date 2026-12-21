use xiyiml::{
    DType, Result, Tensor,
    autograd::{
        ModelDirection, module_hessian_vector_product, module_jvp,
        module_mse_hessian_vector_product,
    },
    nn::{ForwardGraph, Module},
};

#[derive(Debug)]
struct Scale(Tensor);
impl Module for Scale {
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.0.clone()]
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.mul(&self.0)
    }
}
#[test]
fn joint_hessian_includes_upstream_and_cross_terms() -> Result<()> {
    let w = Tensor::parameter(vec![2., 3.], [2])?;
    let layer = Scale(w.clone());
    let x = Tensor::new(vec![1., 2.], [2])?;
    let target = Tensor::new(vec![0., 1.], [2])?;
    let one = Tensor::full(&[2], 1., DType::F64)?;
    let d = ModelDirection {
        inputs: &[Some(&one)],
        parameters: &[Some(&one)],
    };
    let v = module_jvp(&layer, &[&x], &d)?;
    assert_eq!(v[0].data(), [3., 5.]);
    let h = module_mse_hessian_vector_product(&layer, &[&x], &d, &target)?;
    assert_eq!(h.inputs[0].as_ref().unwrap().data(), [8., 20.]);
    assert_eq!(h.parameters[&w.id()].as_ref().unwrap().data(), [5., 15.]);
    let h = module_hessian_vector_product(&layer, &[&x], &d, &[&target])?;
    assert_eq!(h.inputs[0].as_ref().unwrap().data(), target.data());
    assert_eq!(
        h.parameters[&w.id()].as_ref().unwrap().data(),
        target.data()
    );
    assert!(!x.requires_grad() && w.grad().is_none());
    Ok(())
}
#[test]
fn repeated_detached_and_unused_ports_distinguish_zero_from_disconnected() -> Result<()> {
    let g = ForwardGraph::build_multi(2, |g, v| {
        let a = g.affine(v[0], 3., 1.)?;
        let b = g.detach(a)?;
        Ok(vec![a, b, a])
    })?;
    let x = Tensor::new(vec![1., -1.], [2])?;
    let d = ModelDirection {
        inputs: &[Some(&x), None],
        parameters: &[],
    };
    let j = module_jvp(&g, &[&x, &x], &d)?;
    assert_eq!(j[0].data(), [3., -3.]);
    assert_eq!(j[1].data(), [0., 0.]);
    assert_eq!(j[2].data(), j[0].data());
    let h = module_hessian_vector_product(&g, &[&x, &x], &d, &[&x, &x, &x])?;
    assert_eq!(h.inputs[0].as_ref().unwrap().data(), [0., 0.]);
    assert!(h.inputs[1].is_none());
    Ok(())
}
