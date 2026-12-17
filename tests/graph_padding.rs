use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, PaddingMode, pad},
};

#[test]
fn graph_crop_pad_and_derivatives() -> Result<()> {
    for mode in [
        PaddingMode::Reflect,
        PaddingMode::Replicate,
        PaddingMode::Circular,
        PaddingMode::Constant(-0.25),
    ] {
        let mut graph = ForwardGraph::new();
        assert!(graph.pad(graph.input(), &[1], mode).is_err());
        let spec = [-1, 2, 1, -1];
        graph.pad(graph.input(), &spec, mode)?;
        let x = Tensor::new((0..24).map(f64::from).collect(), vec![2, 4, 3])?.transpose(1, 2)?;
        let z = x.copy();
        x.set_requires_grad(true)?;
        z.set_requires_grad(true)?;
        let y = graph.forward(&x)?;
        let reference = pad(&z, &spec, mode)?;
        assert_eq!(y.shape(), [2, 3, 5]);
        assert_eq!(y.data(), reference.data());
        for dtype in [DType::F64, DType::F32] {
            let a = x.to_dtype(dtype)?;
            assert_eq!(
                xiyiml::no_grad(|| graph.forward(&a))?.data(),
                reference.data()
            );
        }
        y.sum()?.backward()?;
        reference.sum()?.backward()?;
        assert_eq!(x.grad(), z.grad());
    }
    Ok(())
}
