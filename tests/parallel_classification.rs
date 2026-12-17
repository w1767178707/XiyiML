use xiyiml::{DType, Result, Tensor, cpu, loss::cross_entropy_with_accuracy, no_grad};

#[test]
fn parallel_classification_preserves_row_order_and_validation() -> Result<()> {
    let (batch, classes) = (513, 515);
    let labels: Vec<_> = (0..batch).map(|i| (i * 23) % classes).collect();
    let original = cpu::num_threads();
    for dtype in [DType::F32, DType::F64] {
        let values = (0..batch * classes)
            .map(|i| (i % 197) as f64 / 27. - 3.)
            .collect();
        let x = Tensor::new_with_dtype(values, [classes, batch], dtype)?
            .transpose(0, 1)?
            .detach();
        x.set_requires_grad(true)?;
        let run = |threads| -> Result<_> {
            cpu::set_num_threads(threads)?;
            x.zero_grad();
            let (loss, accuracy) = cross_entropy_with_accuracy(&x, &labels)?;
            let (eval, hit) = no_grad(|| cross_entropy_with_accuracy(&x, &labels))?;
            assert_eq!((loss.item()?, accuracy), (eval.item()?, hit));
            loss.backward()?;
            Ok((loss.item()?, accuracy, x.grad().unwrap()))
        };
        assert_eq!(run(1)?, run(4)?);
    }
    let mut bad = vec![0.; batch * classes];
    *bad.last_mut().unwrap() = f64::INFINITY;
    let x = Tensor::parameter(bad, [batch, classes])?;
    assert!(cross_entropy_with_accuracy(&x, &labels).is_err());
    assert!(no_grad(|| cross_entropy_with_accuracy(&x, &labels)).is_err());
    cpu::set_num_threads(original)
}
