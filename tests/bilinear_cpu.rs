use xiyiml::{DType, Result, Tensor, nn::functional::bilinear};

#[test]
fn bilinear_contractions_match_einsum_and_gradients() -> Result<()> {
    for (right, outputs) in [(3, 5), (7, 2)] {
        for dtype in [DType::F32, DType::F64] {
            let make = |shape: &[usize]| -> Result<Tensor> {
                let n = shape.iter().product::<usize>();
                let data = (0..n).map(|i| ((i * 17 % 31) as f64 - 15.) / 21.).collect();
                let t = Tensor::new_with_dtype(data, shape.to_vec(), dtype)?;
                t.set_requires_grad(true)?;
                Ok(t)
            };
            let x = make(&[2, 4, 3])?;
            let y = make(&[2, 3, right])?;
            let w = make(&[outputs, 4, right])?;
            let b = make(&[outputs])?;
            let inputs = [&x, &y, &w, &b];
            let run = |reference| -> Result<Vec<f64>> {
                for input in inputs {
                    input.zero_grad();
                }
                let left = x.transpose(1, 2)?;
                let z = if reference {
                    Tensor::einsum("...i,oij,...j->...o", &[left, w.clone(), y.clone()])?.add(&b)?
                } else {
                    bilinear(&left, &y, &w, Some(&b))?
                };
                assert_eq!(z.shape(), [2, 3, outputs]);
                z.square()?.sum()?.backward()?;
                let mut data = z.data();
                for input in inputs {
                    data.extend(input.grad().unwrap());
                }
                Ok(data)
            };
            let tol = if dtype == DType::F64 { 1e-12 } else { 2e-5 };
            for (a, b) in run(false)?.into_iter().zip(run(true)?) {
                assert!((a - b).abs() <= tol * (1. + b.abs()), "{a} != {b}");
            }
        }
    }
    Ok(())
}
