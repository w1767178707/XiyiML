use xiyiml::{
    DType, Result, Tensor, cpu,
    nn::{Linear, Module},
    no_grad,
    random::Rng,
};

fn values(rows: usize, width: usize, rng: &mut Rng) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..rows * width)
            .map(|_| rng.uniform() as f32 - 0.5)
            .collect(),
        vec![rows, width],
    )
}

#[test]
fn odd_panels_preserve_f64_dots_and_bias_across_workers() -> Result<()> {
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            cpu::set_num_threads(self.0).unwrap();
        }
    }
    let _restore = Restore(cpu::num_threads());
    let mut rng = Rng::new(416);
    let (m, k, n) = (133, 513, 515);
    let x = values(m, k, &mut rng)?;
    let layer = Linear::new(k, n, true, &mut rng)?;
    layer.to_dtype(DType::F32)?;
    let rhs = layer.weight.transpose(0, 1)?;
    cpu::set_num_threads(1)?;
    let reference = x.matmul(&rhs)?;
    cpu::set_num_threads(4)?;
    let cached = x.matmul(&rhs)?;
    assert_eq!(reference.data_f32_bits()?, cached.data_f32_bits()?);
    let (input, weights, dots) = (x.data(), rhs.data(), reference.data());
    let biased = no_grad(|| layer.forward(&x))?.data();
    let bias = layer.bias.as_ref().unwrap().data();
    for i in [0, 5, 6, 31, 76, m - 1] {
        for j in [0, 7, 8, n - 4, n - 3, n - 2, n - 1] {
            let expected = (0..k)
                .map(|p| input[i * k + p] * weights[p * n + j])
                .sum::<f64>() as f32;
            assert_eq!(dots[i * n + j], f64::from(expected));
            assert_eq!(biased[i * n + j], f64::from(expected + bias[j] as f32));
        }
    }
    layer.weight.assign(&vec![0.; k * n])?;
    assert!(x.matmul(&rhs)?.data().iter().all(|&v| v == 0.));
    Ok(())
}
