use xiyiml::{
    Result, Tensor,
    cpu::{self, MatmulPrecision},
};

#[test]
fn reassigned_rhs_refreshes_partial_panels_and_broadcasts() -> Result<()> {
    let (k, n) = (257, 259);
    let x = Tensor::from_f32_values(
        (0..3 * 9 * k)
            .map(|i| ((i * 37 % 127) as f32 - 63.) / 64.)
            .collect(),
        vec![3, 9, k],
    )?;
    let rhs = Tensor::from_f32_values(vec![0.; k * n], vec![1, k, n])?;
    for precision in [MatmulPrecision::Float64, MatmulPrecision::Float32] {
        cpu::with_matmul_precision(precision, || -> Result<()> {
            for pass in 0..5 {
                let data = (0..k * n)
                    .map(|i| ((i * (71 + pass) % 89) as f32 - 44.) / 128.)
                    .collect::<Vec<_>>();
                rhs.assign(&data.iter().copied().map(f64::from).collect::<Vec<_>>())?;
                let y = x.matmul(&rhs)?;
                let cached = x.matmul(&rhs)?;
                assert_eq!(cached.data_f32_bits()?, y.data_f32_bits()?);
                for (row, actual) in x.data().chunks_exact(k).zip(y.data().chunks_exact(n)) {
                    for col in [0, 7, 8, 15, 16, n - 4, n - 3, n - 2, n - 1] {
                        let exact: f64 = row
                            .iter()
                            .zip(data.chunks_exact(n))
                            .map(|(v, w)| v * f64::from(w[col]))
                            .sum();
                        assert_eq!(actual[col], exact);
                    }
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}
