use xiyiml::{
    DType, Result, Tensor, cpu,
    nn::{Linear, Module},
    random::Rng,
};

#[test]
fn ordered_gemm_across_partial_segments_panels_and_parallel_rows() -> Result<()> {
    let (m, k, n) = (73, 1025, 513);
    let mut data = vec![0f32; m * k];
    for (i, row) in data.chunks_exact_mut(k).enumerate() {
        row[255] = 16_777_216.;
        row[256] = i as f32 + 1.;
        row[512] = -16_777_216.;
        row[1024] = 0.125;
    }
    let x = Tensor::from_f32_values(data, vec![m, k])?;
    let weight = Tensor::full(&[k, n], 1., DType::F32)?;
    let previous = cpu::num_threads();
    cpu::set_num_threads(1)?;
    let single = x.matmul(&weight)?;
    cpu::set_num_threads(4)?;
    let parallel = x.matmul(&weight)?;
    cpu::set_num_threads(previous)?;
    assert_eq!(single.data_f32_bits()?, parallel.data_f32_bits()?);
    for (i, row) in single.data().chunks_exact(n).enumerate() {
        assert!(row.iter().all(|&v| v == i as f64 + 1.125));
    }

    let layer = Linear::new(k, n, true, &mut Rng::new(19))?;
    layer.to_dtype(DType::F32)?;
    layer.weight.assign(&vec![1.; k * n])?;
    layer.bias.as_ref().unwrap().assign(&vec![0.1; n])?;
    let y = layer.forward(&x)?;
    for (i, row) in y.data_f32_bits()?.chunks_exact(n).enumerate() {
        let expected = (i as f32 + 1.125 + 0.1).to_bits();
        assert!(row.iter().all(|&v| v == expected));
    }
    Ok(())
}
