use xiyiml::{
    DType, Result, Tensor, cpu,
    nn::{Linear, Module},
    random::Rng,
};

#[test]
fn tracked_affine_is_bit_stable_with_uneven_worker_tiles_and_updated_weights() -> Result<()> {
    let (m, k, n) = (43, 129, 193);
    let layer = Linear::new(k, n, true, &mut Rng::new(293))?;
    layer.to_dtype(DType::F32)?;
    let x = Tensor::new_with_dtype(
        (0..m * k).map(|i| (i % 71) as f64 / 49. - 0.7).collect(),
        [m, k],
        DType::F32,
    )?;
    x.set_requires_grad(true)?;
    let bias = layer.bias.as_ref().unwrap();
    let g = (0..m * n)
        .map(|i| (i % 89) as f64 / 55. - 0.6)
        .collect::<Vec<_>>();
    let run = |workers| -> Result<_> {
        cpu::set_num_threads(workers)?;
        x.zero_grad();
        layer.weight.zero_grad();
        bias.zero_grad();
        let y = layer.forward(&x)?;
        y.backward_with_grad(&g)?;
        let bits = |a: &Tensor| {
            a.grad()
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        };
        Ok((
            y.data_f32_bits()?,
            bits(&x),
            bits(&layer.weight),
            bits(bias),
        ))
    };
    for scale in [-0.75, 0.25] {
        layer.weight.detach().assign(
            &(0..n * k)
                .map(|i| scale * ((i % 97) as f64 / 47. - 0.5))
                .collect::<Vec<_>>(),
        )?;
        let parallel = run(4)?;
        assert_eq!(parallel, run(1)?);
        assert_eq!(parallel, run(2)?);
    }
    Ok(())
}
