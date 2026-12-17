use xiyiml::{
    DType, Result, Tensor, cpu,
    nn::{Linear, Module},
    random::Rng,
};

#[test]
fn exact_forward_keeps_wide_gradients_and_invalidates_changed_weights() -> Result<()> {
    let layer = Linear::new(256, 128, true, &mut Rng::new(38))?;
    layer.to_dtype(DType::F32)?;
    layer.weight.assign(&vec![1.; 128 * 256])?;
    layer.bias.as_ref().unwrap().assign(&[0.125; 128])?;
    let x = Tensor::full(&[128, 256], 1., DType::F32)?;
    let y = layer.forward(&x)?;
    assert!(y.data().iter().all(|&v| v == 256.125));
    let mut seed = vec![0.; 128 * 128];
    seed[..128].fill(16_777_216.);
    seed[128..256].fill(1.);
    seed[256..384].fill(-16_777_216.);
    y.backward_with_grad(&seed)?;
    assert!(layer.weight.grad().unwrap().iter().all(|&g| g == 1.));

    let mut w = vec![0.; 256 * 128];
    for row in w.as_chunks_mut::<256>().0 {
        row[..3].copy_from_slice(&[16_777_216., 1., -16_777_216.]);
    }
    layer.weight.assign(&w)?;
    assert!(layer.forward(&x)?.data().iter().all(|&v| v == 1.125));
    Ok(())
}

#[test]
fn parallel_frame_follows_mutation_and_uneven_rows() -> Result<()> {
    let mut rng = Rng::new(823);
    let layer = Linear::new(257, 129, false, &mut rng)?;
    layer.to_dtype(DType::F32)?;
    let x = Tensor::full(&[127, 257], 0., DType::F32)?;
    let values = (0..x.numel()).map(|_| rng.uniform()).collect::<Vec<_>>();
    x.assign(&values)?;
    let saved = cpu::num_threads();
    let _guard = cpu::cache_online_input(&x);
    for sign in [1., -1.] {
        if sign < 0. {
            x.assign(&values.iter().map(|&v| -v).collect::<Vec<_>>())?;
        }
        cpu::set_num_threads(1)?;
        let serial = layer.forward(&x)?;
        let reference = serial.sum()?.gradients(&layer.parameters(), None, false)?;
        cpu::set_num_threads(4)?;
        for _ in 0..2 {
            let parallel = layer.forward(&x)?;
            assert_eq!(parallel.data_f32_bits()?, serial.data_f32_bits()?);
            let grads = parallel
                .sum()?
                .gradients(&layer.parameters(), None, false)?;
            assert_eq!(grads[0].data_f32_bits()?, reference[0].data_f32_bits()?);
        }
    }
    cpu::set_num_threads(saved)
}
