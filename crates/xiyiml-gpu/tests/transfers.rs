use xiyiml::{
    DType, Result, Tensor, cpu,
    nn::{Linear, Module},
    random::Rng,
    snn::{NeuronConfig, Reset, spike_ops::PackedSpikes},
};
use xiyiml_gpu::{Dynamics, Gpu, GpuMlp};

fn features(shape: &[usize]) -> Result<Tensor> {
    let x = (0..shape.iter().product())
        .map(|i| ((i * 53 + 3) % 41) as f32 / 16. - 0.75)
        .collect();
    Tensor::from_f32_values(x, shape.to_vec())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn bitstreams_match_dense_scans_across_frame_and_tile_boundaries() -> Result<()> {
    let gpu = Gpu::new()?;
    for (steps, width) in [
        (1, 1),
        (3, 7),
        (31, 17),
        (32, 31),
        (33, 32),
        (65, 33),
        (64, 127),
        (29, 128),
        (36, 129),
        (97, 513),
    ] {
        let x = gpu.upload(&features(&[steps, width])?)?;
        let initial = gpu.upload(&features(&[width])?)?;
        for (d, reset) in [
            (Dynamics::If, Reset::Soft),
            (
                Dynamics::Lif {
                    tau: 2.,
                    decay_input: false,
                },
                Reset::Hard(0.),
            ),
            (
                Dynamics::Lif {
                    tau: 2.5,
                    decay_input: true,
                },
                Reset::Hard(-0.125),
            ),
            (
                Dynamics::Lif {
                    tau: 3.,
                    decay_input: false,
                },
                Reset::Hard(0.25),
            ),
        ] {
            let config = NeuronConfig {
                threshold: 0.75,
                reset,
                ..Default::default()
            };
            let (dense, v) = gpu.spikes(&x, Some(&initial), d, config)?;
            let (bits, state) = gpu.packed_spikes(&x, Some(&initial), d, config)?;
            assert_eq!(PackedSpikes::pack(&dense.to_cpu()?)?, bits);
            assert_eq!(state.data_f32_bits()?, v.to_cpu()?.data_f32_bits()?);
        }
    }
    let x = gpu.upload(&features(&[33, 8, 16])?)?;
    let (bits, v) = gpu.packed_spikes(&x, None, Dynamics::If, Default::default())?;
    assert_eq!(bits.shape(), [33, 8, 16]);
    assert_eq!(v.shape(), [8, 16]);
    assert!(
        gpu.packed_spikes(&x, Some(&x), Dynamics::If, Default::default())
            .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn downloading_multiple_tensors_preserves_views_and_verifies_device() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = features(&[7, 17])?.transpose(0, 1)?;
    let gx = gpu.upload(&x)?;
    let small = gpu.upload(&features(&[1])?)?.reshape(&[])?;
    let flat = gx.reshape(&[119])?;
    let out = gpu.download(&[&small, &gx, &flat, &small])?;
    assert_eq!(out[0].shape(), Vec::<usize>::new());
    assert_eq!(out[0].item()?, out[3].item()?);
    assert_eq!(x.data_f32_bits()?, out[1].data_f32_bits()?);
    assert_eq!(flat.shape(), out[2].shape());
    assert_eq!(x.data_f32_bits()?, out[2].data_f32_bits()?);
    assert!(gpu.download(&[])?.is_empty());
    let other = Gpu::new()?.upload(&x)?;
    assert!(gpu.download(&[&gx, &other]).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn narrow_layers_match_cpu_and_owned_results_survive_reuse() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(36);
    cpu::with_linear_precision(cpu::LinearPrecision::Float32, || {
        for (m, k, n) in [
            (1, 784, 10),
            (15, 65, 9),
            (16, 128, 32),
            (17, 63, 73),
            (32, 64, 10),
            (33, 33, 32),
            (129, 127, 8),
        ] {
            let a = Linear::new(k, 64, true, &mut rng)?;
            let b = Linear::new(64, n, false, &mut rng)?;
            a.to_dtype(DType::F32)?;
            b.to_dtype(DType::F32)?;
            let model = GpuMlp::from_cpu(&gpu, &[&a, &b])?;
            let x = features(&[m, k])?;
            let y = b.forward(&a.forward_relu(&x)?)?;
            let gx = gpu.upload(&x)?;
            let owned = model.forward(&gx)?;
            for rows in [m + 1, m, m + 2] {
                model.forward(&gpu.upload(&features(&[rows, k])?)?)?;
            }
            for (cpu, gpu) in y.data().into_iter().zip(owned.to_cpu()?.data()) {
                assert!((cpu - gpu).abs() <= 2e-5 * (1. + cpu.abs()));
            }
        }
        Ok(())
    })
}
