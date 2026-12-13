use xiyiml::{
    DType, Result, Tensor,
    snn::{NeuronConfig, Reset, functional::*},
};

fn reference(key: &str) -> Vec<f64> {
    include_str!("fixtures/snn_functional.tsv")
        .lines()
        .find_map(|s| s.strip_prefix(&format!("{key}\t")))
        .unwrap()
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect()
}
fn check(key: &str, x: &Tensor) {
    let expected = reference(key);
    assert_eq!(expected.len(), x.numel());
    for (a, b) in x.data().into_iter().zip(expected) {
        assert!((a - b).abs() < 2e-11 * (1. + b.abs()), "{key}: {a} vs {b}");
    }
}
#[test]
fn generalized_recovery_matches_spikingjelly_voltage_adaptation_and_all_gradient_paths()
-> Result<()> {
    for reset in [Reset::Soft, Reset::Hard(-0.2)] {
        for detach_reset in [false, true] {
            let x = Tensor::parameter(vec![2.3, 0.1, 0.4, 1.7, -0.1, 3., 1.5, -0.1], [4, 2])?;
            let v = Tensor::parameter(vec![0.2, 0.5], [2])?;
            let w = Tensor::parameter(vec![0.1, -0.4], [2])?;
            let key = format!(
                "{}{}",
                if reset == Reset::Soft { "s" } else { "h" },
                u8::from(detach_reset)
            );
            let config = QuadraticRecovery {
                tau: 2.2,
                a0: 0.8,
                v_rest: 0.1,
                v_c: 0.7,
                tau_w: 1.8,
                a: 0.3,
                b: 0.4,
                neuron: NeuronConfig {
                    threshold: 0.9,
                    reset,
                    detach_reset,
                    ..Default::default()
                },
            };
            let result = izhikevich_multi_step(&x, &v, &w, config, true)?;
            let mut loss = Tensor::scalar(0.);
            for (i, y) in [
                &result.spikes,
                &result.voltage,
                &result.recovery,
                result.voltage_sequence.as_ref().unwrap(),
                result.recovery_sequence.as_ref().unwrap(),
            ]
            .iter()
            .enumerate()
            {
                check(&format!("{key}{i}"), y);
                loss = loss.add(&y.sum()?.scale((i + 1) as f64)?)?;
            }
            let first = x.select(0, 0)?;
            let (s, h, r) = izhikevich_step(&first, &v, &w, config)?;
            assert_eq!(s.data(), result.spikes.select(0, 0)?.data());
            assert_eq!(
                h.data(),
                result.voltage_sequence.unwrap().select(0, 0)?.data()
            );
            assert_eq!(
                r.data(),
                result.recovery_sequence.unwrap().select(0, 0)?.data()
            );
            let charged = lif_charge(&first, &v, 2.5, detach_reset, reset)?;
            check(&format!("{key}charge"), &charged);
            check(
                &format!("{key}reset"),
                &voltage_reset(&charged, &s, config.neuron)?,
            );
            for (i, g) in loss.gradients(&[x, v, w], None, false)?.iter().enumerate() {
                check(&format!("{key}g{i}"), g);
            }
        }
    }
    Ok(())
}

#[test]
fn compact_binary_layouts_handle_tail_padding_and_strided_views() -> Result<()> {
    let x = Tensor::new(reference("decoded"), [3, 5])?;
    for (t, key) in [(x.clone(), "packed"), (x.transpose(0, 1)?, "strided")] {
        let bytes = bit_spike_compress(&t);
        assert_eq!(
            bytes,
            reference(key).iter().map(|&x| x as u8).collect::<Vec<_>>()
        );
        assert_eq!(
            bit_spike_decompress(&bytes, &t.shape(), DType::F64)?.data(),
            t.data()
        );
    }
    assert_eq!(bit_pack_spike_dense(&x)?, [20, 21, 3]);
    assert_eq!(
        bit_spike_compress(&Tensor::new(vec![-2., 0., 0.4, 1.], [2, 2])?),
        [13]
    );
    assert_eq!(
        bit_pack_spike_dense(&Tensor::new(vec![-2., 0., 0.5, 0.51], [2, 2])?)?,
        [0, 2]
    );
    assert!(bit_spike_decompress(&[1], &[9], DType::F32).is_err());
    assert!(bit_spike_decompress(&[], &[usize::MAX, 2], DType::F32).is_err());
    assert!(bit_pack_spike_dense(&Tensor::scalar(1.)).is_err());
    let t = Tensor::ones(&[3])?;
    assert!(lif_charge(&t, &t, 0., false, Reset::Soft).is_err());
    assert!(
        izhikevich_step(
            &t,
            &t,
            &t,
            QuadraticRecovery {
                tau_w: f64::NAN,
                ..Default::default()
            }
        )
        .is_err()
    );
    Ok(())
}
