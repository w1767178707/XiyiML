use super::*;
use crate::no_grad;

fn bits(tensor: &Tensor) -> Vec<u64> {
    tensor.data().into_iter().map(f64::to_bits).collect()
}

#[test]
fn inference_matches_bptt_bits_at_thresholds_and_on_strided_inputs() -> Result<()> {
    let threshold = 0.75;
    let tau = 2.7;
    for dtype in [DType::F64, DType::F32, DType::F16, DType::BF16] {
        let epsilon = match dtype {
            DType::F64 => 2f64.powi(-53),
            DType::F32 => 2f64.powi(-24),
            DType::F16 => 2f64.powi(-11),
            _ => 2f64.powi(-8),
        };
        for reset in [Reset::Soft, Reset::Hard(0.), Reset::Hard(-0.125)] {
            for family in 0..3 {
                for decay in [false, true] {
                    let config = NeuronConfig {
                        threshold,
                        reset,
                        ..Default::default()
                    };
                    let neuron = match family {
                        0 => Neuron::integrate_and_fire(config)?,
                        1 => Neuron::lif(tau, decay, config)?,
                        _ => Neuron::parametric_lif(tau, decay, config, dtype)?,
                    };
                    let drive =
                        (threshold - reset.resting()) * if decay && family != 0 { tau } else { 1. };
                    let row = [drive - epsilon, drive, drive + epsilon];
                    let x = Tensor::new_with_dtype(
                        (0..42)
                            .map(|i| {
                                if i % 21 < 3 {
                                    row[i % 3]
                                } else {
                                    (i as f64 * 1.3).sin() + 0.37
                                }
                            })
                            .collect(),
                        [2, 7, 3],
                        dtype,
                    )?;
                    x.set_requires_grad(true)?;
                    let x = x.transpose(0, 1)?;
                    let (spikes, voltage) = neuron.multi_step_with_state(&x, None)?;
                    let (actual, final_v) = no_grad(|| neuron.multi_step_with_state(&x, None))?;
                    assert_eq!(
                        bits(&actual),
                        bits(&spikes),
                        "{dtype:?} family={family} decay={decay}"
                    );
                    assert_eq!(
                        bits(&final_v),
                        bits(&voltage),
                        "{dtype:?} family={family} decay={decay}"
                    );
                    let mut previous = None;
                    for time in 0..7 {
                        let (step, next) = no_grad(|| {
                            neuron.single_step_with_state(&x.select(0, time)?, previous.as_ref())
                        })?;
                        assert_eq!(bits(&step), bits(&actual.select(0, time)?));
                        previous = Some(next);
                    }
                    assert_eq!(bits(&previous.unwrap()), bits(&voltage));
                }
            }
        }
    }
    Ok(())
}
