#[path = "support/snn_stream.rs"]
mod reference;

use xiyiml::{
    Result, Tensor,
    nn::{Module, StepMode},
    snn::{Neuron, SpikingLayer},
};

const DATA: &str = include_str!("fixtures/snn_stream.tsv");

#[test]
fn spikingjelly_post_reset_trace_and_all_seeds() -> Result<()> {
    for case in reference::cases(DATA)? {
        case.x.set_requires_grad(true)?;
        case.v0.set_requires_grad(true)?;
        let cell = case.cell()?;
        let (y, v) = cell.multi_step_trace(&case.x, Some(&case.v0))?;
        assert!(cell.v_seq()?.is_none() && cell.voltage().is_none());
        assert_eq!(y.data(), case.y.data(), "{}", case.name);
        case.check(&v.data(), &case.v);
        y.mul(&case.dy)?
            .sum()?
            .add(&v.mul(&case.dv)?.sum()?)?
            .add(&v.select(0, 4)?.mul(&case.end)?.sum()?)?
            .backward()?;
        case.check(&case.x.grad().unwrap(), &case.dx);
        case.check(&case.v0.grad().unwrap(), &case.initial);
        if let Some(expected) = &case.dw {
            case.check(&cell.w().unwrap().grad().unwrap(), expected);
        }
    }
    Ok(())
}

#[test]
fn history_append_replace_detach_and_stateless_batches() -> Result<()> {
    let case = reference::cases(DATA)?.pop().unwrap();
    let mut cell = case.cell()?;
    cell.store_v_seq(true);
    case.x.set_requires_grad(true)?;
    let (_, expected) = cell.multi_step_trace(&case.x, None)?;
    for i in 0..2 {
        cell.single_step(&case.x.select(0, i)?)?;
    }
    case.check(&cell.v_seq()?.unwrap().data(), &expected.narrow(0, 0, 2)?);
    cell.multi_step(&case.x.narrow(0, 2, 3)?)?;
    case.check(&cell.v_seq()?.unwrap().data(), &expected.narrow(0, 2, 3)?);
    assert!(cell.v_seq()?.unwrap().requires_grad());
    assert!(cell.multi_step(&case.x.unsqueeze(-1)?).is_err());
    assert_eq!(cell.v_seq()?.unwrap().shape(), [3, 2]);
    cell.detach_state();
    assert!(!cell.v_seq()?.unwrap().requires_grad());
    assert!(!cell.voltage().unwrap().requires_grad());
    cell.store_v_seq(false);
    assert!(cell.v_seq()?.is_none() && cell.voltage().is_some());
    cell.reset();
    cell.store_v_seq(true);
    let mut layer = SpikingLayer::rate(cell);
    for mode in [
        StepMode::BatchFirst,
        StepMode::TimeMajor,
        StepMode::TimeLast,
    ] {
        layer.set_step_mode(mode);
        let x = if mode == StepMode::TimeMajor {
            case.x.clone()
        } else {
            case.x.transpose(0, 1)?
        };
        for _ in 0..2 {
            layer.forward(&x)?;
            assert!(layer.cell().voltage().is_none());
            case.check(&layer.cell().v_seq()?.unwrap().data(), &expected);
        }
    }
    layer.set_step_mode(StepMode::Single);
    assert!(layer.cell().v_seq()?.is_none());
    Ok(())
}

#[test]
fn leak_rounding_at_the_f32_threshold() -> Result<()> {
    let cell = Neuron::lif(3., false, Default::default())?;
    // With SpikingJelly 2.1's leak ordering the lower input does not fire.
    // v * (1 - 1/tau) rounds both of these adjacent inputs to threshold.
    let prior = 0.749_023_44_f32;
    let low = 0.500_651_f32;
    let v = Tensor::from_f32_values(vec![prior; 2], vec![2])?;
    let x = Tensor::from_f32_values(vec![low, f32::from_bits(low.to_bits() + 1)], vec![2])?;
    assert_eq!(
        cell.single_step_with_state(&x, Some(&v))?.0.data(),
        [0., 1.]
    );
    Ok(())
}
