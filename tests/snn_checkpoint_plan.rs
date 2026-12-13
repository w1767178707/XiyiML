use std::cell::Cell;
use xiyiml::{
    DType, Result, Tensor, profiler,
    snn::{functional::multi_step_forward, memopt::*},
};

fn scan(x: &Tensor, states: &[Tensor], p: &[Tensor]) -> Result<(Tensor, Vec<Tensor>)> {
    let (mut v, mut w) = (states[0].clone(), states[1].clone());
    let y = multi_step_forward(x, |input| {
        v = v.mul(&p[0])?.sub(&w)?.add(input)?.tanh()?;
        w = w.scale(0.6)?.add(&v.mean()?.scale(0.1)?)?;
        v.square()
    })?;
    Ok((y, vec![v, w]))
}

fn inputs(n: usize) -> Result<(Tensor, Vec<Tensor>, Vec<Tensor>)> {
    let x = Tensor::parameter(
        (0..n * 2).map(|i| ((i % 17) as f64 - 8.) / 19.).collect(),
        [2, n],
    )?
    .transpose(0, 1)?;
    let states = vec![
        Tensor::parameter(vec![0.1, 0.3], [2])?,
        Tensor::parameter(vec![0.02], [])?,
    ];
    let params = vec![Tensor::parameter(vec![0.3, 0.55], [2])?];
    Ok((x, states, params))
}

#[test]
fn coupled_states_keep_full_gradients_across_uneven_chunks() -> Result<()> {
    let (x, s, p) = inputs(15)?;
    let leaves = [x.clone(), s[0].clone(), s[1].clone(), p[0].clone()];
    let evaluate = |(y, h): (Tensor, Vec<Tensor>)| -> Result<Vec<Tensor>> {
        let mut values = vec![y, h[0].clone(), h[1].clone()];
        let loss = values[0].sum()?.add(&values[1].sum()?)?.add(&values[2])?;
        let grads = loss.gradients(&leaves, None, true)?;
        let curvature = grads[3].sum()?.gradients(&leaves, None, false)?;
        values.extend(grads);
        values.extend(curvature);
        Ok(values)
    };
    let expected = evaluate(scan(&x, &s, &p)?)?;
    for chunk in [1, 4, 15, 19] {
        let actual = evaluate(checkpoint_sequence_many(&x, &s, &p, chunk, scan)?)?;
        for (a, b) in actual.iter().zip(&expected) {
            assert_eq!(a.shape(), b.shape());
            for (u, v) in a.data().iter().zip(b.data()) {
                assert!((u - v).abs() < 1e-11, "chunk {chunk}: {u} vs {v}");
            }
        }
    }
    let (_, last) = checkpoint_sequence_many(&x, &s, &p, 4, scan)?;
    let grad = last[1].gradients(&leaves, None, false)?;
    assert_ne!(grad[0].data()[0], 0.);
    Ok(())
}

#[test]
fn reject_incompatible_state_and_changed_replay() -> Result<()> {
    let (x, s, p) = inputs(5)?;
    assert!(checkpoint_sequence_many(&x, &[], &p, 1, scan).is_err());
    assert!(checkpoint_sequence_many(&x, &[s[0].to_dtype(DType::F32)?], &p, 1, scan).is_err());
    assert!(checkpoint_sequence_many(&x, &s, &p, 2, |x, _, _| Ok((x.clone(), vec![]))).is_err());
    assert!(
        checkpoint_sequence_many(&x, &s, &p, 2, |x, h, _| Ok((
            x.clone(),
            vec![h[1].clone(), h[0].clone()]
        )))
        .is_err()
    );
    assert!(
        checkpoint_sequence_many(&x, &s, &p, 2, |x, h, _| Ok((
            x.clone(),
            vec![h[0].clone(), h[1].to_dtype(DType::F32)?]
        )))
        .is_err()
    );
    assert!(
        checkpoint_sequence_many(&x, &s, &p, 2, |x, h, _| Ok((
            x.to_dtype(DType::F32)?,
            h.to_vec()
        )))
        .is_err()
    );
    for mode in 0..3 {
        let called = Cell::new(false);
        let (y, _) = checkpoint_sequence_many(&x, &s, &p, 5, move |x, h, p| {
            let (mut out, mut state) = scan(x, h, p)?;
            if called.replace(true) {
                match mode {
                    0 => out = out.unsqueeze(1)?,
                    1 => state[1] = state[1].add_scalar(1.)?,
                    _ => state[1] = state[1].unsqueeze(0)?,
                }
            }
            Ok((out, state))
        })?;
        assert!(y.sum()?.backward().is_err());
    }
    Ok(())
}

#[test]
fn budget_search_matches_exhaustive_partitions_and_checks_overflow() -> Result<()> {
    for n in [1, 2, 7, 15, 67, 128] {
        let (x, s, p) = inputs(n)?;
        let estimate = CheckpointEstimate::new(&x, &s, &p, &s[0], 120)?;
        let all = (1..=n)
            .map(|c| estimate.for_chunk(c))
            .collect::<Result<Vec<_>>>()?;
        let cheapest = all
            .iter()
            .min_by_key(|v| (v.estimated_peak_bytes, v.chunks))
            .unwrap();
        assert_eq!(estimate.plan(None)?, *cheapest);
        assert!(
            estimate
                .plan(Some(cheapest.estimated_peak_bytes - 1))
                .is_err()
        );
        for target in &all {
            let budget = target.estimated_peak_bytes;
            let expected = all
                .iter()
                .filter(|v| v.estimated_peak_bytes <= budget)
                .min_by_key(|v| (v.chunks, v.estimated_peak_bytes))
                .unwrap();
            assert_eq!(estimate.plan(Some(budget))?, *expected);
        }
        assert!(estimate.for_chunk(0).is_err());
        assert!(CheckpointEstimate::new(&x, &s, &p, &s[0], usize::MAX).is_err());
    }
    let x = Tensor::ones(&[6, 4])?.to_dtype(DType::F16)?;
    let h = x.select(0, 0)?;
    let plan = CheckpointEstimate::new(&x, std::slice::from_ref(&h), &[], &h, 8)?.for_chunk(4)?;
    assert_eq!(plan.verification_bytes, 4 * (24 + 8));
    assert_eq!(plan.retained_bytes, 2 * (48 + 8));
    Ok(())
}

#[test]
fn profiler_probe_is_isolated_and_retained_storage_matches_plan() -> Result<()> {
    let (x, s, p) = inputs(128)?;
    let outer = profiler::Profiler::start(Default::default())?;
    assert!(CheckpointEstimate::probe(&x, &s, &p, scan).is_err());
    assert!(profiler::is_enabled());
    assert_eq!(outer.finish().memory.allocated_bytes, 0);
    let before = p[0].data();
    CheckpointEstimate::probe(&x, &s, &p, |x, s, p| {
        p[0].assign(&[0., 0.])?;
        scan(x, s, p)
    })?;
    assert_eq!(before, p[0].data());
    assert!(!profiler::is_enabled());
    let cost = CheckpointEstimate::probe(&x, &s, &p, scan)?;
    let plan = cost.plan(None)?;
    let ((y, _), full) = profiler::profile(Default::default(), || scan(&x, &s, &p))?;
    let ((out, _), recomputed) = profiler::profile(Default::default(), || {
        checkpoint_sequence_many(&x, &s, &p, plan.chunk, scan)
    })?;
    assert_eq!(y.data(), out.data());
    assert_eq!(recomputed.memory.live_bytes, plan.retained_bytes as u64);
    assert!(plan.retained_bytes + plan.verification_bytes < full.memory.live_bytes as usize);
    println!(
        "forward logical live bytes: eager {}, checkpoint {}, verification upper bound {}, chunk {}",
        full.memory.live_bytes, recomputed.memory.live_bytes, plan.verification_bytes, plan.chunk
    );
    Ok(())
}

#[test]
fn probe_uses_training_requirements_inside_no_grad() -> Result<()> {
    let (x, s, p) = inputs(64)?;
    let probe = || {
        CheckpointEstimate::probe(&x, &s, &p, |v, h, w| {
            assert!(v.requires_grad() && xiyiml::is_grad_enabled());
            scan(v, h, w)
        })?
        .for_chunk(8)
    };
    assert_eq!(
        probe()?.estimated_peak_bytes,
        xiyiml::no_grad(probe)?.estimated_peak_bytes
    );
    Ok(())
}
