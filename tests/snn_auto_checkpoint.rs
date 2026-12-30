use std::{cell::Cell, rc::Rc};
use xiyiml::{
    Result, Tensor, profiler,
    snn::{
        functional::multi_step_forward,
        memopt::{AutoCheckpoint, CheckpointEstimate},
    },
};

fn scan(x: &Tensor, states: &[Tensor], p: &[Tensor]) -> Result<(Tensor, Vec<Tensor>)> {
    let mut v = states[0].clone();
    let mut w = states[1].clone();
    let y = multi_step_forward(x, |frame| {
        v = v.mul(&p[0])?.add(frame)?.sub(&w)?.tanh()?;
        w = w.scale(0.6)?.add(&v.scale(0.1)?)?;
        Ok(v.clone())
    })?;
    Ok((y, vec![v, w]))
}

#[test]
fn auto_partition_matches_unrolled_model_and_budget() -> Result<()> {
    let x = Tensor::parameter(vec![0.1; 126], [63, 2])?;
    let s = [
        Tensor::parameter(vec![0.1, 0.2], [2])?,
        Tensor::zeros(&[2])?,
    ];
    let p = [Tensor::parameter(vec![0.4, 0.5], [2])?];
    let leaves = [x.clone(), s[0].clone(), p[0].clone()];
    let (eager, end) = scan(&x, &s, &p)?;
    let grad = |y: &Tensor, v: &Tensor| y.sum()?.add(&v.sum()?)?.gradients(&leaves, None, false);
    let expected = grad(&eager, &end[0])?;

    let mut auto = AutoCheckpoint::new(scan);
    let best = auto.plan(&x, &s, &p, None)?;
    assert_eq!(
        best,
        CheckpointEstimate::probe(&x, &s, &p, scan)?.plan(None)?
    );
    assert!(best.chunks > 1);
    assert!(
        auto.run(&x, &s, &p, Some(best.estimated_peak_bytes - 1))
            .is_err()
    );
    assert_eq!(auto.plan(&x, &s, &p, Some(usize::MAX))?.chunks, 1);
    let out = auto.run(&x, &s, &p, Some(best.estimated_peak_bytes))?;
    assert_eq!(out.plan, best);
    assert_eq!(out.output.data(), eager.data());
    for (a, b) in out.states.iter().zip(end) {
        assert_eq!(a.data(), b.data());
    }
    for (a, b) in grad(&out.output, &out.states[0])?.iter().zip(expected) {
        for (u, v) in a.data().iter().zip(b.data()) {
            assert!((u - v).abs() < 1e-10);
        }
    }
    Ok(())
}

#[test]
fn temporal_length_and_budget_reuse_profile_but_new_metadata_reprobes() -> Result<()> {
    let calls = Rc::new(Cell::new(0));
    let count = calls.clone();
    let mut auto = AutoCheckpoint::new(move |x, h, p| {
        count.set(count.get() + 1);
        scan(x, h, p)
    });
    let s = [Tensor::zeros(&[2])?, Tensor::zeros(&[2])?];
    let p = [Tensor::parameter(vec![0.4, 0.5], [2])?];
    let x = Tensor::ones(&[8, 2])?;
    let mut plan = auto.plan(&x, &s, &p, None)?;
    assert_eq!(calls.get(), 1);
    let long = Tensor::ones(&[65, 2])?;
    let profile = profiler::Profiler::start(Default::default())?;
    assert_ne!(auto.plan(&long, &s, &p, Some(usize::MAX))?, plan);
    assert_eq!(calls.get(), 1);
    profile.finish();
    plan = auto.plan(&long, &s, &p, None)?;
    assert_eq!(
        plan,
        CheckpointEstimate::probe(&long, &s, &p, scan)?.plan(None)?
    );
    assert_eq!(calls.get(), 1);
    x.set_requires_grad(true)?;
    auto.plan(&x, &s, &p, None)?;
    assert_eq!(calls.get(), 2);
    auto.clear_profile();
    auto.plan(&x, &s, &p, None)?;
    assert_eq!(calls.get(), 3);
    Ok(())
}

#[test]
fn rejects_chunk_shape_different_from_probe() -> Result<()> {
    let mut auto = AutoCheckpoint::new(|x, h, _| {
        let y = if x.shape()[0] == 1 {
            x.clone()
        } else {
            x.unsqueeze(1)?
        };
        Ok((y, h.to_vec()))
    });
    assert!(
        auto.run(
            &Tensor::ones(&[8, 2])?,
            &[Tensor::zeros(&[2])?],
            &[],
            Some(usize::MAX)
        )
        .is_err()
    );
    Ok(())
}
