use std::{
    cell::RefCell,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
use xiyiml::{DType, Result, Tensor, profiler::*};

fn scopes(report: &ProfileReport) -> Vec<&ProfileEvent> {
    report
        .events
        .iter()
        .filter_map(|e| match e {
            TraceEvent::Scope(e) => Some(e),
            _ => None,
        })
        .collect()
}

#[test]
fn nested_scopes_shapes_steps_and_key_averages_are_consistent() -> Result<()> {
    let p = Profiler::start(ProfilerOptions {
        profile_memory: false,
        with_source: true,
        ..Default::default()
    })?;
    let outer = record_function("train \"研究\"\\\n\u{1}");
    let a = Tensor::ones(&[2])?;
    let _ = a.add_scalar(0.5)?;
    {
        let _inner = record_function("inner");
        let _ = Tensor::ones(&[3])?.add_scalar(0.2)?;
    }
    p.step()?;
    let _ = a.add_scalar(1.)?;
    drop(outer);
    let report = p.finish();
    assert!(!is_enabled());
    assert_eq!(report.steps, 1);
    assert_eq!(report.dropped_events, 0);
    let events = scopes(&report);
    let outer = events.iter().find(|e| e.name.starts_with("train")).unwrap();
    let inner = events.iter().find(|e| e.name == "inner").unwrap();
    assert_eq!(inner.parent_id, Some(outer.id));
    assert!(
        events
            .iter()
            .all(|e| !e.unfinished && !e.panicking && e.source.is_some())
    );
    assert!(
        events
            .iter()
            .all(|e| e.start_ns.saturating_add(e.duration_ns) <= report.duration_ns)
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| e.name == "tensor::add_scalar" && e.step == 1)
            .count(),
        1
    );
    let grouped = report
        .key_averages(true)
        .into_iter()
        .filter(|s| s.name == "tensor::add_scalar")
        .collect::<Vec<_>>();
    assert_eq!(grouped.len(), 2);
    let row = grouped.iter().find(|s| s.inputs[0].shape == [2]).unwrap();
    assert_eq!(row.calls, 2);
    assert_eq!(row.inputs[0].dtype, "F64");
    assert!(row.max_duration_ns >= row.min_duration_ns);
    assert!(report.table().contains("nested rows overlap"));
    let json = report.chrome_trace_json();
    assert!(json.contains("\\\"研究\\\"\\\\\\n\\u0001"));
    assert!(json.contains("\"source\""));
    Ok(())
}

#[test]
fn memory_tracks_shared_storage_instead_of_tensor_handles() -> Result<()> {
    let p = Profiler::start(ProfilerOptions::default())?;
    let a = Tensor::ones(&[4])?;
    let alias = a.view(&[2, 2])?;
    let cloned = a.clone();
    let copied = a.copy();
    assert_eq!(alias.storage_id(), a.storage_id());
    assert_ne!(copied.storage_id(), a.storage_id());
    drop(copied);
    drop(alias);
    drop(cloned);
    drop(a);
    let r = p.finish();
    assert_eq!(r.memory.storage_allocations, 2);
    assert_eq!(r.memory.allocated_bytes, 64);
    assert_eq!(r.memory.freed_bytes, 64);
    assert_eq!(r.memory.live_bytes, 0);
    assert_eq!(r.memory.peak_live_bytes, 64);
    assert!(!r.memory.counters_saturated);
    Ok(())
}

#[test]
fn memory_accounts_for_dtype_resize_and_preexisting_storage_explicitly() -> Result<()> {
    let p = Profiler::start(ProfilerOptions::default())?;
    let a = Tensor::ones(&[4])?;
    a.to_dtype_in_place(DType::F32)?;
    a.to_dtype_in_place(DType::F64)?;
    drop(a);
    let r = p.finish();
    assert_eq!(r.memory.storage_allocations, 1);
    assert_eq!(r.memory.storage_resizes, 2);
    assert_eq!(r.memory.allocated_bytes, 48);
    assert_eq!(r.memory.freed_bytes, 48);
    assert_eq!(r.memory.live_bytes, 0);
    assert_eq!(r.memory.peak_live_bytes, 32);
    let existing = Tensor::ones(&[3])?;
    let p = Profiler::start(ProfilerOptions::default())?;
    let view = existing.clone();
    drop(view);
    let untouched = p.finish();
    assert_eq!(untouched.memory.storage_allocations, 0);
    let p = Profiler::start(ProfilerOptions::default())?;
    existing.to_dtype_in_place(DType::F16)?;
    let r = p.finish();
    assert_eq!(r.memory.storage_allocations, 1);
    assert_eq!(r.memory.live_bytes, 6);
    drop(existing); // Reports are immutable snapshots at session finish.
    assert_eq!(r.memory.live_bytes, 6);
    Ok(())
}

#[test]
fn event_limit_bounds_trace_without_losing_memory_totals() -> Result<()> {
    let p = Profiler::start(ProfilerOptions {
        max_events: 1,
        ..Default::default()
    })?;
    for _ in 0..100 {
        let t = Tensor::ones(&[2])?;
        drop(t);
    }
    let r = p.finish();
    assert_eq!(r.events.len(), 1);
    assert_eq!(r.dropped_events, 199);
    assert_eq!(r.memory.storage_allocations, 100);
    assert_eq!(r.memory.allocated_bytes, 1600);
    assert_eq!(r.memory.freed_bytes, 1600);
    assert_eq!(r.memory.peak_live_bytes, 16);
    let p = Profiler::start(ProfilerOptions {
        profile_memory: false,
        max_events: 2,
        ..Default::default()
    })?;
    let a = record_function("a");
    let b = record_function("b");
    let c = record_function("dropped");
    drop(c);
    drop(b);
    drop(a);
    let r = p.finish();
    assert_eq!(r.events.len(), 2);
    assert_eq!(r.dropped_events, 1);
    Ok(())
}

#[test]
fn panic_drop_and_unfinished_guards_restore_thread_context() -> Result<()> {
    let p = Profiler::start(ProfilerOptions {
        profile_memory: false,
        ..Default::default()
    })?;
    assert!(Profiler::start(ProfilerOptions::default()).is_err());
    let failure = std::panic::catch_unwind(|| {
        let _scope = record_function("expected panic");
        panic!("scope test");
    });
    assert!(failure.is_err());
    assert!(is_enabled());
    let outer = record_function("outer");
    let inner = record_function("unfinished");
    drop(outer);
    let r = p.finish();
    assert!(
        scopes(&r)
            .iter()
            .any(|e| e.name == "expected panic" && e.panicking)
    );
    assert!(
        scopes(&r)
            .iter()
            .any(|e| e.name == "unfinished" && e.unfinished)
    );
    let p = Profiler::start(ProfilerOptions::default())?;
    drop(inner); // A stale guard cannot close an event in a new session.
    let scope = record_function("new session");
    drop(scope);
    assert_eq!(scopes(&p.finish()).len(), 1);
    let failure = std::panic::catch_unwind(|| {
        let _p = Profiler::start(ProfilerOptions::default()).unwrap();
        let _g = record_function("unwind session");
        panic!("session test");
    });
    assert!(failure.is_err());
    assert!(!is_enabled());
    assert!(
        Profiler::start(ProfilerOptions {
            max_events: 0,
            ..Default::default()
        })
        .is_err()
    );
    let _no_session = record_function("disabled");
    Ok(())
}

#[test]
fn profiling_preserves_values_leaf_state_and_higher_derivatives() -> Result<()> {
    let x = Tensor::parameter(vec![0.1, 0.3, 0.5, -0.2, -0.4, 0.6], vec![2, 3])?;
    let w = Tensor::parameter(vec![0.2, 0.1, -0.3, 0.4, 0.7, 0.5], vec![3, 2])?;
    let run = || -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let objective = x.matmul(&w)?.sin()?.square()?.sum()?;
        let g = objective
            .gradients(std::slice::from_ref(&x), None, true)?
            .remove(0);
        let h = objective.hvp(&x, &Tensor::ones(&[2, 3])?, false)?;
        Ok((objective.data(), g.data(), h.data()))
    };
    let reference = run()?;
    let version = x.version();
    let p = Profiler::start(ProfilerOptions::default())?;
    assert_eq!(run()?, reference);
    x.square()?.sum()?.backward()?;
    let r = p.finish();
    let names = r
        .key_averages(false)
        .into_iter()
        .map(|s| s.name)
        .collect::<Vec<_>>();
    for name in [
        "tensor::matmul",
        "tensor::sin",
        "autograd::gradients",
        "autograd::backward",
    ] {
        assert!(names.iter().any(|s| s == name), "{name}");
    }
    assert_eq!(x.version(), version);
    assert_eq!(
        x.grad().unwrap(),
        x.data().iter().map(|v| 2. * v).collect::<Vec<_>>()
    );
    assert!(w.grad().is_none());
    Ok(())
}

#[test]
fn sessions_are_thread_local_and_do_not_break_thread_local_destructors() -> Result<()> {
    let p = Profiler::start(ProfilerOptions {
        profile_memory: false,
        ..Default::default()
    })?;
    let child = std::thread::spawn(|| -> Result<ProfileReport> {
        assert!(!is_enabled());
        let p = Profiler::start(ProfilerOptions::default())?;
        {
            let _g = record_function("child");
            let _t = Tensor::ones(&[2])?;
        }
        Ok(p.finish())
    })
    .join()
    .unwrap()?;
    assert!(is_enabled());
    assert_eq!(scopes(&child).len(), 1);
    assert!(scopes(&p.finish()).is_empty());
    struct LateDrop(Arc<AtomicBool>);
    impl Drop for LateDrop {
        fn drop(&mut self) {
            let _t = Tensor::ones(&[2]).unwrap().add_scalar(0.5).unwrap();
            assert!(!is_enabled());
            self.0.store(true, Ordering::SeqCst);
        }
    }
    thread_local! {static LATE:RefCell<Option<LateDrop>>=const {RefCell::new(None)};}
    let done = Arc::new(AtomicBool::new(false));
    let moved = done.clone();
    std::thread::spawn(move || {
        LATE.with(|slot| *slot.borrow_mut() = Some(LateDrop(moved)));
        let p = Profiler::start(ProfilerOptions::default()).unwrap();
        drop(p); // ACTIVE is destroyed before the earlier initialized LATE slot.
    })
    .join()
    .unwrap();
    assert!(done.load(Ordering::SeqCst));
    Ok(())
}

#[test]
fn trace_export_roundtrips_utf8_and_propagates_io_errors() -> Result<()> {
    let p = Profiler::start(ProfilerOptions {
        profile_memory: false,
        ..Default::default()
    })?;
    {
        let _guard = record_function("转义\"\\\n\t\r\u{0}");
    }
    let r = p.finish();
    let path =
        std::env::temp_dir().join(format!("xiyiml-profiler-{}-trace.json", std::process::id()));
    r.export_chrome_trace(&path)?;
    let contents = std::fs::read_to_string(&path)?;
    std::fs::remove_file(path)?;
    assert_eq!(contents, r.chrome_trace_json());
    assert!(contents.starts_with("{\"traceEvents\":["));
    assert!(contents.contains("\\u0000"));
    assert!(r.export_chrome_trace(std::env::temp_dir()).is_err());
    Ok(())
}
