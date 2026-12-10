use xiyiml::{
    Result, Tensor,
    nn::{
        Dropout, Identity, Linear, Module, ModuleDict, ModuleExt, ModuleList, ParameterDict,
        Sequential,
    },
    optim::{Adam, AdamConfig, Optimizer, ParameterGroup},
    profiler::{
        self, CpuSort, Profiler, ProfilerOptions, TableOptions, TraceEvent, record_function,
    },
    random::Rng,
};

#[test]
fn snapshots_preserve_view_layout_and_exact_independent_storage() -> Result<()> {
    let mut params = ParameterDict::new();
    let p = Tensor::parameter(vec![1., 2., 3., 4.], [2, 2])?;
    let t = p.transpose(0, 1)?.detach();
    params.insert("normal", p.clone())?;
    params.insert("transpose", t)?;
    let snapshot = params.snapshot_state_dict()?;
    assert!(!snapshot["normal"].requires_grad());
    assert_eq!(
        snapshot["normal"].storage_id(),
        snapshot["transpose"].storage_id()
    );
    assert_ne!(snapshot["normal"].storage_id(), p.storage_id());
    p.assign(&[0.; 4])?;
    assert_eq!(snapshot["transpose"].data(), [1., 3., 2., 4.]);
    params.load_state_dict(&snapshot)?;
    assert_eq!(p.data(), [1., 2., 3., 4.]);
    snapshot["normal"].assign(&[6., 7., 8., 9.])?;
    assert_eq!(snapshot["transpose"].data(), [6., 8., 7., 9.]);
    assert_eq!(p.data(), [1., 2., 3., 4.]);
    Ok(())
}

#[test]
fn group_selection_handles_ties_frozen_parameters_and_bad_names() -> Result<()> {
    let mut ps = ParameterDict::new();
    let weight = Tensor::parameter(vec![1.], [1])?;
    ps.insert("weight", weight.clone())?;
    ps.insert("tied", weight.clone())?;
    ps.insert("bias", Tensor::parameter(vec![0.], [1])?)?;
    ps.insert("frozen", Tensor::zeros(&[2])?)?;
    assert_eq!(ps.named_trainable_parameters()?.len(), 2);
    let settings = [(0.01, 0.1), (0.02, 0.)];
    let groups = ParameterGroup::by_name(&ps, &settings, |n, _| usize::from(n == "bias"))?;
    assert_eq!(groups[0].parameters.len(), 1);
    assert_eq!(groups[0].parameters[0].id(), weight.id());
    assert_eq!(groups[1].weight_decay, 0.);
    assert!(ParameterGroup::by_name(&ps, &settings, |n, _| usize::from(n == "tied")).is_err());
    assert!(ParameterGroup::by_name(&ps, &settings, |_, _| 0).is_err());
    assert!(ParameterGroup::by_name(&ps, &settings, |_, _| 3).is_err());
    Ok(())
}

#[test]
fn replaced_children_keep_registration_position_and_receive_container_mode() -> Result<()> {
    let mut rng = Rng::new(5);
    let mut seq = Sequential::new().add_named("head", Linear::new(2, 3, true, &mut rng)?)?;
    let original = seq.trainable_parameters()?[0].id();
    seq.set_training(false);
    assert!(seq.replace_named("absent", Identity).is_err());
    let old = seq.replace_named("head", Dropout::new(0.5, 12)?)?;
    assert_eq!(old.trainable_parameters()?[0].id(), original);
    assert!(seq.named_parameters().is_empty());
    assert!(!seq.get_named("head").unwrap().is_training());
    let mut list = ModuleList::new();
    list.push(Linear::new(2, 3, true, &mut rng)?);
    let retained = list.get(0).unwrap().parameters()[0].id();
    list.set_training(false);
    list.insert(0, Dropout::new(0.5, 3)?)?;
    assert!(!list.get(0).unwrap().is_training());
    list.get_mut(0).unwrap().train();
    assert!(list.remove(0).unwrap().is_training());
    assert_eq!(list.get_parameter("0.weight")?.id(), retained);
    assert!(list.remove(9).is_none() && list.insert(3, Identity).is_err());
    let mut dict = ModuleDict::new();
    dict.insert("a", Identity)?;
    dict.insert("b", Identity)?;
    assert!(dict.remove("a").is_some() && dict.remove("c").is_none());
    assert_eq!(dict.keys().collect::<Vec<_>>(), ["b"]);
    Ok(())
}

#[test]
fn exclusive_cpu_time_survives_non_lifo_guards_and_step_filtering() -> Result<()> {
    let session = Profiler::start(ProfilerOptions {
        profile_memory: false,
        ..Default::default()
    })?;
    let outer = record_function("outer");
    session.step()?;
    let inner = record_function("inner");
    drop(outer);
    let leaf = record_function("leaf");
    drop(leaf);
    let report = session.finish();
    drop(inner);
    let get = |name: &str| {
        report
            .events
            .iter()
            .find_map(|e| match e {
                TraceEvent::Scope(e) if e.name == name => Some(e),
                _ => None,
            })
            .unwrap()
    };
    assert_eq!(
        get("outer").self_duration_ns,
        get("inner").start_ns - get("outer").start_ns
    );
    assert_eq!(
        get("inner").self_duration_ns + get("leaf").duration_ns,
        get("inner").duration_ns
    );
    assert!(get("inner").unfinished);
    let options = TableOptions {
        step: Some(1),
        sort_by: CpuSort::Calls,
        row_limit: Some(1),
        group_by_shapes: true,
    };
    let rows = report.cpu_averages(options);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].name, "inner");
    assert!(report.table_with_options(options).contains("self us"));
    assert!(report.chrome_trace_json().contains("self_duration_ns"));
    assert!(
        profiler::profile(ProfilerOptions::default(), || Err::<(), _>(
            xiyiml::Error::InvalidArgument("test".into())
        ))
        .is_err()
    );
    assert!(!profiler::is_enabled());
    Ok(())
}

#[test]
fn adam_failure_keeps_all_candidates_and_shared_parameter_storage_atomic() -> Result<()> {
    let a = Tensor::parameter(vec![0.5, 0.6, 0.7, 0.8], [2, 2])?;
    let alias = a.transpose(0, 1)?.detach();
    alias.set_requires_grad(true)?;
    let mut optimizer = Adam::with_config(
        vec![a.clone(), alias.clone()],
        AdamConfig {
            amsgrad: true,
            ..Default::default()
        },
    )?;
    a.set_grad(vec![0.2; 4])?;
    alias.set_grad(vec![1e300; 4])?;
    let before = optimizer.state_dict();
    let version = a.version();
    assert!(optimizer.step().is_err());
    assert_eq!(before, optimizer.state_dict());
    assert_eq!(a.version(), version);
    alias.set_grad(vec![-0.2; 4])?;
    optimizer.step()?;
    // Both leaves read the original values. The later, transposed write wins.
    let state = optimizer.state_dict();
    assert_eq!(state.parameter_steps, [1, 1]);
    for (old, updated) in [0.5, 0.6, 0.7, 0.8].iter().zip(a.data()) {
        assert!((updated - old - 0.001 * 0.2 / (0.2 + 1e-8)).abs() < 1e-14);
    }
    alias.zero_grad();
    optimizer.step()?;
    assert_eq!(optimizer.state_dict().parameter_steps, [2, 1]);
    Ok(())
}
