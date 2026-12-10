use xiyiml::{
    DType, Result, Tensor, checkpoint,
    nn::{Module, ModuleDict, ParameterDict, ParameterList},
    optim::{Adam, Optimizer},
};

#[test]
fn custom_parameter_registration_trains_and_preserves_tied_identity() -> Result<()> {
    let weight = Tensor::parameter(vec![0.2, -0.3], vec![2])?;
    let bias = Tensor::parameter(vec![0.1], vec![])?;
    let list = ParameterList::from_parameters([weight.clone(), weight.clone()])?;
    let mut dict = ParameterDict::from_parameters([("bias", bias.clone())])?;
    dict.insert("alias", weight.clone())?;
    assert_eq!(list.get(1).unwrap().id(), weight.id());
    assert_eq!(dict.get("alias").unwrap().id(), weight.id());
    let mut model = ModuleDict::new();
    model.insert("weights", list)?;
    model.insert("extras", dict)?;
    let mut optimizer = Adam::new(model.parameters(), 0.02)?;
    let input = Tensor::new(vec![1., 2.], vec![2])?;
    let loss = input.mul(&weight)?.sum()?.add(&bias)?.powf(2.)?;
    loss.backward()?;
    optimizer.step()?;
    assert_ne!(weight.data(), vec![0.2, -0.3]);
    assert_eq!(
        model.state_dict()["weights.0"].data(),
        model.state_dict()["extras.alias"].data()
    );
    assert_eq!(optimizer.state_dict().parameter_shapes.len(), 2);
    Ok(())
}

#[test]
fn checkpoint_schema_tied_values_and_dtype_are_transactional() -> Result<()> {
    let parameter = Tensor::parameter(vec![1., -2.], vec![2])?;
    let model = ParameterDict::from_parameters([
        ("left", parameter.clone()),
        ("right", parameter.clone()),
    ])?;
    let mut state = model
        .state_dict()
        .into_iter()
        .map(|(n, v)| (n, v.copy()))
        .collect::<std::collections::BTreeMap<_, _>>();
    state.get("left").unwrap().assign(&[3., 4.])?;
    assert!(model.load_state_dict(&state).is_err());
    assert_eq!(parameter.data(), vec![1., -2.]);
    state.get("right").unwrap().assign(&[3., 4.])?;
    model.load_state_dict(&state)?;
    assert_eq!(parameter.data(), vec![3., 4.]);
    let bytes = checkpoint::encode_named_tensors(&model.named_parameters())?;
    let decoded = checkpoint::decode_named_tensors(&bytes)?;
    assert_eq!(decoded.len(), 2);
    model.to_dtype(DType::BF16)?;
    assert_eq!(parameter.dtype(), DType::BF16);
    assert_eq!(model.get("right").unwrap().dtype(), DType::BF16);
    state.remove("right");
    assert!(model.load_state_dict(&state).is_err());
    Ok(())
}

#[test]
fn invalid_bulk_changes_do_not_change_registration_or_grad_tracking() -> Result<()> {
    let p = Tensor::parameter(vec![1.], vec![1])?;
    let frozen = Tensor::new(vec![2.], vec![1])?;
    let graph = p.scale(2.)?;
    let mut list = ParameterList::from_parameters([p.clone(), frozen.clone()])?;
    assert!(!list.get(1).unwrap().requires_grad());
    assert!(list.extend([p.clone(), graph.clone()]).is_err());
    assert_eq!(list.len(), 2);
    assert!(list.set(9, p.clone()).is_err());
    assert!(list.push(Tensor::from_i64(vec![1], vec![1])?).is_err());
    assert!(list.set(0, graph).is_err());
    assert_eq!(list.get(0).unwrap().id(), p.id());
    let mut dict = ParameterDict::from_parameters([("keep", p.clone())])?;
    for name in ["", "nested.bad", "null\0name"] {
        assert!(
            dict.update([("valid", p.clone()), (name, frozen.clone())])
                .is_err()
        );
        assert_eq!(dict.len(), 1);
    }
    assert!(!frozen.requires_grad());
    Ok(())
}

#[test]
fn ordered_replacement_and_modes_work_inside_module_containers() -> Result<()> {
    let a = Tensor::parameter(vec![1.], vec![])?;
    let b = Tensor::parameter(vec![2.], vec![])?;
    let mut dict = ParameterDict::from_parameters([("z", a.clone()), ("a", b.clone())])?;
    assert_eq!(dict.insert("z", b.clone())?.unwrap().id(), a.id());
    assert_eq!(
        dict.iter().map(|(n, _)| n).collect::<Vec<_>>(),
        vec!["z", "a"]
    );
    assert_eq!(dict.remove("z").unwrap().id(), b.id());
    dict.insert("z", a.clone())?;
    assert_eq!(
        dict.iter().map(|(n, _)| n).collect::<Vec<_>>(),
        vec!["a", "z"]
    );
    let mut modules = ModuleDict::new();
    modules.insert("parameters", dict)?;
    modules.insert("empty", ParameterList::default())?;
    assert!(modules.named_mode_states().iter().all(|(_, m)| *m));
    modules.eval();
    let modes = modules.named_mode_states();
    assert!(modes.iter().all(|(_, m)| !*m));
    modules.train();
    modules.load_mode_states(&modes)?;
    assert!(modules.named_mode_states().iter().all(|(_, m)| !*m));
    assert!(modules.get("parameters").unwrap().forward(&a).is_err());
    Ok(())
}

#[test]
fn empty_assignment_is_not_an_overlapping_write_in_any_storage_dtype() -> Result<()> {
    for dtype in [
        DType::F16,
        DType::BF16,
        DType::F32,
        DType::F64,
        DType::I64,
        DType::Bool,
    ] {
        let value = Tensor::new_with_dtype(vec![], vec![4, 0], dtype)?;
        let source = Tensor::new_with_dtype(vec![], vec![4, 0], dtype)?;
        value.assign(&[])?;
        value.assign_tensor(&source)?;
        assert!(value.data().is_empty());
    }
    let repeated = Tensor::new(vec![1.], vec![1])?.expand(&[4])?;
    assert!(repeated.assign(&[1.; 4]).is_err());
    Ok(())
}
