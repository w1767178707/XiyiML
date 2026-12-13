use xiyiml::{
    Result, Tensor, func,
    nn::{self, Module},
    random::Rng,
    snn::{
        functional::*,
        layer::{SeqToAnn, TLastMultiStep, TLastSeqToAnn, WsConv2d, WsLinear},
    },
};

fn values(name: &str) -> Vec<f64> {
    include_str!("fixtures/snn_containers.tsv")
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name}\t")))
        .unwrap()
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect()
}
#[test]
fn ottt_vggws_matches_all_parameters_and_routed_gradients() -> Result<()> {
    use xiyiml::snn::models::{OtttVggConfig, OtttVggLayout, VggDepth};
    let mut cfg = OtttVggConfig::new(OtttVggLayout::Small, 3);
    cfg.width = 1;
    let net = cfg.build(&mut Rng::new(8))?;
    let x = Tensor::parameter(values("vgg.0"), [3, 1, 3, 8, 8])?;
    let mut all = vec![x.clone()];
    all.extend(net.parameters());
    for (i, t) in all.iter().enumerate().skip(1) {
        t.assign(&values(&format!("vgg.{i}")))?;
    }
    let (y, state) = net.multi_step_with_state(&x, None)?;
    check("vgg.y", y.data());
    assert_eq!(state.cells.len(), 8);
    y.sum()?.backward()?;
    for (i, t) in all.iter().enumerate() {
        check(&format!("vgg.{i}.grad"), t.grad().unwrap());
    }
    for depth in [VggDepth::V11, VggDepth::V13, VggDepth::V16, VggDepth::V19] {
        cfg.layout = OtttVggLayout::Vgg(depth);
        cfg.weight_standardization = false;
        cfg.hidden = Some(4);
        cfg.dropout = 0.2;
        let mut net = cfg.build(&mut Rng::new(19))?;
        let frame = Tensor::ones(&[1, 3, 32, 32])?;
        let (first, s) = net.single_step_with_state(&frame, None)?;
        let (_, next) = net.single_step_with_state(&frame, Some(&s))?;
        assert_eq!(first.output.shape(), [1, 3]);
        assert_eq!(s.cells.len(), s.dropout_masks.len());
        for (a, b) in s.dropout_masks.iter().zip(&next.dropout_masks) {
            assert_eq!(a.data(), b.data());
        }
        net.eval();
        assert!(
            net.single_step_with_state(&frame, None)?
                .1
                .dropout_masks
                .is_empty()
        );
    }
    Ok(())
}
fn check(key: &str, data: Vec<f64>) {
    let expect = values(key);
    assert_eq!(data.len(), expect.len());
    for (i, (a, b)) in data.into_iter().zip(expect).enumerate() {
        assert!(
            (a - b).abs() < 2e-10 * (1. + b.abs()),
            "{key}[{i}]: {a} != {b}"
        );
    }
}
#[test]
fn standardized_parameters_and_grouped_convolution_match_spikingjelly() -> Result<()> {
    let rng = &mut Rng::new(92);
    let linear = WsLinear::new(4, 3, true, true, 1e-4, rng)?;
    let fixed = WsLinear::new(3, 2, false, false, 1e-4, rng)?;
    let conv = SeqToAnn::new(WsConv2d::new(
        nn::Conv2dConfig {
            in_channels: 4,
            out_channels: 4,
            kernel_size: [2; 2],
            stride: [2; 2],
            groups: 2,
            ..Default::default()
        },
        true,
        1e-4,
        rng,
    )?);
    for (name, m, dims) in [
        ("linear", &linear as &dyn Module, vec![5, 2, 4]),
        ("conv", &conv, vec![2, 1, 4, 4, 4]),
        ("fixed", &fixed, vec![3, 3]),
    ] {
        let x = Tensor::parameter(values(&format!("{name}.x")), dims)?;
        let mut leaves = m.named_parameters();
        for (p, t) in &leaves {
            t.assign(&values(&format!("{name}.{p}")))?;
        }
        let y = m.forward(&x)?;
        check(&format!("{name}.y"), y.data());
        let seed = Tensor::new(
            (0..y.numel())
                .map(|i| i as f64 / (y.numel() - 1) as f64 - 0.4)
                .collect(),
            y.shape(),
        )?;
        y.mul(&seed)?.sum()?.backward()?;
        leaves.push(("x".into(), x));
        for (p, t) in leaves {
            check(&format!("{name}.{p}.grad"), t.grad().unwrap());
        }
    }
    let x = Tensor::ones(&[1, 4])?;
    let gain = Tensor::zeros(&[3, 1])?;
    let out = func::functional_call(&linear, &[("gain".into(), gain)].into(), &x, false)?;
    assert_eq!(out.data(), linear.module.bias.as_ref().unwrap().data());
    assert!(WsLinear::new(1, 2, false, true, 1e-4, rng).is_err());
    assert!(WsLinear::new(2, 2, false, true, f64::NAN, rng).is_err());
    Ok(())
}

#[test]
fn time_last_with_reduced_batch_and_long_backward() -> Result<()> {
    let frame = |t: &Tensor| t.mul(t)?.mean_dim(0, false);
    for key in ["t_last_multi_step_forward", "t_last_seq_to_ann_forward"] {
        let x = Tensor::parameter(values("last.x"), [2, 3, 31])?;
        let y = if key.starts_with("t_last_multi") {
            t_last_multi_step_forward(&x, frame)?
        } else {
            t_last_seq_to_ann_forward(&x, frame)?
        };
        assert_eq!(y.shape(), [3, 31]);
        check(key, y.data());
        y.sum()?.backward()?;
        check(&format!("{key}.grad"), x.grad().unwrap());
    }
    let x = Tensor::new(values("last.x"), [2, 3, 31])?;
    let a = TLastMultiStep::new(nn::Linear::new(3, 2, true, &mut Rng::new(1))?);
    let b = TLastSeqToAnn::new(nn::Linear::new(3, 2, true, &mut Rng::new(1))?);
    let y = a.forward(&x)?;
    assert_eq!(y.shape(), [2, 2, 31]);
    assert_eq!(y.data(), b.multi_step(&x)?.data());
    let first = x.movedim(&[-1], &[0])?;
    assert_eq!(
        y.movedim(&[-1], &[0])?.data(),
        multi_step_forward(&first, |f| a.single_step(f))?.data()
    );
    Ok(())
}

#[test]
fn tuple_io_and_chunk_carry_validate_axes() -> Result<()> {
    let x = Tensor::parameter(vec![2.; 30], [5, 3, 2])?;
    let ys = seq_to_ann_forward_many(&[x.clone(), x.scale(2.)?], |a| {
        Ok(vec![a[0].mul(&a[1])?, a[1].sum_dim(1, true)?])
    })?;
    assert_eq!(ys[1].shape(), [5, 3, 1]);
    ys[0].sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [8.; 30]);
    let mut counter = 0;
    let y = chunk_multi_step_forward(&x, 2, |s| {
        counter += 1;
        s.scale(counter as f64)
    })?;
    assert_eq!(y.data(), [vec![2.; 12], vec![4.; 12], vec![6.; 6]].concat());
    assert!(seq_to_ann_forward_many(&[x.clone(), x.transpose(0, 1)?], |_| unreachable!()).is_err());
    assert!(seq_to_ann_forward(&x, |t| t.sum()).is_err());
    assert!(multi_step_forward(&Tensor::scalar(1.), |_| unreachable!()).is_err());
    assert!(chunk_multi_step_forward(&x, 0, |_| unreachable!()).is_err());
    Ok(())
}

#[test]
fn switch_execution_layout_and_manage_stream_memories() -> Result<()> {
    use xiyiml::snn::{
        Neuron, NeuronConfig,
        layer::{StepMode, StepModeContainer, SynapseFilter},
    };
    let mut net = StepModeContainer::new(nn::Relu, true, StepMode::Single);
    let x = Tensor::new(values("last.x"), [2, 3, 31])?;
    let expected = net.forward(&x)?.data();
    for mode in [
        StepMode::TimeMajor,
        StepMode::BatchFirst,
        StepMode::TimeLast,
    ] {
        net.step_mode = mode;
        for stateful in [true, false] {
            net.stateful = stateful;
            assert_eq!(net.forward(&x)?.data(), expected);
        }
    }
    let cell = Neuron::lif(2., false, NeuronConfig::default())?;
    let synapse = SynapseFilter::new(2.)?;
    let memories: [&dyn TemporalMemory; 2] = [&cell, &synapse];
    let frame = Tensor::parameter(vec![0.25; 3], [1, 3])?;
    let _ = synapse.single_step(&cell.single_step(&frame)?)?;
    assert!(cell.voltage().unwrap().requires_grad() && synapse.state().unwrap().requires_grad());
    detach_net(&memories)?;
    assert!(!cell.voltage().unwrap().requires_grad() && !synapse.state().unwrap().requires_grad());
    reset_net(&memories);
    assert!(cell.voltage().is_none() && synapse.state().is_none());
    Ok(())
}

#[test]
fn inspect_gradients_plots_and_nested_streaming_modules() -> Result<()> {
    use xiyiml::snn::{
        Surrogate, check_manual_grad,
        layer::{PrintShapeModule, SynapseFilter},
        visualizing::{PlotOptions, plot_surrogate_function},
    };
    let s = Surrogate::Sigmoid { alpha: 4. };
    let check = check_manual_grad(|x| s.primitive(x), |x| s.spike(x))?;
    assert!(check.max_abs < 1e-13);
    assert!(check_manual_grad(|x| x.scale(1.), |x| s.spike(x))?.max_abs > 0.9);
    let svg = plot_surrogate_function(s, PlotOptions::default())?;
    assert_eq!(svg.as_str().matches("<polyline").count(), 3);
    let net = nn::Sequential::new().add(nn::Sequential::new().add(SynapseFilter::new(2.)?));
    let syn = net
        .get_as::<nn::Sequential>(0)
        .unwrap()
        .get_as::<SynapseFilter>(0)
        .unwrap();
    let cells = collect_reset_modules(&net);
    assert_eq!(cells.len(), 1);
    let x = Tensor::parameter(vec![2.; 4], [2, 2])?;
    let _ = syn.single_step(&x)?;
    assert!(syn.state().is_some());
    reset_collected_modules(&cells);
    assert!(syn.state().is_none());
    PrintShapeModule::default().forward(&x)?.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [1.; 4]);
    Ok(())
}
