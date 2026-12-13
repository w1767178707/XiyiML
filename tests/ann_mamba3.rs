use std::collections::HashMap;
use xiyiml::{
    DType, Result, Tensor, func,
    nn::{Mamba3, Mamba3Config, Mamba3State, Module, functional::*},
    no_grad,
    random::Rng,
};

fn mixer(mimo: bool, norm: bool) -> Result<Mamba3> {
    Mamba3::new(
        Mamba3Config {
            d_state: 8,
            headdim: 2,
            ngroups: 2,
            mimo_rank: mimo.then_some(2),
            outproj_norm: norm,
            rope_fraction: if norm { 0.5 } else { 1.0 },
            ..Mamba3Config::new(4)
        },
        &mut Rng::new(19),
    )
}
fn close(label: &str, x: &[f64], y: &[f64], tol: f64) {
    assert_eq!(x.len(), y.len());
    for (i, (a, b)) in x.iter().zip(y).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1. + b.abs()),
            "{label}[{i}]: {a} vs {b}"
        )
    }
}
fn states(s: &Mamba3State) -> [(&'static str, &Tensor); 4] {
    [
        ("angle", &s.angle),
        ("ssm", &s.ssm),
        ("key", &s.key),
        ("value", &s.value),
    ]
}

#[test]
fn siso_mimo_groups_rotations_norm_and_all_derivatives_match_cpu_reference() -> Result<()> {
    for (mimo, norm) in [(false, false), (true, true), (true, false), (false, true)] {
        let key = format!("{}{}.", mimo as u8, norm as u8);
        let data: HashMap<_, Vec<f64>> = include_str!("fixtures/mamba3.tsv")
            .lines()
            .filter_map(|row| row.strip_prefix(&key))
            .map(|row| {
                let (name, values) = row.split_once('\t').unwrap();
                (
                    name,
                    values.split(',').map(|s| s.parse().unwrap()).collect(),
                )
            })
            .collect();
        let m = mixer(mimo, norm)?;
        let x = Tensor::parameter(data["input"].clone(), [2, 7, 4])?;
        let init = m.initial_state(2)?;
        let mut parameters = m.named_parameters();
        parameters.extend(states(&init).map(|(k, v)| (k.to_string(), v.clone())));
        parameters.push(("input".into(), x.clone()));
        for (k, v) in &parameters {
            v.assign(&data[k.as_str()])?;
            v.set_requires_grad(true)?;
        }
        let (y, end) = m.forward_sequence(&x, Some(&init))?;
        let mut loss = y.square()?.sum()?;
        close("out", &y.data(), &data["end.y"], 1e-10);
        for (k, v) in states(&end) {
            close(k, &v.data(), &data[format!("end.{k}").as_str()], 1e-10);
            loss = loss.add(&v.square()?.sum()?)?;
        }
        loss.backward()?;
        for (k, v) in &parameters {
            close(
                k,
                &v.grad().unwrap(),
                &data[format!("grad.{k}").as_str()],
                1e-9,
            );
        }
    }
    Ok(())
}

#[test]
fn steps_chunks_packing_and_functional_parameters() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let m = mixer(true, true)?;
        m.to_dtype(dtype)?;
        let x = Tensor::new_with_dtype(
            (0..72).map(|i| (i % 13) as f64 / 7. - 1.).collect(),
            [2, 9, 4],
            dtype,
        )?;
        x.set_requires_grad(true)?;
        let (y, end) = m.forward_sequence(&x, None)?;
        let mut ys = Vec::new();
        let mut s = None;
        for xt in x.unbind(1)? {
            let (yt, next) = m.step(&xt, s.as_ref())?;
            ys.push(yt);
            s = Some(next);
        }
        let online = Tensor::stack(&ys, 1)?;
        let tol = if dtype == DType::F64 { 1e-10 } else { 3e-5 };
        close("step", &y.data(), &online.data(), tol);
        for ((name, left), (_, right)) in states(&end).into_iter().zip(states(&s.unwrap())) {
            close(name, &left.data(), &right.data(), tol)
        }
        let (first, state) = m.forward_sequence(&x.narrow(1, 0, 5)?, None)?;
        let (second, _) = m.forward_sequence(&x.narrow(1, 5, 4)?, Some(&state))?;
        assert!(!state.detach().ssm.requires_grad());
        let joined = Tensor::concat(&[first, second], 1)?;
        close("joined", &y.data(), &joined.data(), tol);
        let mut args = m.parameters();
        args.push(x.clone());
        let grad = |v: &Tensor| v.square()?.sum()?.gradients(&args, None, false);
        for (a, b) in grad(&y)?.iter().zip(grad(&joined)?) {
            close("chunk gradient", &a.data(), &b.data(), tol);
        }
        let flat = x.reshape(&[18, 4])?;
        let (packed, cache) = m.forward_packed(&flat, &[0, 9, 18])?;
        assert_eq!(cache.len(), 2);
        close("packed", &packed.data(), &y.data(), tol);
        let (uneven, _) = m.forward_packed(&flat, &[0, 4, 18])?;
        let second = m.forward(&flat.narrow(0, 4, 14)?.unsqueeze(0)?)?;
        close(
            "boundary",
            &uneven.narrow(0, 4, 14)?.data(),
            &second.data(),
            tol,
        );
        let mut params = m.try_state_dict()?;
        params.insert("out_proj.weight".into(), Tensor::full(&[4, 8], 0., dtype)?);
        let zero = func::functional_call(&m, &params, &x, true)?;
        assert!(zero.data().iter().all(|&v| v == 0.));
        close(
            "original",
            &y.data(),
            &no_grad(|| m.forward(&x))?.data(),
            tol,
        );
    }
    Ok(())
}

#[test]
fn custom_stack_trains_and_reloads_safetensors() -> Result<()> {
    use xiyiml::{
        nn::{Linear, ModuleExt, Residual, Sequential},
        optim::{Adam, Optimizer},
    };
    let stack = |seed| -> Result<Sequential> {
        let mut rng = Rng::new(seed);
        Ok(Sequential::new()
            .add(Residual {
                branch: Mamba3::new(Mamba3Config::new(6), &mut rng)?,
            })
            .add(mixer_for_stack(&mut rng)?)
            .add(Linear::new(6, 2, true, &mut rng)?))
    };
    fn mixer_for_stack(rng: &mut Rng) -> Result<Mamba3> {
        Mamba3::new(
            Mamba3Config {
                d_state: 8,
                mimo_rank: Some(2),
                ..Mamba3Config::new(6)
            },
            rng,
        )
    }
    let net = stack(1)?;
    let mut opt = Adam::new(net.trainable_parameters()?, 0.002)?;
    let x = Tensor::new((0..48).map(|v| v as f64 / 23. - 1.).collect(), [2, 4, 6])?;
    let before = net.forward(&x)?;
    before.square()?.mean()?.backward()?;
    assert!(net.parameters().iter().all(|v| v.grad().is_some()));
    opt.step()?;
    let after = no_grad(|| net.forward(&x))?;
    assert_ne!(after.data(), before.data());
    let mut other = stack(2)?;
    let path = std::env::temp_dir().join(format!("xiyi-mamba3-{}.safetensors", std::process::id()));
    net.save_weights(&path)?;
    let loaded = other.load_for_inference(&path);
    std::fs::remove_file(path)?;
    loaded?;
    assert_eq!(after.data(), no_grad(|| other.forward(&x))?.data());
    Ok(())
}

#[test]
fn higher_order_scan_is_differentiable_across_steps() -> Result<()> {
    let x = Tensor::parameter(vec![0.45, -0.2, 0.9], [1, 3, 1, 1, 1])?;
    let c = Tensor::new(
        vec![0.8, 0.1, 0.3, 0.6, 0.7, 0.1, 0.4, 0.2, 0.8],
        [1, 3, 1, 3],
    )?;
    let s = Tensor::zeros(&[1, 1, 1, 1])?;
    let gradient = |a: &Tensor, graph: bool| -> Result<Tensor> {
        let (y, last) = mamba3_scan(a, a, a, &c, &s, &s)?;
        let loss = y.square()?.sum()?.add(&last.sum()?)?;
        Ok(loss
            .gradients(std::slice::from_ref(a), None, graph)?
            .remove(0))
    };
    let g = gradient(&x, true)?;
    close("VJP", &g.data(), &gradient(&x, false)?.data(), 1e-11);
    let hv = g
        .sum()?
        .gradients(std::slice::from_ref(&x), None, false)?
        .remove(0);
    let expected = gradient(&x.add_scalar(1e-5)?, false)?
        .sub(&gradient(&x.add_scalar(-1e-5)?, false)?)?
        .scale(5e4)?;
    close("HVP", &hv.data(), &expected.data(), 1e-7);
    Ok(())
}

#[test]
fn validation_and_decay_are_well_behaved() -> Result<()> {
    for bad in [
        Mamba3Config::new(0),
        Mamba3Config::new(usize::MAX),
        Mamba3Config {
            mimo_rank: Some(0),
            ..Mamba3Config::new(64)
        },
        Mamba3Config {
            dt_max: f64::NAN,
            ..Mamba3Config::new(64)
        },
        Mamba3Config {
            ngroups: 3,
            ..Mamba3Config::new(64)
        },
    ] {
        assert!(Mamba3::new(bad, &mut Rng::new(1)).is_err())
    }
    let m = mixer(false, false)?;
    let x = Tensor::zeros(&[2, 4])?;
    assert!(m.forward_packed(&x, &[0, 0, 2]).is_err());
    assert!(m.forward_packed(&x, &[1, 2]).is_err());
    assert!(m.step(&x, Some(&m.initial_state(3)?)).is_err());
    assert!(m.forward(&x).is_err());
    let a = Tensor::parameter(vec![-3., 0., 3.], [3])?;
    let y = heavy_tail_activation(&a)?;
    assert_eq!(y.data(), [0.25, 1., 4.]);
    y.sum()?.backward()?;
    assert_eq!(a.grad().unwrap(), [0.0625, 1., 1.]);
    Ok(())
}
