use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor,
    amp::{self, AutocastConfig},
    autograd, checkpoint, loss,
    nn::{
        ConfiguredConv, ConfiguredConv1d, ConfiguredConv2d, ConfiguredConvOptions, ConvPadding,
        ConvPaddingMode, Module, functional as f,
    },
    optim::{Adam, Optimizer},
    random::Rng,
};

fn refs() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/configured_conv_cpu.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|s| {
            let (name, data) = s.split_once('|').unwrap();
            (
                name,
                data.split(',')
                    .filter(|s| !s.is_empty())
                    .map(|v| v.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn parameter(data: Vec<f64>, shape: Vec<usize>, dtype: DType) -> Result<Tensor> {
    let value = Tensor::new_with_dtype(data, shape, dtype)?;
    value.set_requires_grad(true)?;
    Ok(value)
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1.0 + b.abs()),
            "{i}: {a} != {b}, tolerance {tol}"
        );
    }
}
fn options<const D: usize>(case: &str) -> ConfiguredConvOptions<D> {
    let mut options = ConfiguredConvOptions {
        groups: 2,
        ..Default::default()
    };
    options.padding = match case {
        "same_zero" | "same_reflect" => ConvPadding::Same,
        "valid" => ConvPadding::Valid,
        "sym_replicate" => ConvPadding::Symmetric([2; D]),
        "sym_circular" => ConvPadding::Symmetric([1; D]),
        _ => ConvPadding::Explicit(std::array::from_fn(|i| [[1, 0], [0, 2], [2, 1]][i])),
    };
    options.padding_mode = match case {
        "same_reflect" => ConvPaddingMode::Reflect,
        "sym_replicate" => ConvPaddingMode::Replicate,
        "sym_circular" | "explicit" => ConvPaddingMode::Circular,
        _ => ConvPaddingMode::Zeros,
    };
    if case.starts_with("sym_") {
        options.stride = [2; D];
    }
    if case == "valid" {
        options.dilation = [2; D];
    }
    if case == "same_zero" && D > 1 {
        options.dilation[0] = 2;
    }
    options
}
fn native_cases<const D: usize>(
    call: impl Fn(&Tensor, &Tensor, Option<&Tensor>, ConfiguredConvOptions<D>) -> Result<Tensor>,
) -> Result<()> {
    let values = refs();
    for dtype in [DType::F64, DType::F32] {
        for case in [
            "same_zero",
            "same_reflect",
            "sym_replicate",
            "sym_circular",
            "valid",
            "explicit",
        ] {
            let name = format!(
                "d{D}.{case}.{}",
                if dtype == DType::F64 { "f64" } else { "f32" }
            );
            let mut xs = vec![1, 4];
            xs.extend_from_slice(&[4, 5, 4][..D]);
            let mut ws = vec![4, 2];
            ws.extend([if case == "sym_replicate" { 3 } else { 2 }; D]);
            let x = parameter(values[format!("{name}.x").as_str()].clone(), xs, dtype)?;
            let w = parameter(values[format!("{name}.w").as_str()].clone(), ws, dtype)?;
            let b = parameter(values[format!("{name}.b").as_str()].clone(), vec![4], dtype)?;
            let out = call(&x, &w, Some(&b), options(case))?;
            assert_eq!(
                out.shape(),
                values[format!("{name}.shape").as_str()]
                    .iter()
                    .map(|&v| v as usize)
                    .collect::<Vec<_>>()
            );
            let tolerance = if dtype == DType::F64 { 3e-9 } else { 3e-4 };
            close(
                &out.data(),
                &values[format!("{name}.out").as_str()],
                tolerance,
            );
            let args = vec![x.clone(), w.clone(), b.clone()];
            let grads = out.tanh()?.square()?.sum()?.gradients(&args, None, true)?;
            let mut dot = Tensor::full(&[], 0.0, dtype)?;
            for (i, g) in grads.iter().enumerate() {
                close(
                    &g.data(),
                    &values[format!("{name}.g{i}").as_str()],
                    tolerance,
                );
                let v = Tensor::new_with_dtype(
                    (0..g.numel())
                        .map(|j| 0.1 + (j % 17) as f64 * 0.03)
                        .collect(),
                    g.shape(),
                    dtype,
                )?;
                dot = dot.add(&g.mul(&v)?.sum()?)?;
            }
            for (i, h) in dot.gradients(&args, None, false)?.iter().enumerate() {
                close(
                    &h.data(),
                    &values[format!("{name}.h{i}").as_str()],
                    tolerance * 2.0,
                );
            }
            let unbatched = call(&x.squeeze(Some(0))?, &w, Some(&b), options(case))?;
            assert_eq!(unbatched.shape(), out.shape()[1..]);
            close(&unbatched.data(), &out.data(), 0.0);
        }
    }
    Ok(())
}
#[test]
fn native_1d_padding_policies_and_joint_hvp() -> Result<()> {
    native_cases(f::conv1d_configured)
}
#[test]
fn native_2d_padding_policies_and_joint_hvp() -> Result<()> {
    native_cases(f::conv2d_configured)
}
#[test]
fn native_3d_padding_policies_and_joint_hvp() -> Result<()> {
    native_cases(f::conv3d_configured)
}

#[test]
fn boundary_rules_preserve_one_wrap_and_large_replication_gradients() -> Result<()> {
    let x = Tensor::parameter(vec![1.0, 2.0, 3.0], vec![1, 1, 3])?;
    let w = Tensor::new(vec![1.0], vec![1, 1, 1])?;
    for (mode, padding, expected, gradient) in [
        (
            ConvPaddingMode::Circular,
            3,
            vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
            vec![3.0; 3],
        ),
        (
            ConvPaddingMode::Reflect,
            2,
            vec![3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0],
            vec![2.0, 3.0, 2.0],
        ),
        (
            ConvPaddingMode::Replicate,
            5,
            vec![
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0,
            ],
            vec![6.0, 1.0, 6.0],
        ),
    ] {
        let options = ConfiguredConvOptions {
            padding: ConvPadding::Symmetric([padding]),
            padding_mode: mode,
            ..Default::default()
        };
        let out = f::conv1d_configured(&x, &w, None, options)?;
        close(&out.data(), &expected, 0.0);
        close(
            &out.sum()?
                .gradients(std::slice::from_ref(&x), None, false)?
                .remove(0)
                .data(),
            &gradient,
            0.0,
        );
    }
    for (mode, padding) in [
        (ConvPaddingMode::Reflect, 3),
        (ConvPaddingMode::Circular, 4),
    ] {
        assert!(
            f::conv1d_configured(
                &x,
                &w,
                None,
                ConfiguredConvOptions {
                    padding: ConvPadding::Symmetric([padding]),
                    padding_mode: mode,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn invalid_configuration_preserves_rng_parameter_values_and_versions() -> Result<()> {
    let mut rng = Rng::new(7);
    let state = rng.state_dict();
    let options = ConfiguredConvOptions {
        padding: ConvPadding::Same,
        stride: [2, 1],
        ..Default::default()
    };
    assert!(ConfiguredConv2d::new(2, 3, [2, 2], options, true, &mut rng).is_err());
    assert_eq!(rng.state_dict(), state);
    let x = Tensor::parameter(vec![0.2; 24], vec![1, 2, 3, 4])?;
    let w = Tensor::parameter(vec![0.1; 24], vec![3, 2, 2, 2])?;
    let before = (x.version(), w.version(), x.data(), w.data());
    for options in [
        options,
        ConfiguredConvOptions {
            groups: 0,
            ..Default::default()
        },
        ConfiguredConvOptions {
            padding: ConvPadding::Explicit([[usize::MAX, 0], [0, 0]]),
            ..Default::default()
        },
        ConfiguredConvOptions {
            padding: ConvPadding::Same,
            padding_mode: ConvPaddingMode::Reflect,
            dilation: [99, 99],
            ..Default::default()
        },
    ] {
        assert!(f::conv2d_configured(&x, &w, None, options).is_err());
    }
    assert_eq!((x.version(), w.version(), x.data(), w.data()), before);
    assert!(
        ConfiguredConv::<0>::from_parameters(
            Tensor::parameter(vec![1.0], vec![1, 1])?,
            None,
            ConfiguredConvOptions::default()
        )
        .is_err()
    );
    assert!(ConfiguredConv2d::from_parameters(w.scale(0.9)?, None, Default::default()).is_err());
    Ok(())
}

#[test]
fn noncontiguous_inputs_and_differentiable_inner_update_preserve_outer_graph() -> Result<()> {
    let x = Tensor::parameter(
        (0..18).map(|i| i as f64 * 0.03 - 0.2).collect(),
        vec![1, 2, 3, 3],
    )?;
    let w = Tensor::parameter(
        vec![0.2, -0.1, 0.3, 0.4, -0.2, 0.1, 0.15, -0.25],
        vec![1, 2, 2, 2],
    )?;
    let options = ConfiguredConvOptions {
        padding: ConvPadding::Same,
        padding_mode: ConvPaddingMode::Reflect,
        ..Default::default()
    };
    let strided = x.transpose(2, 3)?.contiguous().transpose(2, 3)?;
    assert!(!strided.is_contiguous());
    close(
        &f::conv2d_configured(&strided, &w, None, options)?.data(),
        &f::conv2d_configured(&x, &w, None, options)?.data(),
        0.0,
    );
    let evaluate = || -> Result<Tensor> {
        let inner = f::conv2d_configured(&x, &w, None, options)?
            .tanh()?
            .square()?
            .mean()?;
        let gradient = inner
            .gradients(std::slice::from_ref(&w), None, true)?
            .remove(0);
        let updated = w.sub(&gradient.scale(0.1)?)?;
        f::conv2d_configured(&strided, &updated, None, options)?
            .square()?
            .mean()
    };
    let report = autograd::gradcheck(evaluate, std::slice::from_ref(&w), Default::default())?;
    assert!(report.passed(), "{report:?}");
    Ok(())
}

#[test]
fn empty_batch_and_oversized_geometry_return_without_invalid_address_work() -> Result<()> {
    let x = Tensor::new(vec![], vec![0, 2, 6, 7])?;
    let w = Tensor::parameter(vec![0.1; 24], vec![3, 2, 2, 2])?;
    let options = ConfiguredConvOptions {
        padding: ConvPadding::Same,
        padding_mode: ConvPaddingMode::Reflect,
        ..Default::default()
    };
    let out = f::conv2d_configured(&x, &w, None, options)?;
    assert_eq!(out.shape(), vec![0, 3, 6, 7]);
    close(
        &out.sum()?
            .gradients(std::slice::from_ref(&w), None, false)?
            .remove(0)
            .data(),
        &[0.0; 24],
        0.0,
    );
    let huge = Tensor::new(vec![], vec![0, 2, usize::MAX, 2])?;
    assert!(f::conv2d_configured(&huge, &w, None, options).is_err());
    Ok(())
}

#[test]
fn registered_parameters_keep_identity_modes_and_next_checkpoint_update() -> Result<()> {
    let options = ConfiguredConvOptions {
        padding: ConvPadding::Same,
        padding_mode: ConvPaddingMode::Circular,
        ..Default::default()
    };
    let mut model = ConfiguredConv1d::new(1, 2, [3], options, true, &mut Rng::new(11))?;
    let original_id = model.weight.id();
    model.to_dtype(DType::F32)?;
    assert_eq!(model.weight.id(), original_id);
    model.eval();
    assert!(!model.is_training());
    let state = model.named_mode_states();
    model.train();
    model.load_mode_states(&state)?;
    assert!(!model.is_training());
    let x = Tensor::new_with_dtype(
        (0..10).map(|i| i as f64 * 0.13 - 0.4).collect(),
        vec![2, 1, 5],
        DType::F32,
    )?;
    let target = Tensor::full(&[2, 2, 5], 0.25, DType::F32)?;
    let mut optimizer = Adam::new(model.parameters(), 0.03)?;
    let initial = loss::mse(&model.forward(&x)?, &target)?.item()?;
    for _ in 0..16 {
        optimizer.zero_grad();
        loss::mse(&model.forward(&x)?, &target)?.backward()?;
        optimizer.step()?;
    }
    assert!(loss::mse(&model.forward(&x)?, &target)?.item()? < initial);
    let path = std::env::temp_dir().join(format!(
        "configured-conv-checkpoint-{}.nfg",
        std::process::id()
    ));
    let result = (|| -> Result<()> {
        checkpoint::save_training_checkpoint(&path, &model, &optimizer)?;
        let resumed = ConfiguredConv1d::new(1, 2, [3], options, true, &mut Rng::new(81))?;
        resumed.to_dtype(DType::F32)?;
        let mut resumed_optimizer = Adam::new(resumed.parameters(), 0.03)?;
        checkpoint::load_training_checkpoint(&path, &resumed, &mut resumed_optimizer)?;
        for (model, optimizer) in [(&model, &mut optimizer), (&resumed, &mut resumed_optimizer)] {
            optimizer.zero_grad();
            loss::mse(&model.forward(&x)?, &target)?.backward()?;
            optimizer.step()?;
        }
        assert_eq!(model.weight.data(), resumed.weight.data());
        assert_eq!(optimizer.state_dict(), resumed_optimizer.state_dict());
        Ok(())
    })();
    let _ = std::fs::remove_file(path);
    result
}

#[test]
fn registered_frozen_parameters_remain_frozen_and_bias_dtype_is_checked() -> Result<()> {
    let weight = Tensor::new(vec![0.2; 4], vec![1, 1, 2, 2])?;
    let id = weight.id();
    let model = ConfiguredConv2d::from_parameters(weight.clone(), None, Default::default())?;
    assert_eq!(model.weight.id(), id);
    assert!(!model.weight.requires_grad());
    let bias = Tensor::full(&[1], 0.1, DType::F32)?;
    assert!(ConfiguredConv2d::from_parameters(weight, Some(bias), Default::default()).is_err());
    Ok(())
}

#[test]
fn amp_composition_uses_low_precision_kernel_with_f32_parameter_gradients() -> Result<()> {
    let values = refs();
    let options = ConfiguredConvOptions {
        padding: ConvPadding::Same,
        padding_mode: ConvPaddingMode::Reflect,
        ..Default::default()
    };
    let x = parameter(
        (0..24).map(|i| i as f64 * 0.02 - 0.2).collect(),
        vec![1, 2, 3, 4],
        DType::F32,
    )?;
    let w = parameter(
        (0..16).map(|i| i as f64 * 0.01 - 0.1).collect(),
        vec![2, 2, 2, 2],
        DType::F32,
    )?;
    for (dtype, name, tolerance) in [(DType::BF16, "bf16", 4e-4), (DType::F16, "f16", 3e-5)] {
        x.zero_grad();
        w.zero_grad();
        let out = amp::autocast(
            AutocastConfig {
                enabled: true,
                dtype,
            },
            || f::conv2d_configured(&x, &w, None, options),
        )?;
        assert_eq!(out.dtype(), dtype);
        close(
            &out.data(),
            &values[format!("amp.{name}.out").as_str()],
            tolerance,
        );
        out.to_dtype(DType::F32)?.square()?.sum()?.backward()?;
        close(
            &x.grad().unwrap(),
            &values[format!("amp.{name}.g0").as_str()],
            tolerance,
        );
        close(
            &w.grad().unwrap(),
            &values[format!("amp.{name}.g1").as_str()],
            tolerance,
        );
        assert_eq!(w.dtype(), DType::F32);
        assert_eq!(x.dtype(), DType::F32);
    }
    Ok(())
}
