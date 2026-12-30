use xiyiml::{
    DType, Result, Tensor,
    nn::{
        InterpolationMode::*, InterpolationOptions, Module, functional, interpolate,
        interpolate_antialias,
    },
};

fn values<T: std::str::FromStr>(data: &str) -> Vec<T> {
    data.split(',').map(|x| x.parse().ok().unwrap()).collect()
}

fn check(data: &[f64], expected: &str, case: usize) {
    let expected = values::<f64>(expected);
    assert_eq!(data.len(), expected.len());
    for (i, (&actual, reference)) in data.iter().zip(expected).enumerate() {
        assert!(
            (actual - reference).abs() < 2e-11,
            "case {case}, element {i}: {actual} vs {reference}"
        );
    }
}

#[test]
fn forward_and_adjoint_match_torch_cpu() -> Result<()> {
    for (i, line) in include_str!("fixtures/interpolation_cpu.tsv")
        .lines()
        .enumerate()
    {
        let cols = line.split('\t').collect::<Vec<_>>();
        let mode = match cols[0] {
            "area" => Area,
            "inter-area" => InterArea,
            "nearest" => Nearest,
            "nearest-exact" => NearestExact,
            "linear" => Linear,
            "bilinear" => Bilinear,
            "bicubic" => Bicubic,
            "trilinear" => Trilinear,
            "lanczos" => Lanczos,
            _ => unreachable!(),
        };
        let options = InterpolationOptions {
            mode,
            size: (cols[2] != "-").then(|| values(cols[2])),
            scale_factor: (cols[3] != "-").then(|| values(cols[3])),
            align_corners: (cols[4] != "None").then(|| cols[4] == "True"),
            recompute_scale_factor: cols[5] == "True",
            antialias: cols[6] == "True",
        };
        let mut shape = vec![1, 1];
        shape.extend(values::<usize>(cols[1]));
        let x = Tensor::parameter(
            (0..shape.iter().product::<usize>())
                .map(|i| (i as f64 * 0.37).sin())
                .collect(),
            shape,
        )?;
        let y = functional::interpolate_with_options(&x, &options)?;
        assert_eq!(y.shape()[2..], values::<usize>(cols[7]));
        check(&y.data(), cols[8], i + 1);
        let grad = (0..y.numel())
            .map(|i| (i as f64 * 0.71).cos())
            .collect::<Vec<_>>();
        y.backward_with_grad(&grad)?;
        check(&x.grad().unwrap(), cols[9], i + 1);
    }
    Ok(())
}

#[test]
fn module_recomputes_sizes_at_runtime_and_keeps_fractional_coordinates() -> Result<()> {
    let mut scaled = InterpolationOptions::scaled(Bilinear, [2.1]);
    for side in [3, 4] {
        let x = Tensor::new(
            (0..side * side).map(|i| i as f64).collect(),
            [1, 1, side, side],
        )?
        .to_dtype(DType::F32)?;
        scaled.recompute_scale_factor = false;
        let y = scaled.forward(&x)?;
        assert_eq!(y.shape(), [1, 1, side * 2, side * 2]);
        let fixed = InterpolationOptions::sized(Bilinear, [side * 2]).forward(&x)?;
        assert_ne!(y.data(), fixed.data());
        scaled.recompute_scale_factor = true;
        assert_eq!(scaled.forward(&x)?.data(), fixed.data());
    }
    Ok(())
}

#[test]
fn invalid_interpolation_arguments_are_rejected() -> Result<()> {
    let x = Tensor::zeros(&[1, 1, 4, 5])?;
    assert!(InterpolationOptions::default().forward(&x).is_err());
    let mut options = InterpolationOptions::sized(Bilinear, [3, 4]);
    options.recompute_scale_factor = true;
    assert!(options.forward(&x).is_err());
    options.scale_factor = Some(vec![0.5]);
    assert!(options.forward(&x).is_err());
    for factor in [0., -1., 0.01, f64::INFINITY, f64::NAN, f64::MAX] {
        assert!(
            InterpolationOptions::scaled(Nearest, [factor])
                .forward(&x)
                .is_err()
        );
    }
    for mode in [InterArea, Area, Nearest, NearestExact] {
        let mut options = InterpolationOptions::scaled(mode, [1.5]);
        options.align_corners = Some(false);
        assert!(options.forward(&x).is_err());
        assert!(interpolate_antialias(&x, [2, 3], mode, false).is_err());
    }
    assert!(interpolate(&x, &[2, 3], Lanczos, false).is_err());
    assert!(interpolate_antialias(&x, [2, 3], Lanczos, true).is_err());
    assert!(
        InterpolationOptions::scaled(Bilinear, [0.5; 3])
            .forward(&x)
            .is_err()
    );
    assert!(
        InterpolationOptions::scaled(InterArea, [0.5])
            .forward(&Tensor::zeros(&[1, 1, 3])?)
            .is_err()
    );
    Ok(())
}
