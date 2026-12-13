use xiyiml::{
    DType, Result, Tensor, amp,
    nn::{self, Module},
    random::Rng,
    snn::precision::*,
};

const FIXTURE: &str = include_str!("fixtures/snn_precision.tsv");

fn tensor(values: &[f64], shape: &[usize]) -> Result<Tensor> {
    let x = Tensor::new_with_dtype(values.to_vec(), shape, DType::F32)?;
    x.set_requires_grad(true)?;
    Ok(x)
}
fn parsed(s: &str) -> Vec<f64> {
    s.split(',').map(|v| v.parse().unwrap()).collect()
}
#[test]
fn explicit_module_conversion_validates_before_replacing() -> Result<()> {
    let mut rng = Rng::new(9);
    let mut fc = nn::Linear::new(2, 1, false, &mut rng)?;
    let parameter = tensor(&[1., 2.], &[1, 2])?;
    fc.weight = parameter.clone();
    let mut model = nn::Sequential::new()
        .add_named("proj", fc)?
        .add_named("other", nn::Linear::new(1, 1, true, &mut rng)?)?;
    let recipe = Recipe::default();
    assert!(convert_sequential(&mut model, &["proj", "missing"], recipe).is_err());
    assert!(model.get_as::<nn::Linear>(0).is_some());
    let report = convert_sequential(&mut model, &["proj"], recipe)?;
    assert_eq!(report.converted, ["proj"]);
    assert_eq!(report.unchanged, ["other"]);
    let op = model.get_as::<Float8Layer>(0).unwrap();
    op.forward(&tensor(&[1., 1.], &[1, 2])?)?.backward()?;
    assert_eq!(parameter.grad().unwrap(), [1., 1.]);
    assert_eq!(model.named_parameters()[0].0, "proj.weight");
    Ok(())
}
#[test]
fn block_scales_are_aligned_along_k() -> Result<()> {
    let mut values = vec![1.; 128];
    values[32..64].fill(2.);
    values[64..96].fill(-4.);
    let x = tensor(&values, &[2, 64])?;
    let packed = Float8Matrix::pack(&x, Float8::E4M3Fn, Scaling::BlockWise1x32)?;
    assert_eq!(packed.scales().len(), 4);
    assert_eq!(packed.unpack()?.data(), values);
    assert_eq!(
        packed.linear(&packed, None)?.data(),
        [160., -64., -64., 544.]
    );
    assert!(
        Float8Matrix::pack(&x.reshape(&[64, 2])?, Float8::E5M2, Scaling::BlockWise1x32).is_err()
    );
    Ok(())
}
fn check(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 2e-6 * (1. + b.abs()), "{a} != {b}");
    }
}
#[test]
fn all_finite_codes_and_rounding_boundaries_against_torch() -> Result<()> {
    for (format, row) in [Float8::E4M3Fn, Float8::E5M2]
        .into_iter()
        .zip(FIXTURE.lines().step_by(2))
    {
        let cols = row.split('\t').collect::<Vec<_>>();
        let v = parsed(cols[1]);
        let x = tensor(&v, &[1, v.len()])?;
        let q = Float8Matrix::pack(&x, format, Scaling::Fixed(1.))?;
        let bytes = cols[2]
            .as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| u8::from_str_radix(std::str::from_utf8(p).unwrap(), 16).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(q.bytes(), bytes);
        assert_eq!(
            Float8Matrix::pack(&q.unpack()?, format, Scaling::Fixed(1.))?.bytes(),
            bytes
        );
    }
    Ok(())
}
#[test]
fn rowwise_projection_and_ste_gradients_against_torch() -> Result<()> {
    for (format, row) in [Float8::E4M3Fn, Float8::E5M2]
        .into_iter()
        .zip(FIXTURE.lines().skip(1).step_by(2))
    {
        let c = row.split('\t').map(parsed).collect::<Vec<_>>();
        let x = tensor(&c[0], &[1, 3, 4])?;
        let w = tensor(&c[1], &[2, 4])?;
        let b = tensor(&c[2], &[2])?;
        let recipe = Recipe {
            format,
            ..Default::default()
        };
        let packed = Float8Matrix::pack(&x.reshape(&[3, 4])?, format, Scaling::RowWise)?;
        let weight = Float8Matrix::pack(&w, format, Scaling::RowWise)?;
        assert_eq!(packed.scales()[1], 1.);
        for (a, r) in [(&packed, &c[3]), (&weight, &c[4])] {
            assert_eq!(a.bytes(), r.iter().map(|&x| x as u8).collect::<Vec<_>>());
        }
        check(&packed.linear(&weight, Some(&b))?.data(), &c[5]);
        let y = PrecisionPolicy::Bf16.run(|| linear(&x, &w, Some(&b), recipe))?;
        assert_eq!(y.dtype(), DType::F32);
        assert_eq!(y.shape(), [1, 3, 2]);
        check(&y.data(), &c[5]);
        y.backward_with_grad(&[1., 2., 3., 4., 5., 6.])?;
        for (p, r) in [&x, &w, &b].into_iter().zip(&c[6..]) {
            check(&p.grad().unwrap(), r);
        }
        let inferred = xiyiml::no_grad(|| linear(&x, &w, Some(&b), recipe))?;
        assert_eq!(inferred.data(), y.data());
        assert!(!inferred.requires_grad());
    }
    Ok(())
}
#[test]
fn scoped_autocast_restores_nested_policies() -> Result<()> {
    let a = tensor(&[1., -0.5], &[1, 2])?;
    let b = a.transpose(0, 1)?;
    assert!(!amp::is_autocast_enabled());
    PrecisionPolicy::Fp16.run(|| {
        assert_eq!(a.matmul(&b)?.dtype(), DType::F16);
        assert_eq!(
            PrecisionPolicy::Bf16.run(|| a.matmul(&b))?.dtype(),
            DType::BF16
        );
        assert_eq!(
            PrecisionPolicy::default().run(|| a.matmul(&b))?.dtype(),
            DType::F32
        );
        assert_eq!(amp::autocast_dtype(), DType::F16);
        Ok(())
    })?;
    assert!(!amp::is_autocast_enabled());
    Ok(())
}
#[test]
fn pointwise_and_linear_keep_optimizer_parameters_and_layout() -> Result<()> {
    let mut rng = Rng::new(10);
    let mut conv = nn::ConvNd::new(nn::ConvNdConfig::new(2, 1, [1]), &mut rng)?;
    conv.weight = tensor(&[2., -1.], &[1, 2, 1])?;
    conv.bias = Some(tensor(&[1.], &[1])?);
    let mut fc = nn::Linear::new(2, 1, true, &mut rng)?;
    fc.weight = tensor(&[2., -1.], &[1, 2])?;
    fc.bias = Some(tensor(&[1.], &[1])?);
    let recipe = Recipe {
        activation: Scaling::Fixed(1.),
        weight: Scaling::Fixed(1.),
        ..Default::default()
    };
    let x = tensor(&[1., 2., 3., 4., 5., 6., 7., 8.], &[1, 2, 2, 2])?;
    let m = Float8Layer::pointwise_conv1d(&conv, recipe)?;
    let y = m.forward(&x)?;
    assert_eq!(y.shape(), [1, 2, 1, 2]);
    assert_eq!(y.data(), [0., 1., 4., 5.]);
    y.sum()?.backward()?;
    assert_eq!(conv.weight.grad().unwrap(), [14., 22.]);
    assert_eq!(conv.bias.unwrap().grad().unwrap(), [4.]);
    let f = Float8Layer::linear(&fc, recipe)?;
    assert_eq!(
        f.forward(&x.transpose(2, 3)?)?.transpose(2, 3)?.data(),
        y.data()
    );
    assert!(
        Float8Layer::pointwise_conv1d(
            &nn::ConvNd::new(nn::ConvNdConfig::new(2, 1, [3]), &mut rng)?,
            recipe
        )
        .is_err()
    );
    Ok(())
}
#[test]
fn saturation_zero_and_invalid_scaling() -> Result<()> {
    let x = tensor(&[0., 1000., -1000., 1.125], &[2, 2])?;
    let y = fake_quantize(&x, Float8::E4M3Fn, Scaling::Fixed(1.))?;
    assert_eq!(y.data(), [0., 448., -448., 1.125]);
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [1.; 4]);
    for bad in [0., -1., f32::NAN, f32::INFINITY] {
        assert!(Float8Matrix::pack(&x, Float8::E5M2, Scaling::Fixed(bad)).is_err());
    }
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(
            Float8Matrix::pack(&tensor(&[bad], &[1, 1])?, Float8::E5M2, Scaling::TensorWise)
                .is_err()
        );
    }
    assert!(
        Float8Matrix::pack(&x.to_dtype(DType::F64)?, Float8::E5M2, Scaling::TensorWise).is_err()
    );
    Ok(())
}
