use xiyiml::{DType, Result, Tensor, no_grad};

#[test]
fn linear_relu_uses_the_same_affine_rounding_and_differentiable_graph() -> Result<()> {
    use xiyiml::{
        nn::{LinearRelu, Module},
        random::Rng,
    };
    for dtype in [DType::F32, DType::F64] {
        let layer = LinearRelu::new(3, 4, true, &mut Rng::new(7))?;
        layer.to_dtype(dtype)?;
        layer.linear.weight.assign(&[
            16_777_216.,
            1.,
            0.,
            -1.,
            -2.,
            -3.,
            0.,
            0.,
            0.,
            1.,
            0.,
            1.,
        ])?;
        let b = layer.linear.bias.as_ref().unwrap();
        b.assign(&[-16_777_216., 0., -0., 0.5])?;
        let x = Tensor::new_with_dtype(vec![1.; 6], [3, 2], dtype)?.transpose(0, 1)?;
        x.set_requires_grad(true)?;
        let expected = layer.linear.forward(&x)?.relu()?;
        let infer = no_grad(|| layer.forward(&x))?;
        let bits = |t: &Tensor| t.data().into_iter().map(f64::to_bits).collect::<Vec<_>>();
        assert_eq!(bits(&infer), bits(&expected));
        assert!(!infer.requires_grad());
        let params = [x.clone(), layer.linear.weight.clone(), b.clone()];
        let trained = layer.forward(&x)?;
        let seed = trained.ones_like()?;
        let aa = trained.gradients(&params, Some(&seed), true)?;
        let bb = expected.gradients(&params, Some(&seed), true)?;
        for (a, b) in aa.iter().zip(&bb) {
            assert_eq!(bits(a), bits(b));
        }
        let second = |g: &Tensor| g.sum()?.gradients(std::slice::from_ref(&x), None, false);
        assert_eq!(bits(&second(&aa[1])?[0]), bits(&second(&bb[1])?[0]));
        b.assign(&[f64::NAN, 0., -0., f64::NEG_INFINITY])?;
        let special = no_grad(|| layer.forward(&x))?;
        assert_eq!(
            bits(&special),
            bits(&no_grad(|| layer.linear.forward(&x)?.relu())?)
        );
        let names: Vec<_> = layer
            .named_parameters()
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        assert_eq!(names, ["weight", "bias"]);
        let empty = Tensor::new_with_dtype(Vec::new(), [0, 3], dtype)?;
        for policy in [
            xiyiml::cpu::LinearPrecision::Float32,
            xiyiml::cpu::LinearPrecision::Float64,
        ] {
            xiyiml::cpu::with_linear_precision(policy, || -> Result<()> {
                let y = no_grad(|| layer.forward(&empty))?;
                assert_eq!(y.shape(), [0, 4]);
                assert_eq!(
                    bits(&y),
                    bits(&no_grad(|| layer.linear.forward(&empty)?.relu())?)
                );
                assert_eq!(
                    bits(&no_grad(|| layer.forward(&x))?),
                    bits(&no_grad(|| layer.linear.forward(&x)?.relu())?)
                );
                Ok(())
            })?;
        }
    }
    Ok(())
}

fn reference(x: f64) -> f64 {
    if x.is_nan() { x } else { x.max(0.0) }
}

#[test]
fn linear_relu_registers_the_existing_affine_parameters_in_sequential() -> Result<()> {
    use xiyiml::{
        nn::{Linear, LinearRelu, Module, Sequential},
        random::Rng,
    };
    let layer = Linear::new(3, 128, true, &mut Rng::new(61))?;
    let w = layer.weight.clone();
    let version = w.version();
    let x = Tensor::parameter(vec![1., -2., 3.], [1, 3])?;
    let expected = no_grad(|| layer.forward(&x)?.relu())?;
    let mut net = Sequential::new().add(LinearRelu::from(layer));
    net.eval();
    let features = no_grad(|| net.forward_intermediates(&x, &["0"]))?;
    assert_eq!(no_grad(|| net.forward(&x))?.data(), expected.data());
    assert_eq!(features["0"].data(), expected.data());
    assert_eq!(w.version(), version);
    assert_eq!(net.named_parameters()[0].1.id(), w.id());
    assert!(net.forward(&x)?.requires_grad());
    Ok(())
}

#[test]
fn typed_relu_matches_reference_for_all_half_bits_and_f32_boundaries() -> Result<()> {
    let bits = (0..=u16::MAX).collect::<Vec<_>>();
    for dtype in [DType::F16, DType::BF16] {
        let x = if dtype == DType::F16 {
            Tensor::from_f16_bits(bits.clone(), [256, 256])?
        } else {
            Tensor::from_bf16_bits(bits.clone(), [256, 256])?
        };
        let x = x.transpose(0, 1)?;
        let expected = Tensor::new_with_dtype(
            x.data().into_iter().map(reference).collect(),
            x.shape(),
            dtype,
        )?;
        let actual = no_grad(|| x.relu())?;
        if dtype == DType::F16 {
            assert_eq!(actual.data_f16_bits()?, expected.data_f16_bits()?);
        } else {
            assert_eq!(actual.data_bf16_bits()?, expected.data_bf16_bits()?);
        }
    }
    let x = Tensor::from_f32_bits(
        vec![
            0, 0x80000000, 1, 0x80000001, 0x7f800000, 0xff800000, 0x7fc04001, 0xff804001,
        ],
        [8],
    )?;
    let expected = Tensor::new_with_dtype(
        x.data().into_iter().map(reference).collect(),
        x.shape(),
        DType::F32,
    )?;
    assert_eq!(x.relu()?.data_f32_bits()?, expected.data_f32_bits()?);
    let x = Tensor::from_i64(vec![i64::MIN, -1, 0, 2, i64::MAX], [5])?;
    assert_eq!(x.relu()?.dtype(), DType::F64);
    assert_eq!(x.relu()?.data(), [0., 0., 0., 2., i64::MAX as f64]);
    assert_eq!(
        Tensor::from_bool(vec![true, false], [2])?.relu()?.data(),
        [1., 0.]
    );
    Ok(())
}

#[test]
fn relu_vjps_cover_offset_zero_stride_high_order_and_mutation() -> Result<()> {
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(vec![9., -2., 3., 0., 4.], [1, 5], dtype)?;
        x.set_requires_grad(true)?;
        let view = x.narrow(1, 1, 4)?.expand(&[2, 4])?.transpose(0, 1)?;
        let y = view.relu()?;
        let loss = y.square()?.sum()?;
        let g = loss
            .gradients(std::slice::from_ref(&x), None, true)?
            .remove(0);
        assert_eq!(g.data(), [0., 0., 12., 0., 16.]);
        let h = g
            .sum()?
            .gradients(std::slice::from_ref(&x), None, false)?
            .remove(0);
        assert_eq!(h.data(), [0., 0., 4., 0., 4.]);
        loss.backward()?;
        assert_eq!(x.grad().unwrap(), g.data());
        let y = x.relu()?;
        x.assign(&[1.; 5])?;
        assert!(y.sum()?.backward().is_err());
        assert!(!no_grad(|| x.relu())?.requires_grad());
        let empty = Tensor::full(&[0, 3], 1.0, dtype)?;
        empty.set_requires_grad(true)?;
        empty.relu()?.backward_with_grad(&[])?;
        assert_eq!(empty.grad(), Some(Vec::new()));
    }
    let x = Tensor::parameter(vec![f64::NAN, -1., -0., 2.], [4])?;
    x.relu()?
        .backward_with_grad(&[4., f64::INFINITY, 0., -2.])?;
    let g = x.grad().unwrap();
    assert_eq!(g[0], 0.0);
    assert!(g[1].is_nan());
    assert_eq!(g[2..], [0., -2.]);
    Ok(())
}
