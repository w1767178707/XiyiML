use xiyiml::{DType, Result, Tensor, nn::functional as f, no_grad, random::Rng};

const VALUES: [f64; 10] = [-80., -2., -1., -0.25, -0., 0., 0.25, 1., 2., f64::NAN];
const SEED: [f64; 10] = [2., -1., 0.5, -2., 1., 2., -1., 0.5, 1., 1.];

fn compare(actual: &[f64], expected: &str, tolerance: f64, name: &str) {
    let expected: Vec<f64> = expected.split(',').map(|x| x.parse().unwrap()).collect();
    assert_eq!(actual.len(), expected.len());
    for (index, (&got, want)) in actual.iter().zip(expected).enumerate() {
        let equal = if want.is_nan() {
            got.is_nan()
        } else if want == 0. {
            got == 0.
        } else {
            (got - want).abs() <= tolerance * want.abs()
        };
        assert!(equal, "{name}[{index}] got {got} expected {want}");
    }
}

#[test]
fn six_public_activations_match_pytorch_cpu_forward_and_vjp() -> Result<()> {
    let fixture = include_str!("fixtures/inplace_activations_cpu.txt");
    let mut count = 0;
    for line in fixture.lines().filter(|line| !line.starts_with('#')) {
        let cols: Vec<_> = line.split('|').collect();
        let (dtype, tolerance) = match cols[0] {
            "torch.float64" => (DType::F64, 2e-15),
            "torch.float32" => (DType::F32, 2e-7),
            "torch.float16" => (DType::F16, 1e-3),
            "torch.bfloat16" => (DType::BF16, 8e-3),
            _ => unreachable!(),
        };
        let leaf = Tensor::new_with_dtype(VALUES.to_vec(), [VALUES.len()], dtype)?;
        leaf.set_requires_grad(true)?;
        let mut x = leaf.copy();
        let (id, storage, version) = (x.id(), x.storage_id(), x.version());
        let mut rng = Rng::new(1);
        match cols[1] {
            "relu" => f::relu_(&mut x)?,
            "threshold" => f::threshold_(&mut x, 0.25, 2.)?,
            "hardtanh" => f::hardtanh_(&mut x, -1., 1.)?,
            "elu" => f::elu_(&mut x, 0.5)?,
            "leaky_relu" => f::leaky_relu_(&mut x, 0.125)?,
            "rrelu_eval" => f::rrelu_(&mut x, 0.125, 0.375, false, &mut rng)?,
            "rrelu_train" => f::rrelu_(&mut x, 0.25, 0.25, true, &mut rng)?,
            _ => unreachable!(),
        }
        assert_eq!(
            (x.id(), x.storage_id(), x.version()),
            (id, storage, version + 1)
        );
        assert_eq!(x.dtype(), dtype);
        compare(&x.data(), cols[2], tolerance, line);
        for (got, reference) in x.data().iter().zip(cols[2].split(',')) {
            if reference == "-0" {
                assert!(got.is_sign_negative(), "{line}");
            }
        }
        x.backward_with_grad(&SEED)?;
        compare(&leaf.grad().unwrap(), cols[3], tolerance, line);
        count += 1;
    }
    assert_eq!(count, 27);
    Ok(())
}

#[test]
fn inference_writes_through_clones_strided_views_and_detach() -> Result<()> {
    let base = Tensor::new(vec![-9., -2., 3., -8., 5., -6.], [2, 3])?;
    let alias = base.clone();
    let mut view = base.narrow(1, 1, 2)?.transpose(0, 1)?;
    let detached = view.detach();
    f::relu_(&mut view)?;
    assert_eq!(alias.data(), [-9., 0., 3., -8., 5., 0.]);
    assert_eq!(detached.data(), [0., 5., 3., 0.]);
    assert_eq!(alias.version(), 1);
    let mut empty = Tensor::new(vec![], [0, 2])?;
    f::elu_(&mut empty, 1.)?;
    assert_eq!((empty.numel(), empty.version()), (0, 1));
    Ok(())
}

#[test]
fn unsafe_graph_mutations_fail_before_changing_data_or_rng() -> Result<()> {
    let mut leaf = Tensor::parameter(vec![-2., 3.], [2])?;
    let mut rng = Rng::new(17);
    let rng_before = rng.snapshot();
    let version = leaf.version();
    assert!(f::rrelu_(&mut leaf, 0.1, 0.3, true, &mut rng).is_err());
    let mut view = leaf.view(&[2])?;
    assert!(f::relu_(&mut view).is_err());
    assert_eq!(leaf.version(), version);
    assert_eq!(leaf.data(), [-2., 3.]);
    assert_eq!(rng.snapshot(), rng_before);

    let mut owned = leaf.scale(2.)?;
    let alias = owned.clone();
    assert!(f::relu_(&mut owned).is_err());
    drop(alias);
    let storage_alias = owned.detach();
    assert!(f::elu_(&mut owned, 1.).is_err());
    drop(storage_alias);
    let branch = owned.square()?;
    assert!(f::relu_(&mut owned).is_err());
    drop(branch);
    assert!(f::elu_(&mut owned, -1.).is_err());
    assert_eq!((owned.data(), owned.version()), (vec![-4., 6.], 0));
    let mut expanded = leaf.detach().view(&[2, 1])?.expand(&[2, 4])?;
    assert!(f::rrelu_(&mut expanded, 0.1, 0.3, true, &mut rng).is_err());
    assert_eq!(rng.snapshot(), rng_before);
    f::relu_(&mut owned)?;
    owned.sum()?.backward()?;
    assert_eq!(leaf.grad().unwrap(), [0., 2.]);
    Ok(())
}

#[test]
fn repeated_edits_preserve_graph_and_external_edits_invalidate_backward() -> Result<()> {
    let leaf = Tensor::parameter(vec![-0.5, 0.5], [2])?;
    let mut x = leaf.scale(2.)?;
    f::leaky_relu_(&mut x, 0.5)?;
    f::elu_(&mut x, 0.5)?;
    let g = x
        .sum()?
        .gradients(std::slice::from_ref(&leaf), None, true)?
        .remove(0);
    let h = g
        .sum()?
        .gradients(std::slice::from_ref(&leaf), None, false)?
        .remove(0);
    let expected = 0.5 * (-0.5f64).exp();
    assert!((g.data()[0] - expected).abs() < 1e-14);
    assert!((h.data()[0] - expected).abs() < 1e-14);
    assert_eq!((g.data()[1], h.data()[1]), (2., 0.));
    let alias = x.detach();
    alias.assign(&[0., 0.])?;
    assert!(x.backward_with_grad(&[1., 1.]).is_err());
    assert!(
        x.sum()?
            .gradients(std::slice::from_ref(&leaf), None, true)
            .is_err()
    );
    assert!(leaf.grad().is_none());
    Ok(())
}

#[test]
fn no_grad_mutation_invalidates_saved_inputs_and_i64_updates_are_exact() -> Result<()> {
    let mut leaf = Tensor::parameter(vec![-2., 3.], [2])?;
    let saved = leaf.square()?.sum()?;
    no_grad(|| f::relu_(&mut leaf))?;
    assert!(saved.backward().is_err());
    let mut ints = Tensor::from_i64(vec![i64::MIN, -1, 0, 1, i64::MAX], [5])?;
    let alias = ints.clone();
    f::relu_(&mut ints)?;
    assert_eq!(alias.data_i64()?, [0, 0, 0, 1, i64::MAX]);
    f::threshold_(&mut ints, 0.5, -2.5)?;
    assert_eq!(alias.data_i64()?, [-2, -2, -2, 1, i64::MAX]);
    f::hardtanh_(&mut ints, -1., 2.)?;
    assert_eq!(alias.data_i64()?, [-1, -1, -1, 1, 2]);
    assert!(f::leaky_relu_(&mut ints, 0.2).is_err());
    assert!(f::threshold_(&mut ints, f64::INFINITY, 0.).is_err());
    assert_eq!(ints.version(), 3);
    Ok(())
}

#[test]
fn rrelu_draws_once_per_nonpositive_element_and_reuses_each_slope_in_backward() -> Result<()> {
    let mut rng = Rng::new(32);
    let mut reference_rng = rng.clone();
    let slopes: Vec<_> = (0..3)
        .map(|_| 0.125 + 0.25 * reference_rng.uniform())
        .collect();
    let leaf = Tensor::parameter(vec![-1., 0., 2., -3.], [4])?;
    let mut x = leaf.copy();
    f::rrelu_(&mut x, 0.125, 0.375, true, &mut rng)?;
    assert_eq!(rng.snapshot(), reference_rng.snapshot());
    x.sum()?.backward()?;
    let grad = leaf.grad().unwrap();
    for (i, &want) in [slopes[0], slopes[1], 1., slopes[2]].iter().enumerate() {
        assert!((grad[i] - want).abs() < 1e-15);
        assert!((x.data()[i] - want * leaf.data()[i]).abs() < 1e-15);
    }
    let mut eval = leaf.copy();
    f::rrelu_(&mut eval, 0.125, 0.375, false, &mut rng)?;
    assert_eq!(rng.snapshot(), reference_rng.snapshot());
    Ok(())
}

#[test]
fn contiguous_fast_paths_agree_with_strided_inference_and_special_scalars() -> Result<()> {
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let base = Tensor::new_with_dtype(vec![-1., -0., f64::NAN, 1.], [2, 2], dtype)?;
        for op in 0..6 {
            let mut view = base.copy().transpose(0, 1)?;
            let mut packed = view.copy();
            for target in [&mut packed, &mut view] {
                match op {
                    0 => f::relu_(target)?,
                    1 => f::threshold_(target, f64::INFINITY, f64::NAN)?,
                    2 => f::hardtanh_(target, f64::NAN, 1.)?,
                    3 => f::elu_(target, 0.5)?,
                    4 => f::leaky_relu_(target, -0.25)?,
                    _ => f::rrelu_(target, 0.25, 0.75, false, &mut Rng::new(1))?,
                }
            }
            let bits = |x: &Tensor| x.data().into_iter().map(f64::to_bits).collect::<Vec<_>>();
            assert_eq!(bits(&packed), bits(&view));
        }
    }
    let mut half = Tensor::new_with_dtype(vec![1.], [1], DType::F16)?;
    assert!(f::threshold_(&mut half, 0., 1e10).is_err());
    assert!(f::hardtanh_(&mut half, -1e10, 1.).is_err());
    assert_eq!(half.version(), 0);
    let mut truth = Tensor::from_bool(vec![true], [1])?;
    assert!(f::relu_(&mut truth).is_err());
    assert_eq!(truth.version(), 0);
    Ok(())
}
