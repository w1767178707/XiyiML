use xiyiml::{
    DType, Result, Tensor,
    nn::init::{self, FanMode, Nonlinearity},
    random::Rng,
};

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} != {b}");
}
#[test]
fn gains_fans_identity_and_dirac_follow_pytorch_formulas() -> Result<()> {
    close(init::calculate_gain(Nonlinearity::Tanh)?, 5.0 / 3.0, 0.0);
    close(
        init::calculate_gain(Nonlinearity::Relu)?,
        2.0_f64.sqrt(),
        0.0,
    );
    close(
        init::calculate_gain(Nonlinearity::LeakyRelu(0.2))?,
        (2.0 / 1.04_f64).sqrt(),
        1e-15,
    );
    close(init::calculate_gain(Nonlinearity::Selu)?, 0.75, 0.0);
    let weight = Tensor::parameter(vec![7.; 6 * 2 * 3 * 5], vec![6, 2, 3, 5])?;
    assert_eq!(init::calculate_fan_in_and_fan_out(&weight)?, (30, 90));
    let old = weight.square()?.sum()?;
    init::dirac(&weight, 2)?;
    let values = weight.data();
    let selected = [7, 52, 97, 142];
    for (i, &v) in values.iter().enumerate() {
        assert_eq!(v, if selected.contains(&i) { 1.0 } else { 0.0 });
    }
    assert!(old.backward().is_err());
    let matrix = Tensor::parameter(vec![9.; 12], vec![3, 4])?;
    let id = matrix.id();
    init::eye(&matrix)?;
    assert_eq!(matrix.id(), id);
    assert_eq!(
        matrix.data(),
        [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.]
    );
    init::zeros(&matrix)?;
    assert!(matrix.data().iter().all(|&x| x == 0.0));
    init::ones(&matrix)?;
    assert!(matrix.data().iter().all(|&x| x == 1.0));
    Ok(())
}
#[test]
fn random_initializers_are_reproducible_and_preserve_leaf_identity() -> Result<()> {
    let a = Tensor::parameter(vec![0.; 2000], vec![100, 20])?;
    let b = Tensor::parameter(a.data(), a.shape())?;
    let mut x = Rng::new(12);
    let mut y = Rng::new(12);
    init::xavier_uniform(&a, 1.3, &mut x)?;
    init::xavier_uniform(&b, 1.3, &mut y)?;
    assert_eq!(a.data(), b.data());
    assert_eq!(x.state_dict(), y.state_dict());
    let bound = 1.3 * (6.0 / 120.0_f64).sqrt();
    assert!(a.data().iter().all(|v| v.abs() <= bound));
    init::xavier_normal(&a, 1.0, &mut x)?;
    init::kaiming_uniform(&a, FanMode::FanIn, Nonlinearity::Relu, &mut x)?;
    assert!(a.data().iter().all(|v| v.abs() <= (6.0 / 20.0_f64).sqrt()));
    init::kaiming_normal(&a, FanMode::FanOut, Nonlinearity::LeakyRelu(0.1), &mut x)?;
    assert!(a.is_leaf() && a.requires_grad() && a.grad().is_none());
    init::uniform(&a, -2., -2., &mut x)?;
    assert!(a.data().iter().all(|&v| v == -2.0));
    init::normal(&a, 3., 0., &mut x)?;
    assert!(a.data().iter().all(|&v| v == 3.0));
    Ok(())
}
#[test]
fn orthogonal_and_sparse_initialization_obey_structural_invariants() -> Result<()> {
    let mut rng = Rng::new(33);
    for shape in [vec![7, 3], vec![3, 7], vec![4, 3, 2]] {
        let n: usize = shape.iter().product();
        let t = Tensor::parameter(vec![0.; n], shape.clone())?;
        init::orthogonal(&t, 1.5, &mut rng)?;
        let matrix = t.reshape(&[shape[0], n / shape[0]])?;
        let transpose = matrix.transpose(0, 1)?;
        let gram = if matrix.shape()[0] >= matrix.shape()[1] {
            transpose.matmul(&matrix)?
        } else {
            matrix.matmul(&transpose)?
        };
        let size = gram.shape()[0];
        for (i, &value) in gram.data().iter().enumerate() {
            close(value, if i / size == i % size { 2.25 } else { 0. }, 2e-12);
        }
    }
    let t = Tensor::parameter(vec![0.; 60], vec![10, 6])?;
    init::sparse(&t, 0.35, 0.1, &mut rng)?;
    let values = t.data();
    for column in 0..6 {
        assert_eq!(
            (0..10)
                .filter(|&row| values[row * 6 + column] == 0.)
                .count(),
            4
        );
    }
    Ok(())
}
#[test]
fn truncated_normal_central_and_extreme_tail_samples_stay_bounded() -> Result<()> {
    let t = Tensor::parameter(vec![0.; 20_000], vec![20_000])?;
    let mut rng = Rng::new(55);
    init::trunc_normal(&t, 0., 1., -2., 2., &mut rng)?;
    let data = t.data();
    let mean = data.iter().sum::<f64>() / data.len() as f64;
    let variance = data.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / data.len() as f64;
    assert!(data.iter().all(|&v| (-2.0..=2.0).contains(&v)));
    close(mean, 0.0, 0.025);
    close(variance, 0.7737413035499232, 0.03);
    let tail = Tensor::zeros(&[1000])?;
    for (low, high) in [(8., 9.), (-9., -8.), (0.1, 0.100001)] {
        init::trunc_normal(&tail, 0., 1., low, high, &mut rng)?;
        assert!(tail.data().iter().all(|&x| x >= low && x <= high));
    }
    Ok(())
}
#[test]
fn invalid_initialization_is_transactional_for_rng_and_values() -> Result<()> {
    let t = Tensor::new_with_dtype(vec![4.; 6], vec![2, 3], DType::F32)?;
    t.set_requires_grad(true)?;
    let mut rng = Rng::new(12);
    let before = rng.state_dict();
    assert!(init::normal(&t, 0., f64::MAX, &mut rng).is_err());
    assert_eq!(rng.state_dict(), before);
    assert_eq!(t.data(), vec![4.; 6]);
    assert!(init::uniform(&t, 2., 1., &mut rng).is_err());
    assert!(init::trunc_normal(&t, 0., 0., -1., 1., &mut rng).is_err());
    assert!(init::sparse(&t, 1.1, 1.0, &mut rng).is_err());
    assert!(init::dirac(&t, 1).is_err());
    let overlapping = t.narrow(0, 0, 1)?.detach().expand(&[2, 3])?;
    assert!(init::normal(&overlapping, 0., 1., &mut rng).is_err());
    assert_eq!(rng.state_dict(), before);
    assert_eq!(t.data(), vec![4.; 6]);
    let integers = Tensor::from_i64(vec![1, 2], vec![2])?;
    assert!(init::ones(&integers).is_err());
    init::normal(&t, 0., 1., &mut rng)?;
    assert_eq!(t.dtype(), DType::F32);
    let empty = Tensor::new(vec![], vec![0, usize::MAX, 2])?;
    assert!(init::calculate_fan_in_and_fan_out(&empty).is_err());
    Ok(())
}
