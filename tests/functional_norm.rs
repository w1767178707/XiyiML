use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor,
    amp::{self, AutocastConfig},
    func::{functional_call, functional_call_with_buffers},
    nn::{
        BatchNorm1d, BatchNorm2d, BatchNorm3d, GroupNorm, InstanceNorm1d, InstanceNorm2d,
        InstanceNorm3d, LayerNorm, Module, RmsNorm, Sequential,
    },
};

type State = BTreeMap<String, Tensor>;
struct Oracle(BTreeMap<&'static str, Vec<f64>>);
impl Oracle {
    fn new() -> Self {
        Self(
            include_str!("fixtures/functional_norm_cpu.txt")
                .lines()
                .skip(1)
                .map(|line| {
                    let (name, data) = line.split_once('|').unwrap();
                    (name, data.split(',').map(|n| n.parse().unwrap()).collect())
                })
                .collect(),
        )
    }
    fn compare(&self, key: &str, actual: &Tensor) {
        let expected = &self.0[key];
        let tol = if actual.dtype() == DType::F32 {
            5e-5
        } else {
            2e-10
        };
        assert_eq!(expected.len(), actual.numel());
        for (i, (a, b)) in actual.data().into_iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol * (1.0 + b.abs()),
                "{key}[{i}] {a} vs {b}"
            );
        }
    }
    fn derivatives(&self, key: &str, y: Tensor, args: &[Tensor]) -> Result<()> {
        self.compare(&format!("{key}.out"), &y);
        let grads = y
            .square()?
            .add(&y.scale(0.3125)?)?
            .sum()?
            .gradients(args, None, true)?;
        let mut dot = Tensor::full(&[], 0., y.dtype())?;
        for (i, g) in grads.iter().enumerate() {
            self.compare(&format!("{key}.g{i}"), g);
            let dir = Tensor::new_with_dtype(
                (0..g.numel()).map(|j| (1 + j % 7) as f64 / 8.).collect(),
                g.shape(),
                g.dtype(),
            )?;
            dot = dot.add(&g.mul(&dir)?.sum()?)?;
        }
        for (i, h) in dot.gradients(args, None, false)?.iter().enumerate() {
            self.compare(&format!("{key}.h{i}"), h);
        }
        Ok(())
    }
}

fn leaf(shape: &[usize], shift: usize, dtype: DType) -> Result<Tensor> {
    let values = (0..shape.iter().product())
        .map(|i| (((i * 37 + shift) % 103) as f64 - 47.) / 32.)
        .collect();
    let t = Tensor::new_with_dtype(values, shape.to_vec(), dtype)?;
    t.set_requires_grad(true)?;
    Ok(t)
}

fn tracked_cases(kind: &str) -> Result<()> {
    let eps = 0.03125;
    let oracle = Oracle::new();
    for (tag, dtype) in [("f32", DType::F32), ("f64", DType::F64)] {
        for dim in 1..=3 {
            let mut model: Box<dyn Module> = match (kind, dim) {
                ("batch", 1) => Box::new(BatchNorm1d::with_momentum(2, eps, None)?),
                ("batch", 2) => Box::new(BatchNorm2d::new(2, eps, 0.25)?),
                ("batch", 3) => Box::new(BatchNorm3d::new(2, eps, 0.25)?),
                ("instance", 1) => Box::new(
                    InstanceNorm1d::new(2, eps)?
                        .affine(true)
                        .track_running_stats(true)
                        .momentum(0.25)?,
                ),
                ("instance", 2) => Box::new(
                    InstanceNorm2d::new(2, eps)?
                        .affine(true)
                        .track_running_stats(true)
                        .momentum(0.25)?,
                ),
                ("instance", 3) => Box::new(
                    InstanceNorm3d::new(2, eps)?
                        .affine(true)
                        .track_running_stats(true)
                        .momentum(0.25)?,
                ),
                _ => unreachable!(),
            };
            model.to_dtype(dtype)?;
            let mut shape = vec![2, 2, 3];
            shape.resize(dim + 2, 2);
            let w = leaf(&[2], 13, dtype)?;
            let b = leaf(&[2], 69, dtype)?;
            let mut state = State::from([
                ("weight".into(), w.square()?),
                ("bias".into(), b.clone()),
                (
                    "running_mean".into(),
                    Tensor::new_with_dtype(vec![-1.5, 1.75], vec![2], dtype)?,
                ),
                (
                    "running_var".into(),
                    Tensor::new_with_dtype(vec![0.375, 2.5], vec![2], dtype)?,
                ),
                (
                    "num_batches_tracked".into(),
                    Tensor::from_i64(vec![7], vec![])?,
                ),
            ]);
            for step in 0..3 {
                if step == 2 {
                    model.eval();
                }
                let x = leaf(&shape, 16 + step * 19, dtype)?;
                let key = format!("{kind}{dim}.{tag}.{step}");
                let versions: Vec<_> = state.values().map(Tensor::version).collect();
                let (out, next) = functional_call_with_buffers(&*model, &state, &x, true)?;
                assert_eq!(
                    versions,
                    state.values().map(Tensor::version).collect::<Vec<_>>()
                );
                assert_eq!(next.len(), 3);
                if step < 2 {
                    assert!(functional_call(&*model, &state, &x, true).is_err());
                } else {
                    assert_eq!(
                        out.data(),
                        functional_call(&*model, &state, &x, true)?.data()
                    );
                }
                oracle.derivatives(&key, out, &[x, w.clone(), b.clone()])?;
                for (name, val) in &next {
                    oracle.compare(&format!("{key}.{name}"), val);
                    assert_ne!(val.id(), state[name].id());
                    assert!(!val.requires_grad());
                }
                state.extend(next);
            }
            let original = model.state_dict();
            assert_eq!(original["num_batches_tracked"].data_i64()?, [0]);
            assert_eq!(original["running_mean"].data(), [0., 0.]);
            assert_eq!(original["running_var"].data(), [1., 1.]);
        }
    }
    Ok(())
}

#[test]
fn batchnorm_all_ranks_track_two_functional_updates_then_eval() -> Result<()> {
    tracked_cases("batch")
}

#[test]
fn instancenorm_all_ranks_track_two_functional_updates_then_eval() -> Result<()> {
    tracked_cases("instance")
}

#[test]
fn stateless_norm_replacements_match_native_joint_derivatives() -> Result<()> {
    let eps = 0.03125;
    let oracle = Oracle::new();
    for (tag, dtype) in [("f32", DType::F32), ("f64", DType::F64)] {
        for name in ["layer", "group", "rms"] {
            let (model, shape, affine): (Box<dyn Module>, Vec<usize>, Vec<usize>) = match name {
                "layer" => (
                    Box::new(LayerNorm::with_shape(&[2, 3], eps)?),
                    vec![2, 2, 3],
                    vec![2, 3],
                ),
                "group" => (Box::new(GroupNorm::new(2, 4, eps)?), vec![2, 4, 3], vec![4]),
                _ => (
                    Box::new(RmsNorm::with_shape(&[2, 3], eps)?),
                    vec![2, 2, 3],
                    vec![2, 3],
                ),
            };
            model.to_dtype(dtype)?;
            let x = leaf(&shape, 27, dtype)?;
            let w = leaf(&affine, 13, dtype)?;
            let mut state = State::from([("weight".into(), w.square()?)]);
            let mut args = vec![x.clone(), w];
            if name != "rms" {
                let b = leaf(&affine, 69, dtype)?;
                args.push(b.clone());
                state.insert("bias".into(), b);
            }
            let y = functional_call(&*model, &state, &x, true)?;
            oracle.derivatives(&format!("{name}.{tag}"), y, &args)?;
        }
    }
    Ok(())
}

#[test]
fn ensemble_members_copy_running_state_and_keep_gradients_to_stacked_weights() -> Result<()> {
    let a = BatchNorm1d::new(2, 1e-4, 0.2)?;
    let b = BatchNorm1d::new(2, 1e-4, 0.2)?;
    let ensemble = xiyiml::func::stack_module_state(&[&a, &b])?;
    let member = ensemble.member(1)?;
    let x = leaf(&[4, 2], 7, DType::F64)?;
    let (out, next) = functional_call_with_buffers(&a, &member, &x, true)?;
    out.square()?.sum()?.backward()?;
    let grad = ensemble.parameters()["weight"].grad().unwrap();
    assert_eq!(&grad[..2], &[0., 0.]);
    assert!(grad[2..].iter().all(|&v| v > 1.));
    assert!(a.weight.grad().is_none() && b.weight.grad().is_none());
    assert_eq!(next["num_batches_tracked"].data_i64()?, [1]);
    assert_eq!(
        ensemble.buffers()["num_batches_tracked"].data_i64()?,
        [0, 0]
    );
    let mut bad = member;
    bad.insert("running_mean".into(), x.mean_axis(0, false)?);
    assert!(functional_call_with_buffers(&a, &bad, &x, true).is_err());
    assert_eq!(a.num_batches_tracked.data_i64()?, [0]);
    Ok(())
}

#[test]
fn tied_buffers_flow_through_both_children_and_roll_back_on_late_error() -> Result<()> {
    let a = BatchNorm1d::new(2, 0.1, 0.25)?;
    let mut b = BatchNorm1d::new(2, 0.2, 0.4)?;
    b.running_mean = a.running_mean.clone();
    b.running_var = a.running_var.clone();
    b.num_batches_tracked = a.num_batches_tracked.clone();
    let model = Sequential::new().add(a).add(b);
    let x = leaf(&[3, 2], 12, DType::F64)?;
    let (y, state) = functional_call_with_buffers(&model, &State::new(), &x, false)?;
    for name in ["running_mean", "running_var", "num_batches_tracked"] {
        assert_eq!(
            state[&format!("0.{name}")].id(),
            state[&format!("1.{name}")].id()
        );
    }
    assert_eq!(state["1.num_batches_tracked"].data_i64()?, [2]);
    assert_eq!(model.state_dict()["0.num_batches_tracked"].data_i64()?, [0]);
    let overflow = Tensor::from_i64(vec![i64::MAX - 1], vec![])?;
    let substitutions = State::from([("0.num_batches_tracked".into(), overflow.clone())]);
    assert!(functional_call_with_buffers(&model, &substitutions, &x, false).is_err());
    assert_eq!(overflow.data_i64()?, [i64::MAX - 1]);
    assert_eq!(model.state_dict()["0.num_batches_tracked"].data_i64()?, [0]);
    assert_eq!(y.data(), model.forward(&x)?.data());
    for (name, b) in model.named_buffers() {
        assert_eq!(state[&name].data(), b.data());
    }
    Ok(())
}

#[test]
fn empty_batch_autocast_and_disabled_statistics_keep_normalization_contracts() -> Result<()> {
    let model = BatchNorm1d::new(2, 1e-5, 0.1)?.affine(false);
    model.to_dtype(DType::F32)?;
    let x = Tensor::full(&[0, 2], 0., DType::BF16)?;
    let (y, next) = amp::autocast(
        AutocastConfig {
            enabled: true,
            dtype: DType::BF16,
        },
        || functional_call_with_buffers(&model, &State::new(), &x, false),
    )?;
    assert_eq!(y.dtype(), DType::BF16);
    assert_eq!(y.shape(), [0, 2]);
    assert_eq!(next["running_var"].data(), [1., 1.]);
    assert_eq!(next["num_batches_tracked"].data_i64()?, [1]);
    assert_eq!(model.num_batches_tracked.data_i64()?, [0]);
    assert!(
        functional_call_with_buffers(
            &model,
            &State::new(),
            &Tensor::full(&[1, 2], 1., DType::F32)?,
            false
        )
        .is_err()
    );
    let mut model = InstanceNorm1d::new(2, 1e-5)?;
    model.eval();
    let x = leaf(&[2, 4], 17, DType::F64)?;
    assert_eq!(
        functional_call(&model, &State::new(), &x, true)?.data(),
        model.forward(&x)?.data()
    );
    assert!(
        functional_call_with_buffers(&model, &State::new(), &x, true)?
            .1
            .is_empty()
    );
    Ok(())
}
