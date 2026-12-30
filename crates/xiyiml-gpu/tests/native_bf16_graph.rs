//! Native BF16 graph and optimizer regression on an explicitly selected CUDA worker.
use std::{env, path::PathBuf};
use xiyiml::{
    DType, Result, Tensor,
    nn::{self, Module},
    random::Rng,
};
use xiyiml_gpu::{NativeBf16Layer, NativeBf16Model as Model, NativeBf16Optimizer as Optim};

fn worker() -> PathBuf {
    env::var_os("XIYIML_BF16_WORKER")
        .expect("set XIYIML_BF16_WORKER")
        .into()
}
fn full(shape: &[usize], v: f64) -> Result<Tensor> {
    Tensor::full(shape, v, DType::F32)
}
fn conv(kernel: usize, channels: usize) -> Result<nn::Conv2d> {
    let layer = nn::Conv2d::new(
        nn::Conv2dConfig {
            kernel_size: [kernel; 2],
            out_channels: channels,
            ..Default::default()
        },
        &mut Rng::new(7),
    )?;
    layer.to_dtype(DType::F32)?;
    layer.weight.assign(&vec![1.; kernel * kernel * channels])?;
    layer.bias.as_ref().unwrap().assign(&vec![0.; channels])?;
    Ok(layer)
}

#[test]
#[ignore = "requires CUDA BF16 and XIYIML_BF16_WORKER"]
fn overlapping_patches_and_rebound_shape_match_hand_derivatives() -> Result<()> {
    let layer = conv(2, 1)?;
    let mut m = Model::new(worker(), &layer)?;
    let x = Tensor::from_f32_values((1..=9).map(|v| v as f32).collect(), vec![1, 1, 3, 3])?;
    let target = Tensor::from_f32_values(vec![10., 14., 22., 26.], vec![1, 1, 2, 2])?;
    assert_eq!(m.output_shape(&x.shape())?, target.shape());
    assert!(m.output_shape(&[1, 1, 1, 1]).is_err());
    assert!(m.output_shape(&[1, 2, 3, 3]).is_err());
    m.bind(&x, &target)?;
    let pass = m.gradients()?;
    assert_eq!(pass.output.data(), [12., 16., 24., 28.]);
    assert_eq!(
        pass.input_gradient.data(),
        [1., 2., 1., 2., 4., 2., 1., 2., 1.]
    );
    assert_eq!(pass.parameter_gradients[0].weight.shape(), [1, 1, 2, 2]);
    assert_eq!(
        pass.parameter_gradients[0].weight.data(),
        [12., 16., 24., 28.]
    );
    assert_eq!(
        pass.parameter_gradients[0].bias.as_ref().unwrap().data(),
        [4.]
    );
    let initial = m.snapshot()?;
    assert_eq!(m.step(0.03125)?, 4.);
    assert_eq!(m.snapshot()?[0].weight.data(), [0.625, 0.5, 0.25, 0.125]);
    m.load_parameters(&initial)?;
    assert_eq!(m.steps(), 0);
    assert_eq!(m.forward()?.data(), pass.output.data());
    for shape in [[2, 1, 3, 4], [2, 1, 4, 3]] {
        let y = m.output_shape(&shape)?;
        m.bind(&full(&shape, 1.)?, &full(&y, 0.)?)?;
        m.train_steps(8, 0.001)?;
        assert_eq!(m.forward()?.shape(), y);
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA BF16 and XIYIML_BF16_WORKER"]
fn fanout_keeps_the_unactivated_path_and_adds_both_adjoints() -> Result<()> {
    let layer = nn::Linear::from_weights(full(&[1, 1], 2.)?, None)?;
    layer.weight.set_requires_grad(true)?;
    let graph = nn::ForwardGraph::build(|g, x| {
        let a = g.apply(x, &layer)?;
        let b = g.apply(a, &nn::Relu)?;
        let sum = g.add(a, b)?;
        let product = g.mul(sum, x)?;
        g.sub(product, a)
    })?;
    let mut m = Model::from_graph(worker(), &graph)?;
    let x = Tensor::from_f32_values(vec![-1., 2.], vec![2, 1])?;
    m.bind(&x, &full(&[2, 1], 0.)?)?;
    // y=2x²-2x on the negative branch, 4x²-2x on the positive one.
    for _ in 0..2 {
        let p = m.gradients()?;
        assert_eq!(p.output.data(), [4., 12.]);
        assert_eq!(p.input_gradient.data(), [-24., 168.]);
        assert_eq!(p.parameter_gradients[0].weight.data(), [80.]);
    }
    m.train_steps(8, 0.001)?;
    assert!(m.gradients()?.loss < 80.);
    Ok(())
}

#[test]
#[ignore = "requires CUDA BF16 and XIYIML_BF16_WORKER"]
fn pointwise_projection_and_flatten_preserve_nchw_and_overlap_rollback() -> Result<()> {
    let c = conv(1, 2)?;
    c.weight.assign(&[1., 2.])?;
    let seq = nn::Sequential::new().add(c).add(nn::Flatten::default());
    let mut m = Model::new(worker(), &seq)?;
    let x = Tensor::from_f32_values(vec![1., 2., 3., 4.], vec![1, 1, 2, 2])?;
    m.bind(&x, &full(&[1, 8], 0.)?)?;
    let pass = m.gradients()?;
    assert_eq!(pass.output.data(), [1., 2., 3., 4., 2., 4., 6., 8.]);
    assert_eq!(pass.input_gradient.data(), [1.25, 2.5, 3.75, 5.]);
    let seq = nn::Sequential::new().add(conv(1, 1)?).add(conv(3, 1)?);
    let mut m = Model::new(worker(), &seq)?;
    m.bind(&full(&[1, 1, 4, 4], 1.)?, &full(&[1, 1, 2, 2], 0.)?)?;
    assert!(m.train_steps(8, 1e20).is_err());
    assert_eq!(m.forward()?.data(), [9.; 4]);
    assert_eq!(m.step(0.001)?, 81.);
    Ok(())
}

#[test]
#[ignore = "requires CUDA BF16 and XIYIML_BF16_WORKER"]
fn adaptive_updates_and_momentum_keep_state_on_rebind_and_rollback() -> Result<()> {
    let layers = [NativeBf16Layer::new(full(&[1, 1], 1.)?, None)];
    let x = full(&[1, 1], 1.)?;
    let y = full(&[1, 1], 0.)?;
    for (opt, expected) in [
        (Optim::Momentum { momentum: 0.5 }, 0.75),
        (Optim::adam(), 0.875),
        (Optim::adamw(0.25), 0.84375),
    ] {
        let create = || -> Result<Model> {
            let mut net = Model::from_layers(worker(), &layers)?;
            net.set_optimizer(opt)?;
            net.bind(&x, &y)?;
            Ok(net)
        };
        let mut a = create()?;
        let mut b = create()?;
        for model in [&mut a, &mut b] {
            assert_eq!(model.step(0.125)?, 1.);
            assert_eq!(model.snapshot()?[0].weight.data(), [expected]);
        }
        assert!(a.set_optimizer(Optim::adamw(-0.1)).is_err());
        assert!(
            a.set_optimizer(Optim::Momentum { momentum: f32::NAN })
                .is_err()
        );
        assert_eq!(a.optimizer(), opt);
        assert!(a.train_steps(8, 1e30).is_err());
        assert_eq!(a.steps(), 1);
        a.bind(&x, &y)?;
        let loss = a.train_steps(9, 0.03125)?;
        let mut reference = 0.;
        for _ in 0..9 {
            reference = b.step(0.03125)?;
        }
        assert_eq!(loss, reference);
        assert_eq!(a.steps(), 10);
        assert_eq!(
            a.snapshot()?[0].weight.data(),
            b.snapshot()?[0].weight.data()
        );
        a.set_optimizer(Optim::Sgd)?;
        assert_eq!(a.steps(), 0);
        let _ = a.train_steps(8, 0.03125)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA BF16 and XIYIML_BF16_WORKER"]
fn adam_large_finite_gradient_avoids_overflow_in_bias_correction() -> Result<()> {
    let mut model =
        Model::from_layers(worker(), &[NativeBf16Layer::new(full(&[1, 1], 0.)?, None)])?;
    model.set_optimizer(Optim::adam())?;
    model.train_batch(&full(&[1, 1], 1e19)?, &full(&[1, 1], 1.)?, 0.125)?;
    assert_eq!(model.snapshot()?[0].weight.data(), [0.125]);
    Ok(())
}
