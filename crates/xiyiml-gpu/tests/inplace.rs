use xiyiml::{Result, Tensor, nn::functional as f, random::Rng};
use xiyiml_gpu::{Gpu, GpuTensor};

fn input() -> Result<Tensor> {
    Tensor::from_f32_values(vec![-3., -0.6, -0., 0., 0.2, 3.], vec![2, 3])
}

fn close(x: &GpuTensor, y: &Tensor) -> Result<()> {
    assert_eq!(x.shape(), y.shape());
    for (a, b) in x.to_cpu()?.data().into_iter().zip(y.data()) {
        assert!(
            a == b || (a - b).abs() < 2e-6 || (a.is_nan() && b.is_nan()),
            "{a} vs {b}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn mutable_activations_preserve_clones_views_and_recorded_bindings() -> Result<()> {
    let gpu = Gpu::new()?;
    let original = input()?;
    let mut x = gpu.upload(&original)?;
    let alias = x.clone();
    let view = x.reshape(&[6])?;
    let mut bound = gpu.bind_compute(|| Ok(vec![x.scale(2.)?]))?;
    let mut expected = input()?;
    x.relu_()?;
    f::relu_(&mut expected)?;
    close(&x, &expected)?;
    close(&alias, &original)?;
    close(&view, &original.flatten()?)?;
    bound.replay()?;
    close(&bound.snapshot(0)?, &original.scale(2.)?)?;

    macro_rules! compare {
        ($name:ident $(,$arg:expr)*) => {{
            let mut y=alias.clone();
            let mut expected=input()?;
            y.$name($($arg),*)?;
            f::$name(&mut expected,$($arg),*)?;
            close(&y,&expected)?;
            close(&alias,&original)?;
        }}
    }
    compare!(threshold_, 0.2, -0.8);
    compare!(hardtanh_, -0.6, 0.2);
    compare!(hardtanh_, 1., -1.);
    compare!(elu_, 1.2);
    compare!(leaky_relu_, 0.31);
    compare!(selu_);
    compare!(celu_, 0.25);
    assert!(x.hardtanh_(0., f32::NAN).is_err());
    close(&x, &expected)?;
    let mut ids = gpu.tokens(&Tensor::from_i64(vec![1, 5], [2])?)?;
    assert!(ids.relu_().is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn randomized_activation_replay_advances_only_the_explicit_stream() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = gpu.rng(29);
    let mut cpu = Rng::new(29);
    let mut x = gpu.upload(&input()?)?;
    let original = x.clone();
    assert!(x.rrelu_(0.9, 0.2, true, &mut rng).is_err());
    close(&x, &input()?)?;
    x.rrelu_(0.2, 0.6, false, &mut rng)?;
    let mut expected = input()?;
    f::rrelu_(&mut expected, 0.2, 0.6, false, &mut cpu)?;
    close(&x, &expected)?;
    assert_eq!(rng.state()?, 29);
    let mut bound = gpu.bind_compute(|| {
        let mut x = original.clone();
        x.rrelu_(0.2, 0.6, true, &mut rng)?;
        Ok(vec![x])
    })?;
    for _ in 0..3 {
        bound.replay()?;
        let mut expected = input()?;
        f::rrelu_(&mut expected, 0.2, 0.6, true, &mut cpu)?;
        close(&bound.snapshot(0)?, &expected)?;
        assert_eq!(rng.state()?, cpu.state_dict().state);
    }
    close(&original, &input()?)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn cuda_threshold_and_clamp_edges() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = Tensor::from_f32_values(
        vec![
            f32::NAN,
            f32::NEG_INFINITY,
            -2.,
            -0.,
            0.,
            0.5,
            2.,
            f32::INFINITY,
        ],
        vec![8],
    )?;
    let mut y = gpu.upload(&x)?;
    y.relu_()?;
    let a = y.to_cpu()?.data();
    assert!(a[0].is_nan() && a[3].is_sign_negative(), "{a:?}");
    assert_eq!(&a[1..], &[0., 0., -0., 0., 0.5, 2., f64::INFINITY]);
    let mut y = gpu.upload(&x)?;
    y.hardtanh_(1., -1.)?;
    let a = y.to_cpu()?.data();
    assert!(a[0].is_nan());
    assert_eq!(&a[1..], &[-1.; 7]);
    let mut y = gpu.upload(&x)?;
    y.threshold_(0., -0.25)?;
    let a = y.to_cpu()?.data();
    assert!(a[0].is_nan());
    assert_eq!(
        &a[1..],
        &[-0.25, -0.25, -0.25, -0.25, 0.5, 2., f64::INFINITY]
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute with shader_float64"]
fn double_activations_preserve_aliases_and_draw_order() -> Result<()> {
    let gpu = Gpu::new()?;
    let original = Tensor::new(vec![-2.75, -0.6, 0., 0.25, 1., 4.], vec![2, 3])?;
    let alias = gpu.upload_f64(&original)?;
    macro_rules! compare{
        ($name:ident $(,$arg:expr)*) => {{
            let mut x=alias.clone();
            let mut reference=Tensor::new(original.data(),original.shape())?;
            x.$name($($arg),*)?;
            f::$name(&mut reference,$($arg),*)?;
            for (a,b) in x.to_cpu()?.data().iter().zip(reference.data()){
                assert!((a-b).abs()<1e-13,"{} {a} vs {b}",stringify!($name));
            }
        }};
    }
    compare!(threshold_, 0.25, -0.4);
    compare!(relu_);
    compare!(hardtanh_, 1., -1.);
    compare!(leaky_relu_, 0.3141592);
    compare!(elu_, 1.7);
    compare!(selu_);
    compare!(celu_, 0.125);
    let mut rng = gpu.rng(128);
    let mut cpu = Rng::new(128);
    for train in [false, true, true] {
        let mut x = alias.clone();
        let mut reference = Tensor::new(original.data(), original.shape())?;
        x.rrelu_(0.2, 0.7, train, &mut rng)?;
        f::rrelu_(&mut reference, 0.2, 0.7, train, &mut cpu)?;
        assert_eq!(rng.state()?, cpu.state_dict().state);
        for (a, b) in x.to_cpu()?.data().iter().zip(reference.data()) {
            assert!((a - b).abs() < 1e-13);
        }
    }
    assert_eq!(alias.to_cpu()?.data(), original.data());
    let mut ids = gpu.tokens_f64(&Tensor::from_i64(vec![1, 2], [2])?)?;
    assert!(ids.relu_().is_err());
    let edges = Tensor::new(vec![f64::NAN, -0., f64::INFINITY], vec![3])?;
    let mut edge = gpu.upload_f64(&edges)?;
    edge.relu_()?;
    assert!(edge.to_cpu()?.data()[1].is_sign_negative());
    edge.hardtanh_(-1., 1.)?;
    edge.threshold_(0., -0.5)?;
    assert!(edge.to_cpu()?.data()[0].is_nan());
    Ok(())
}
