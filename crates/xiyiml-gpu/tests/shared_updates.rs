use xiyiml::{DType, Result, Tensor};
use xiyiml_gpu::{Gpu, InplaceMode};

#[test]
#[ignore = "requires Vulkan with shaderFloat64"]
fn shared_mutations_observe_views_and_recorded_programs() -> Result<()> {
    let base = Gpu::new()?;
    let gpu = base.with_inplace_mode(InplaceMode::Shared);
    assert_eq!(base.inplace_mode(), InplaceMode::Isolated);
    macro_rules! case {
        ($dt:expr,$upload:ident) => {
            let mut x = gpu.$upload(&Tensor::new_with_dtype(
                vec![-1., 2., -3., 8.],
                [2, 2],
                $dt,
            )?)?;
            let view = x.reshape(&[4])?;
            let mut old = x.clone();
            assert_eq!(view.inplace_mode(), InplaceMode::Shared);
            let before = gpu.transfer_stats();
            x.relu_()?;
            let traffic = gpu.transfer_stats().since(before);
            assert_eq!(
                (
                    traffic.uploaded_bytes,
                    traffic.downloaded_bytes,
                    traffic.waits
                ),
                (0, 0, 0)
            );
            assert_eq!(view.to_cpu()?.data(), [0., 2., 0., 8.]);
            old.set_inplace_mode(InplaceMode::Isolated);
            old.fill_(-3.5)?;
            assert_eq!(old.to_cpu()?.data(), [-3.5; 4]);
            assert_eq!(x.to_cpu()?.data(), [0., 2., 0., 8.]);
            let alias = x.clone();
            x.add_(&alias)?;
            assert_eq!(view.to_cpu()?.data(), [0., 4., 0., 16.]);
            x.scale_(0.5)?;
            x.threshold_(0.1, -4.)?;
            x.leaky_relu_(0.25)?;
            x.hardtanh_(-2., 3.)?;
            assert_eq!(view.to_cpu()?.data(), [-1., 2., -1., 3.]);
            let two = base.$upload(&Tensor::full(&[2, 2], 2., $dt)?)?;
            x.mul_(&two)?;
            x.div_(&two)?;
            x.sub_(&two)?;
            assert_eq!(view.to_cpu()?.data(), [-3., 0., -3., 1.]);
            assert!(
                x.update_shared(|temp| {
                    temp.fill_(23.)?;
                    temp.celu_(-1.)
                })
                .is_err()
            );
            assert_eq!(view.to_cpu()?.data(), [-3., 0., -3., 1.]);
            x.zero_()?;
            assert_eq!(view.to_cpu()?.data(), [0.; 4]);
            let mut z = gpu.$upload(&Tensor::new_with_dtype(
                vec![f64::NAN, -0., f64::NEG_INFINITY, f64::INFINITY, -1., 0.],
                [6],
                $dt,
            )?)?;
            let alias = z.clone();
            z.relu_()?;
            let y = alias.to_cpu()?.data();
            assert!(y[0].is_nan() && y[1].is_sign_negative());
            assert_eq!(y[2..], [0., f64::INFINITY, 0., 0.]);
        };
    }
    case!(DType::F32, upload);
    case!(DType::F64, upload_f64);
    let mut x = gpu.upload(&Tensor::full(&[2], -4., DType::F32)?)?;
    let alias = x.clone();
    let mut replay = gpu.bind_compute(|| {
        x.relu_()?;
        Ok(vec![alias.scale(3.)?])
    })?;
    assert_eq!(alias.to_cpu()?.data(), [-4.; 2]);
    replay.replay()?;
    assert_eq!(replay.snapshot(0)?.to_cpu()?.data(), [0.; 2]);
    x.fill_(4.)?;
    replay.replay()?;
    assert_eq!(replay.snapshot(0)?.to_cpu()?.data(), [12.; 2]);
    let wider = gpu.upload(&Tensor::full(&[3, 2], -3., DType::F32)?)?;
    assert!(x.add_(&wider).is_err());
    assert_eq!(alias.to_cpu()?.data(), [4.; 2]);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan with shaderFloat64"]
fn control_flow_transfers_only_device_predicates() -> Result<()> {
    use xiyiml::nn::control_flow::{cond, while_loop};
    let gpu = Gpu::new()?;
    macro_rules! case {
        ($dt:expr,$upload:ident,$size:expr) => {{
            let x = gpu.$upload(&Tensor::full(&[4], 2., $dt)?)?;
            let flag = gpu.$upload(&Tensor::full(&[1], 1., $dt)?)?;
            let before = gpu.transfer_stats();
            assert!(cond(&x, || Ok(1), || Ok(2)).is_err());
            let (v, steps) = while_loop(x, 2, |i, _| Ok(i < 2), |_, v| v.scale(2.))?;
            assert_eq!(steps, 2);
            assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
            let y = cond(&flag, || v.scale(0.5), || panic!("unselected"))?;
            assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, $size);
            assert_eq!(y.to_cpu()?.data(), [4.; 4]);
            assert!(while_loop(y, 2, |_, _| Ok(true), |_, x| x.reshape(&[2, 2])).is_err());
        }};
    }
    case!(DType::F32, upload, 4);
    case!(DType::F64, upload_f64, 8);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn loss_arithmetic_on_a_clone_preserves_saved_softmax_values() -> Result<()> {
    use xiyiml::{
        nn::{Linear, Module, Sequential, Softmax},
        random::Rng,
    };
    let gpu = Gpu::new()?.with_inplace_mode(InplaceMode::Shared);
    let linear = Linear::new(1, 2, false, &mut Rng::new(7))?;
    linear.to_dtype(DType::F32)?;
    linear.weight.assign(&[0., 0.])?;
    let weight = linear.weight.clone();
    let net = Sequential::new().add(linear).add(Softmax::new(1));
    let mut model = gpu.accelerate(&net)?;
    let x = gpu.upload(&Tensor::full(&[1, 1], 1., DType::F32)?)?;
    let dy = gpu.upload(&Tensor::from_f32_values(vec![1., 0.], vec![1, 2])?)?;
    let before = gpu.transfer_stats();
    model.step_with_loss(&[&x], 0.5, |ys| {
        let mut scratch = ys[0].clone();
        scratch.zero_()?;
        Ok((ys[0].mul(&dy)?.sum()?, vec![dy]))
    })?;
    assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
    model.sync_to_cpu()?;
    assert_eq!(weight.data(), [-0.125, 0.125]);
    Ok(())
}
