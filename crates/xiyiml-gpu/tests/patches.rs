use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{Flatten, Fold, ForwardGraph, Linear, Module, Sequential, Unflatten, Unfold},
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Accelerate, Gpu, TransferStats};

fn data(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product::<usize>())
            .map(|i| ((i * 37 % 83) as f32 - 41.) / 128.)
            .collect(),
        shape.to_vec(),
    )
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn image_columns_and_adjoint_overlap_gaps_padding_and_dilation() -> Result<()> {
    let gpu = Gpu::new()?;
    for (kernel_size, padding, stride, dilation) in [
        ([3, 2], [1, 2], [1, 1], [1, 1]),
        ([2, 3], [3, 1], [2, 3], [2, 1]),
        ([1, 2], [0, 0], [3, 4], [1, 2]),
        ([4, 2], [2, 3], [2, 1], [2, 3]),
    ] {
        let u = Unfold {
            kernel_size,
            padding,
            stride,
            dilation,
        };
        let f = Fold {
            output_size: [6, 7],
            options: u,
        };
        let x = data(&[2, 3, 6, 7])?;
        x.set_requires_grad(true)?;
        let patches = u.forward(&x)?;
        let columns = data(&patches.shape())?;
        columns.set_requires_grad(true)?;
        let y = f.forward(&columns)?;
        patches.backward_with_grad(&columns.data())?;
        y.backward_with_grad(&x.data())?;
        let gx = gpu.upload(&x)?;
        let gc = gpu.upload(&columns)?;
        let start = gpu.transfer_stats();
        let unfolded = gx.unfold(&u)?;
        let folded = gc.fold(&f)?;
        let dx = gx.unfold_vjp(&u, &gc)?;
        let dc = gc.fold_vjp(&f, &gx)?;
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                submissions: 4,
                ..Default::default()
            }
        );
        assert_eq!(unfolded.shape(), patches.shape());
        assert_eq!(folded.shape(), y.shape());
        assert_eq!(unfolded.to_cpu()?.data(), patches.data());
        assert_eq!(folded.to_cpu()?.data(), y.data());
        assert_eq!(dx.to_cpu()?.data(), x.grad().unwrap());
        assert_eq!(dc.to_cpu()?.data(), columns.grad().unwrap());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn patch_identity_and_invalid_geometry() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = gpu.upload(&data(&[2, 3, 4, 5])?)?;
    let u = Unfold::new([1, 1]);
    let f = Fold::new([4, 5], [1, 1]);
    let start = gpu.transfer_stats();
    let c = x.unfold(&u)?;
    assert_eq!(c.shape(), [2, 3, 20]);
    assert_eq!(c.fold(&f)?.shape(), x.shape());
    assert!(c.unfold(&u).is_err());
    assert!(x.fold(&f).is_err());
    assert!(x.unfold_vjp(&u, &x).is_err());
    assert!(c.fold_vjp(&f, &c).is_err());
    assert!(c.fold(&Fold::new([4, 6], [1, 1])).is_err());
    assert!(c.fold(&Fold::new([4, 5], [2, 2])).is_err());
    assert!(c.fold(&Fold::new([0, 0], [1, 1])).is_err());
    for bad in [
        Unfold::new([10, 2]),
        Unfold::new([0, 2]),
        Unfold {
            stride: [1, 0],
            ..u
        },
        Unfold {
            dilation: [0, 2],
            ..u
        },
        Unfold {
            padding: [usize::MAX, 0],
            ..u
        },
        Unfold {
            kernel_size: [usize::MAX, 1],
            dilation: [usize::MAX, 1],
            ..u
        },
    ] {
        assert!(x.unfold(&bad).is_err());
    }
    assert_eq!(gpu.transfer_stats(), start);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn patch_layers_train_in_custom_graph_and_sequential() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(208);
    let proj = Linear::new(7, 40, true, &mut rng)?;
    let split = Unflatten::new(-1, vec![2, 4, 5])?;
    let u = Unfold {
        padding: [1, 1],
        stride: [2, 1],
        ..Unfold::new([3, 2])
    };
    let f = Fold {
        output_size: [4, 5],
        options: u,
    };
    let flat = Flatten::default();
    let head = Linear::new(40, 3, true, &mut rng)?;
    let x = data(&[4, 7])?;
    let labels = [0, 2, 1, 2];
    let expected = {
        let mut g = ForwardGraph::new();
        let a = g.apply_named(g.input(), "projection", &proj)?;
        let a = g.apply(a, &split)?;
        let c = g.apply(a, &u)?;
        let a = g.apply(c, &f)?;
        let a = g.apply(a, &flat)?;
        g.apply_named(a, "head", &head)?;
        g.to_dtype(DType::F32)?;
        let mut fast = gpu.accelerate_graph(&g)?;
        assert!(fast.supports_training());
        assert!(fast.cpu_layers().is_empty());
        let mut opt = Sgd::new(g.parameters(), 0.01)?;
        for _ in 0..3 {
            opt.zero_grad();
            let cost = loss::cross_entropy(&g.forward(&x)?, &labels)?;
            cost.backward()?;
            opt.step()?;
            let actual = fast.train_batch(&x, &labels, 0.01)?;
            assert!((actual - cost.item()?).abs() < 3e-5);
        }
        let expected = g.parameters().iter().map(Tensor::data).collect::<Vec<_>>();
        fast.sync_to_cpu()?;
        for (p, values) in g.parameters().iter().zip(expected) {
            for (v, r) in p.data().iter().zip(values) {
                assert!((*v - r).abs() < 3e-5);
            }
        }
        fast.predict(&x)?
    };
    let seq = Sequential::new()
        .add(proj)
        .add(split)
        .add(u)
        .add(f)
        .add(flat)
        .add(head);
    let mut fast = seq.accelerate(&gpu)?;
    assert_eq!(fast.predict(&x)?.data(), expected.data());
    assert!(fast.train_batch(&x, &labels, 0.01)?.is_finite());
    Ok(())
}
