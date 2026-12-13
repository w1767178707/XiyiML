use std::cell::Cell;
use xiyiml::{
    DType, Result, Tensor, func,
    nn::{self, Module},
    random::Rng,
    snn::memopt::*,
};

#[test]
fn lossless_codecs_on_strided_and_sparse_inputs() -> Result<()> {
    let x =
        Tensor::new((0..33).map(|i| f64::from(i % 3 == 0)).collect(), [3, 11])?.transpose(0, 1)?;
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let x = x.to_dtype(dtype)?;
        for method in [
            Compression::Boolean,
            Compression::Uint8,
            Compression::Bit,
            Compression::Sparse,
            Compression::Auto,
            Compression::Dense,
        ] {
            let c = CompressedActivation::compress(&x, method)?;
            let y = c.decompress()?;
            assert_eq!(x.shape(), y.shape());
            assert_eq!(x.data(), y.data());
            assert_eq!(dtype, y.dtype());
            if matches!(method, Compression::Bit | Compression::Auto) {
                assert_eq!(c.payload_bytes(), 5);
            }
        }
    }
    let x = Tensor::zeros(&[1025])?;
    let c = CompressedActivation::compress(&x, Compression::Auto)?;
    assert_eq!(c.method(), Compression::Sparse);
    assert_eq!(c.payload_bytes(), 0);
    assert_eq!(c.decompress()?.data(), x.data());
    let mixed = Tensor::new(vec![0., 1., 255.], [3])?;
    assert!(CompressedActivation::compress(&mixed, Compression::Bit).is_err());
    let c = CompressedActivation::compress(&mixed, Compression::Auto)?;
    assert_eq!(c.method(), Compression::Uint8);
    assert_eq!(c.decompress()?.data(), mixed.data());
    for v in [-0., 0.01, 256., -1., f64::INFINITY, f64::NAN] {
        let x = Tensor::scalar(v);
        assert!(CompressedActivation::compress(&x, Compression::Uint8).is_err());
        assert_eq!(
            CompressedActivation::compress(&x, Compression::Auto)?
                .decompress()?
                .data()[0]
                .to_bits(),
            v.to_bits()
        );
    }
    Ok(())
}

#[test]
fn compressed_replay_detects_mutation_and_preserves_second_derivatives() -> Result<()> {
    for v in [0., 1., 9., -0.125] {
        let x = Tensor::parameter(vec![v; 129], [129])?;
        let y = checkpoint(std::slice::from_ref(&x), |p| p[0].powf(2.))?.sum()?;
        let grad = y.gradients(std::slice::from_ref(&x), None, true)?.remove(0);
        assert_eq!(grad.data(), vec![2. * v; 129]);
        grad.sum()?.backward()?;
        assert_eq!(x.grad().unwrap(), vec![2.; 129]);
        let called = Cell::new(false);
        let changed = checkpoint(std::slice::from_ref(&x), move |p| {
            p[0].add_scalar(if called.replace(true) { 1. } else { 0. })
        })?;
        assert!(changed.sum()?.backward().is_err());
    }
    Ok(())
}

#[test]
fn optimized_module_obeys_parameter_replacements() -> Result<()> {
    let m = optimize_memory(nn::Linear::new(3, 2, false, &mut Rng::new(8))?);
    let x = Tensor::ones(&[4, 3])?;
    let weight = Tensor::parameter(vec![1.; 6], [2, 3])?;
    let y = func::functional_call(&m, &[("weight".into(), weight.clone())].into(), &x, true)?;
    assert_eq!(y.data(), vec![3.; 8]);
    y.sum()?.backward()?;
    assert_eq!(weight.grad().unwrap(), vec![4.; 6]);
    assert!(m.parameters()[0].grad().is_none());
    Ok(())
}

#[test]
fn checkpoint_chunks_keep_parameter_and_boundary_state_gradients() -> Result<()> {
    fn scan(x: &Tensor, initial: &Tensor, p: &[Tensor]) -> Result<(Tensor, Tensor)> {
        let mut state = initial.clone();
        let mut out = Vec::new();
        for t in 0..x.shape()[0] {
            state = state.mul(&p[0])?.add(&x.select(0, t as isize)?)?.tanh()?;
            out.push(state.clone());
        }
        Ok((Tensor::stack(&out, 0)?, state))
    }
    let x = Tensor::parameter((0..30).map(|i| (i as f64 - 14.) / 23.).collect(), [15, 2])?;
    let h = Tensor::parameter(vec![0.2, 0.1], [2])?;
    let p = Tensor::parameter(vec![0.4, 0.7], [2])?;
    let leaves = [x.clone(), h.clone(), p.clone()];
    let evaluate = |(y, s): (Tensor, Tensor)| {
        y.powf(2.)?
            .sum()?
            .add(&s.sum()?)?
            .gradients(&leaves, None, false)
    };
    let full = evaluate(scan(&x, &h, std::slice::from_ref(&p))?)?;
    for n in [1, 4, 15, 64] {
        let recomputed = evaluate(checkpoint_sequence(
            &x,
            &h,
            std::slice::from_ref(&p),
            n,
            scan,
        )?)?;
        for (a, b) in recomputed.iter().zip(&full) {
            for (u, v) in a.data().iter().zip(b.data()) {
                assert!((u - v).abs() < 1e-12);
            }
        }
    }
    assert!(checkpoint_sequence(&x, &h, &[], 0, scan).is_err());
    assert!(checkpoint_sequence(&x, &h, &[], 3, |x, _, _| Ok((x.clone(), x.clone()))).is_err());
    Ok(())
}
