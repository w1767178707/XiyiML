use xiyiml::{DType, Result, Tensor, no_grad};

#[test]
fn raw_bits_offsets_and_strides_survive_join() -> Result<()> {
    for half in [true, false] {
        let bits = vec![0x7c23, 0x7f91, 0x8000, 0xfc00, 0x0001, 0];
        let x = if half {
            Tensor::from_f16_bits(bits, [2, 3])?
        } else {
            Tensor::from_bf16_bits(bits, [2, 3])?
        };
        let y = x.narrow(1, 1, 2)?.transpose(0, 1)?;
        let z = Tensor::stack(&[y.clone(), y], 2)?;
        let actual = if half {
            z.data_f16_bits()?
        } else {
            z.data_bf16_bits()?
        };
        assert_eq!(actual, [0x7f91, 0x7f91, 1, 1, 0x8000, 0x8000, 0, 0]);
    }
    let x = Tensor::from_f32_bits(vec![42, 0x7f800031, 0x80000000, 0xffa00031], [4])?;
    let y = Tensor::concat(&[x.narrow(0, 1, 3)?, x.narrow(0, 0, 1)?], 0)?;
    assert_eq!(y.data_f32_bits()?, [0x7f800031, 0x80000000, 0xffa00031, 42]);
    let ints = Tensor::from_i64(vec![i64::MIN, i64::MAX], [2])?;
    let mask = Tensor::from_bool(vec![true, false], [2])?;
    let y = Tensor::stack(&[ints, mask.clone()], 1)?;
    assert_eq!(y.data_i64()?, [i64::MIN, 1, i64::MAX, 0]);
    assert_eq!(
        Tensor::concat(&[mask.clone(), mask], 0)?.data_bool()?,
        [true, false, true, false]
    );
    Ok(())
}

#[test]
fn mixed_precision_stack_uses_direct_parents_and_preserves_higher_gradients() -> Result<()> {
    let x = Tensor::new_with_dtype(vec![1., 2., 3., 4.], vec![2, 2], DType::F32)?;
    x.set_requires_grad(true)?;
    let y = Tensor::parameter(vec![0.5, 0., 2., 3.], vec![2, 2])?;
    for axis in 0..=2 {
        let inputs = [x.clone(), y.clone(), x.clone()];
        let z = Tensor::stack(&inputs, axis)?;
        assert_eq!(z.dtype(), DType::F64);
        assert_eq!(z.graph_node_count(), 3);
        assert!(!no_grad(|| Tensor::stack(&inputs, axis))?.requires_grad());
        let args = [x.clone(), y.clone()];
        let loss = z.square()?.sum()?;
        for graph in [false, true] {
            let grad = loss.gradients(&args, None, graph)?;
            assert_eq!(grad[0].data(), [4., 8., 12., 16.]);
            assert_eq!(grad[1].data(), [1., 0., 4., 6.]);
            if graph {
                assert_eq!(grad[0].dtype(), DType::F32);
                let h = grad[0]
                    .sum()?
                    .gradients(std::slice::from_ref(&x), None, false)?;
                assert_eq!(h[0].data(), [4.; 4]);
            }
        }
    }
    let loss = Tensor::stack(&[x.clone(), y], 0)?.sum()?;
    no_grad(|| x.assign(&[1.; 4]))?;
    assert!(loss.backward().is_err());
    Ok(())
}

#[test]
fn scalar_expanded_empty_and_invalid_joins() -> Result<()> {
    let x = Tensor::parameter(vec![2.], vec![])?;
    let scalars = Tensor::stack(&[x.clone(), x.clone()], 0)?;
    assert_eq!(scalars.shape(), [2]);
    let empty = Tensor::parameter(vec![], vec![3, 0])?;
    let out = Tensor::concat(&[empty.clone(), x.expand(&[3, 2])?, empty.clone()], 1)?;
    assert_eq!(out.data(), [2.; 6]);
    out.sum()?.backward()?;
    assert_eq!(empty.grad(), Some(vec![]));
    assert_eq!(x.grad(), Some(vec![6.]));
    assert_eq!(
        Tensor::stack(&[empty.clone(), empty.clone()], 1)?.shape(),
        [3, 2, 0]
    );
    assert!(Tensor::stack(&[x.clone(), empty], 1).is_err());
    assert!(Tensor::stack(std::slice::from_ref(&x), 1).is_err());
    assert!(Tensor::concat(&[x], 0).is_err());
    assert!(Tensor::concat(&[], 0).is_err());
    assert!(Tensor::stack(&[Tensor::new(vec![1.], vec![1; 32])?], 0).is_err());
    Ok(())
}

#[test]
fn unused_integer_input_does_not_cast_its_cotangent() -> Result<()> {
    let x = Tensor::parameter(vec![1.], [1])?;
    let i = Tensor::from_i64(vec![7], [1])?;
    let seed = Tensor::new(vec![1., 1e24], [2])?;
    for y in [
        Tensor::concat(&[x.clone(), i.clone()], 0)?,
        Tensor::stack(&[x.clone(), i], 0)?.reshape(&[2])?,
    ] {
        for graph in [false, true] {
            let dx = y.gradients(std::slice::from_ref(&x), Some(&seed), graph)?;
            assert_eq!(dx[0].data(), [1.]);
        }
    }
    Ok(())
}

#[test]
fn repeated_large_joins_preserve_views_and_overwrite_reused_storage() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let width = 131_072 / dtype.element_size();
        let frames = |base: f64| {
            (0..8)
                .map(|i| Tensor::full(&[width], base + i as f64, dtype))
                .collect::<Result<Vec<_>>>()
        };
        let kept = Tensor::stack(&frames(1.)?, 0)?.narrow(0, 3, 1)?.detach();
        for base in [10., 20., 30.] {
            let x = frames(base)?;
            let joined = Tensor::stack(&x, 1)?;
            for row in joined.data().as_chunks::<8>().0 {
                for (i, &v) in row.iter().enumerate() {
                    assert_eq!(v, base + i as f64);
                }
            }
            drop(joined);
            let flat = Tensor::concat(&x, 0)?;
            for (i, row) in flat.data().chunks_exact(width).enumerate() {
                assert!(row.iter().all(|&v| v == base + i as f64));
            }
            assert!(kept.data().iter().all(|&v| v == 4.));
        }
    }
    Ok(())
}

#[test]
fn retained_join_and_shared_branches_keep_seed_and_gradient_order() -> Result<()> {
    use std::{cell::RefCell, rc::Rc};
    let a = Tensor::parameter(vec![2., 3.], [2])?;
    let b = Tensor::parameter(vec![5., 7.], [2])?;
    let order = Rc::new(RefCell::new(Vec::new()));
    for (i, x) in [&a, &b].iter().enumerate() {
        let order = order.clone();
        x.register_post_accumulate_grad_hook(move || order.borrow_mut().push(i))?;
    }
    let shared = a.mul(&b)?;
    let deeper = shared.add(&a)?;
    let out = Tensor::stack(&[shared.clone(), deeper.clone(), shared.clone()], 1)?;
    out.retain_grad();
    shared.retain_grad();
    let seed = [-0., 2., 1., 3., -4., 7.];
    for i in [1., 2.] {
        out.backward_with_grad(&seed)?;
        assert_eq!(
            out.grad()
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>(),
            seed.map(f64::to_bits)
        );
        assert_eq!(shared.grad().unwrap(), [3., 6.]);
        assert!(deeper.grad().is_none());
        assert_eq!(a.grad().unwrap(), [17. * i, 38. * i]);
        assert_eq!(b.grad().unwrap(), [6. * i, 18. * i]);
    }
    assert_eq!(*order.borrow(), [0, 1, 0, 1]);
    Ok(())
}

#[test]
fn alternating_large_leaf_gradients_handle_shared_inputs_and_shape_changes() -> Result<()> {
    for rows in [2, 4, 3, 2] {
        let n = rows * 1024;
        let a = Tensor::parameter(vec![1.; n], [rows, 1024])?;
        let b = Tensor::parameter(vec![2.; n], [rows, 1024])?;
        let c = Tensor::parameter(vec![3.; n], [rows, 1024])?;
        for axis in [0, 1, 2, 1] {
            for x in [&a, &b, &c] {
                x.zero_grad();
                assert!(x.grad().is_none());
            }
            let out = Tensor::stack(&[a.clone(), b.clone(), c.clone(), a.clone()], axis)?;
            let seed = (0..4 * n).map(|i| i as f64 - 83.).collect::<Vec<_>>();
            out.backward_with_grad(&seed)?;
            let width = [n, 1024, 1][axis];
            for (j, x) in [&a, &b, &c].into_iter().enumerate() {
                let grad = x.grad().unwrap();
                assert_eq!(grad.len(), n);
                for (i, &v) in grad.iter().enumerate() {
                    let p = (i / width * 4 + j) * width + i % width;
                    let extra = if j == 0 { seed[p + 3 * width] } else { 0. };
                    assert_eq!(v, seed[p] + extra);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn recycled_joins_keep_thread_local_profiler_accounting_across_dtypes() {
    use xiyiml::profiler::{Profiler, ProfilerOptions};
    let workers = (0..3)
        .map(|i| {
            std::thread::spawn(move || {
                let value = (i + 1) as f64;
                let a = Tensor::full(&[32_768], value, DType::F32).unwrap();
                let b = Tensor::full(&[32_768], -value, DType::F64).unwrap();
                let p = Profiler::start(ProfilerOptions::default()).unwrap();
                for _ in 0..8 {
                    for x in [&a, &a, &b, &b] {
                        let y = Tensor::stack(&[x.clone(), x.clone()], 0).unwrap();
                        assert_eq!(y.dtype(), x.dtype());
                        let expected = if x.dtype() == DType::F32 {
                            value
                        } else {
                            -value
                        };
                        assert!(y.data().iter().all(|&v| v == expected));
                    }
                }
                let memory = p.finish().memory;
                assert_eq!(memory.storage_allocations, 32);
                assert_eq!(memory.allocated_bytes, 16 * 65_536 * (4 + 8));
                assert_eq!(memory.freed_bytes, memory.allocated_bytes);
                assert_eq!(memory.live_bytes, 0);
                assert_eq!(memory.peak_live_bytes, 65_536 * 8);
            })
        })
        .collect::<Vec<_>>();
    for worker in workers {
        worker.join().unwrap();
    }
}

#[test]
fn large_join_higher_gradients_are_functional_and_leaf_hooks_fire_once() -> Result<()> {
    use std::{cell::Cell, rc::Rc};
    let x = Tensor::full(&[2, 2048], 0.25, DType::F32)?;
    x.set_requires_grad(true)?;
    let calls = Rc::new(Cell::new(0));
    let counter = calls.clone();
    x.register_post_accumulate_grad_hook(move || counter.set(counter.get() + 1))?;
    for axis in [1, 0, 2] {
        x.zero_grad();
        let n = calls.get();
        let loss = Tensor::stack(&[x.clone(), x.clone()], axis)?
            .square()?
            .sum()?;
        let grad = loss.gradients(std::slice::from_ref(&x), None, true)?;
        assert_eq!(grad[0].dtype(), DType::F32);
        assert_eq!(grad[0].data(), vec![1.; 4096]);
        let h = grad[0]
            .sum()?
            .gradients(std::slice::from_ref(&x), None, false)?;
        assert_eq!(h[0].data(), vec![4.; 4096]);
        assert_eq!(calls.get(), n);
        assert!(x.grad().is_none());
        loss.backward()?;
        assert_eq!(x.grad().unwrap(), grad[0].data());
        assert_eq!(calls.get(), n + 1);
    }
    Ok(())
}
