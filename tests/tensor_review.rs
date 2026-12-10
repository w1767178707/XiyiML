//! Independent regression cases for aliasing, exact discrete values and derivatives.
use xiyiml::{DType, Result, Tensor};

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() <= 1e-10 * (1.0 + b.abs()), "{a} != {b}");
    }
}

#[test]
fn functional_gradients_can_request_both_ancestor_and_intermediate() -> Result<()> {
    let x = Tensor::parameter(vec![2.0], vec![])?;
    let intermediate = x.square()?;
    let output = intermediate.powf(3.0)?;
    for graph in [false, true] {
        let gradients = output.gradients(&[x.clone(), intermediate.clone()], None, graph)?;
        close(&gradients[0].data(), &[192.0]);
        close(&gradients[1].data(), &[48.0]);
    }
    assert!(x.grad().is_none());
    assert!(intermediate.grad().is_none());
    Ok(())
}

#[test]
fn affine_hessian_is_zero_and_empty_jacobian_keeps_full_shape() -> Result<()> {
    let x = Tensor::parameter(vec![0.2, 0.5], vec![2])?;
    let value = x.scale(3.0)?.add_scalar(4.0)?.sum()?;
    let hessian = value.hessian(&x)?;
    assert_eq!(hessian.shape(), [2, 2]);
    close(&hessian.data(), &[0.0; 4]);
    let empty = Tensor::parameter(vec![], vec![0, 3])?;
    let output = empty.square()?;
    let jacobian = output.jacobian(&empty, false)?;
    assert_eq!(jacobian.shape(), [0, 3, 0, 3]);
    assert_eq!(jacobian.numel(), 0);
    Ok(())
}

#[test]
fn third_derivative_and_differentiable_vjp_seed_are_correct() -> Result<()> {
    let x = Tensor::parameter(vec![2.0], vec![])?;
    let mut output = x.powf(4.0)?;
    for (expected, graph) in [(32.0, true), (48.0, true), (48.0, false)] {
        output = output
            .gradients(std::slice::from_ref(&x), None, graph)?
            .remove(0);
        close(&output.data(), &[expected]);
    }
    let vector = Tensor::parameter(vec![1.0, 2.0], vec![2])?;
    let seed = Tensor::parameter(vec![3.0, 4.0], vec![2])?;
    let first = vector
        .square()?
        .gradients(std::slice::from_ref(&vector), Some(&seed), true)?
        .remove(0);
    close(&first.data(), &[6.0, 16.0]);
    let seed_gradient = first
        .sum()?
        .gradients(std::slice::from_ref(&seed), None, false)?;
    close(&seed_gradient[0].data(), &[2.0, 4.0]);
    Ok(())
}

#[test]
fn mixed_broadcast_second_derivative_sums_the_correct_axes() -> Result<()> {
    let x = Tensor::parameter(vec![1.0, 2.0], vec![2, 1])?;
    let weights = Tensor::parameter(vec![3.0, 4.0, 5.0], vec![1, 3])?;
    let output = x.mul(&weights)?.square()?.sum()?;
    let first = output.gradients(&[x.clone(), weights.clone()], None, true)?;
    close(&first[0].data(), &[100.0, 200.0]);
    close(&first[1].data(), &[30.0, 40.0, 50.0]);
    let mixed = first[0]
        .sum()?
        .gradients(std::slice::from_ref(&weights), None, false)?;
    close(&mixed[0].data(), &[36.0, 48.0, 60.0]);
    Ok(())
}

#[test]
fn detached_strided_mutation_invalidates_the_entire_old_graph() -> Result<()> {
    let x = Tensor::parameter(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3])?;
    let value = x.transpose(0, 1)?.narrow(0, 1, 2)?.square()?.sum()?;
    let mutator = x.detach().transpose(0, 1)?.narrow(0, 1, 1)?;
    mutator.assign(&[10.0, 20.0])?;
    assert_eq!(x.data(), [1.0, 10.0, 3.0, 4.0, 20.0, 6.0]);
    assert!(value.backward().is_err());
    assert!(x.grad().is_none());
    assert!(
        value
            .gradients(std::slice::from_ref(&x), None, true)
            .is_err()
    );
    let fresh = x.square()?.sum()?;
    fresh.backward()?;
    close(&x.grad().unwrap(), &[2.0, 20.0, 6.0, 8.0, 40.0, 12.0]);
    Ok(())
}

#[test]
fn overlapping_assignment_snapshots_before_writing_and_dtype_mutation_versions_aliases()
-> Result<()> {
    let x = Tensor::from_i64(vec![i64::MAX, 2, 3, i64::MIN], vec![2, 2])?;
    x.assign_tensor(&x.transpose(0, 1)?)?;
    assert_eq!(x.data_i64()?, [i64::MAX, 3, 2, i64::MIN]);
    let parameter = Tensor::parameter(vec![0.1, 0.2], vec![2])?;
    let alias = parameter.detach();
    let output = parameter.square()?.sum()?;
    alias.to_dtype_in_place(DType::F32)?;
    assert_eq!(parameter.dtype(), DType::F32);
    assert!(output.backward().is_err());
    assert!(parameter.grad().is_none());
    Ok(())
}

#[test]
fn repeated_gather_from_transposed_input_scatter_adds_in_logical_order() -> Result<()> {
    let x = Tensor::parameter(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3])?;
    let indices = Tensor::from_i64(vec![1, 1, 0, 0, 1, 0], vec![3, 2])?;
    let output = x.transpose(0, 1)?.gather(-1, &indices)?;
    close(&output.data(), &[4.0, 4.0, 2.0, 2.0, 6.0, 3.0]);
    output.sum()?.backward()?;
    close(&x.grad().unwrap(), &[0.0, 2.0, 1.0, 2.0, 0.0, 1.0]);
    Ok(())
}

#[test]
fn integer_selection_concatenation_and_arithmetic_preserve_full_64_bits() -> Result<()> {
    let high = 9_007_199_254_740_993i64;
    let x = Tensor::from_i64(vec![high, i64::MAX, -high, i64::MIN], vec![2, 2])?;
    let selected = x.transpose(0, 1)?.index_select(1, &[1, 0, 1])?;
    assert_eq!(
        selected.data_i64()?,
        [-high, high, -high, i64::MIN, i64::MAX, i64::MIN]
    );
    let concatenated = Tensor::concat(&[x.narrow(0, 0, 1)?, x.narrow(0, 1, 1)?], 0)?;
    assert_eq!(concatenated.data_i64()?, x.data_i64()?);
    let increment = Tensor::from_i64(vec![1], vec![])?;
    assert_eq!(
        x.add(&increment)?.data_i64()?,
        [high + 1, i64::MIN, -high + 1, i64::MIN + 1]
    );
    assert!(x.set_requires_grad(true).is_err());
    Ok(())
}

#[test]
fn large_integer_comparisons_and_where_do_not_round_through_float() -> Result<()> {
    let high = 9_007_199_254_740_992i64;
    let x = Tensor::from_i64(vec![high, high + 1, i64::MAX], vec![3])?;
    let y = Tensor::from_i64(vec![high + 1, high, i64::MAX - 1], vec![3])?;
    assert_eq!(x.eq_tensor(&y)?.data_bool()?, [false, false, false]);
    assert_eq!(x.lt(&y)?.data_bool()?, [true, false, false]);
    assert_eq!(x.gt(&y)?.data_bool()?, [false, true, true]);
    let mask = Tensor::from_bool(vec![true, false, true], vec![3])?;
    assert_eq!(
        Tensor::where_cond(&mask, &x, &y)?.data_i64()?,
        [high, high, i64::MAX]
    );
    Ok(())
}

#[test]
fn integer_axis_reductions_and_rankings_are_exact_above_float_precision() -> Result<()> {
    let high = 9_007_199_254_740_992i64;
    let x = Tensor::from_i64(vec![high, 1], vec![1, 2])?;
    assert_eq!(x.sum_dim(-1, false)?.data_i64()?, [high + 1]);
    assert_eq!(x.cumsum(-1)?.data_i64()?, [high, high + 1]);
    let input = Tensor::from_i64(vec![high, high + 1, high - 1], vec![3])?;
    let (values, indices) = input.topk(1, 0, true)?;
    assert_eq!(values.data_i64()?, [high + 1]);
    assert_eq!(indices.data_i64()?, [1]);
    let boolean = Tensor::from_bool(vec![true, true, false, true], vec![2, 2])?;
    let summed = boolean.sum_dim(1, false)?;
    assert_eq!(summed.dtype(), DType::I64);
    assert_eq!(summed.data_i64()?, [2, 1]);
    Ok(())
}

#[test]
fn empty_backward_and_zero_length_contractions_remain_differentiable() -> Result<()> {
    let x = Tensor::parameter(vec![], vec![0, 3])?;
    x.sum()?.backward()?;
    assert_eq!(x.grad(), Some(vec![]));
    let a = Tensor::parameter(vec![], vec![2, 0])?;
    let b = Tensor::parameter(vec![], vec![0, 3])?;
    let output = a.matmul(&b)?;
    assert_eq!(output.shape(), [2, 3]);
    close(&output.data(), &[0.0; 6]);
    output.sum()?.backward()?;
    assert_eq!(a.grad(), Some(vec![]));
    assert_eq!(b.grad(), Some(vec![]));
    assert_eq!(x.softmax_dim(-1)?.shape(), [0, 3]);
    Ok(())
}

#[test]
fn long_graph_with_parent_capturing_derivative_closures_drops_iteratively() -> Result<()> {
    let x = Tensor::parameter(vec![0.5], vec![])?;
    let mut output = x.clone();
    for _ in 0..20_000 {
        output = output.powf(1.0)?;
    }
    output.backward()?;
    close(&x.grad().unwrap(), &[1.0]);
    drop(output);
    Ok(())
}

#[test]
fn dtype_cast_truncates_finite_floats_and_preserves_higher_order_float_graphs() -> Result<()> {
    let values = Tensor::new(vec![1.9, -1.9, 0.0], vec![3])?;
    assert_eq!(values.to_dtype(DType::I64)?.data_i64()?, [1, -1, 0]);
    let x = Tensor::parameter(vec![0.25, 0.75], vec![2])?;
    let output = x.to_dtype(DType::F32)?.square()?.sum()?;
    let first = output
        .gradients(std::slice::from_ref(&x), None, true)?
        .remove(0);
    assert_eq!(first.dtype(), DType::F64);
    close(&first.data(), &[0.5, 1.5]);
    close(
        &first
            .sum()?
            .gradients(std::slice::from_ref(&x), None, false)?[0]
            .data(),
        &[2.0, 2.0],
    );
    Ok(())
}

#[test]
fn integer_extrema_and_argmax_preserve_distinctions_above_two_to_53() -> Result<()> {
    let high = 9_007_199_254_740_992i64;
    let input = Tensor::from_i64(vec![high, high + 1, high - 1], vec![3])?;
    assert_eq!(input.argmax(0)?, [1]);
    assert_eq!(input.amax(0, false)?.data_i64()?, [high + 1]);
    assert_eq!(input.amin(0, false)?.data_i64()?, [high - 1]);
    Ok(())
}

#[test]
fn functional_gradient_rejects_extra_custom_kernel_contributions() -> Result<()> {
    let x = Tensor::parameter(vec![2.0], vec![])?;
    let invalid = Tensor::operation(vec![4.0], vec![], vec![x.clone()], |_| {
        Ok(vec![vec![1.0], vec![999.0]])
    })?;
    assert!(
        invalid
            .gradients(std::slice::from_ref(&x), None, false)
            .is_err()
    );
    assert!(invalid.backward().is_err());
    assert!(x.grad().is_none());
    Ok(())
}

#[test]
fn logsumexp_handles_empty_and_infinite_reduction_rows() -> Result<()> {
    let empty = Tensor::zeros(&[2, 0])?;
    let reduced = empty.logsumexp(1, false)?;
    assert_eq!(reduced.shape(), [2]);
    assert_eq!(reduced.data(), [f64::NEG_INFINITY; 2]);
    let rows = Tensor::new(
        vec![f64::NEG_INFINITY, f64::NEG_INFINITY, f64::INFINITY, 1.0],
        vec![2, 2],
    )?;
    assert_eq!(
        rows.logsumexp(-1, false)?.data(),
        [f64::NEG_INFINITY, f64::INFINITY]
    );
    Ok(())
}

#[test]
fn zero_norm_and_constant_standard_deviation_have_zero_gradients() -> Result<()> {
    let zero = Tensor::parameter(vec![0.0; 3], vec![3])?;
    let norm = zero.norm(2.0, 0, false)?;
    close(&norm.data(), &[0.0]);
    norm.backward()?;
    close(&zero.grad().unwrap(), &[0.0; 3]);
    let constant = Tensor::parameter(vec![2.0; 3], vec![3])?;
    let deviation = constant.std_dim(0, 1, false)?;
    close(&deviation.data(), &[0.0]);
    deviation.backward()?;
    close(&constant.grad().unwrap(), &[0.0; 3]);
    Ok(())
}

#[test]
fn detached_alias_cannot_turn_a_trainable_shared_parameter_into_integer_storage() -> Result<()> {
    let parameter = Tensor::parameter(vec![1.0, 2.0], vec![2])?;
    let detached = parameter.detach();
    assert!(detached.to_dtype_in_place(DType::I64).is_err());
    assert_eq!(parameter.dtype(), DType::F64);
    assert!(parameter.requires_grad());
    assert_eq!(parameter.data(), [1.0, 2.0]);
    Ok(())
}
