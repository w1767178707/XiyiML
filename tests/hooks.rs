use std::{cell::Cell, rc::Rc};
use xiyiml::{Result, Tensor};
#[test]
fn hooks_run_after_all_commits_can_be_removed_and_skip_functional_gradients() -> Result<()> {
    let x = Tensor::parameter(vec![2.], vec![])?;
    let y = Tensor::parameter(vec![3.], vec![])?;
    let count = Rc::new(Cell::new(0));
    let callback_count = count.clone();
    let other = y.clone();
    let handle = x.register_post_accumulate_grad_hook(move || {
        assert!(other.grad().is_some());
        callback_count.set(callback_count.get() + 1);
    })?;
    let output = x.square()?.add(&y.square()?)?;
    output.gradients(std::slice::from_ref(&x), None, false)?;
    assert_eq!(count.get(), 0);
    output.backward()?;
    assert_eq!(count.get(), 1);
    handle.remove();
    output.backward()?;
    assert_eq!(count.get(), 1);
    Ok(())
}
#[test]
fn failed_backward_has_no_hooks_or_partial_gradients_and_empty_leaves_fire() -> Result<()> {
    let x = Tensor::parameter(vec![], vec![0])?;
    let count = Rc::new(Cell::new(0));
    let c = count.clone();
    x.register_post_accumulate_grad_hook(move || c.set(c.get() + 1))?;
    let bad = Tensor::operation(vec![0.], vec![], vec![x.clone()], |_| Ok(vec![vec![1.]]))?;
    assert!(bad.backward().is_err());
    assert_eq!(count.get(), 0);
    assert!(x.grad().is_none());
    x.sum()?.backward()?;
    assert_eq!(count.get(), 1);
    assert_eq!(x.grad(), Some(vec![]));
    assert!(
        x.square()?
            .register_post_accumulate_grad_hook(|| {})
            .is_err()
    );
    assert!(
        Tensor::scalar(1.)
            .register_post_accumulate_grad_hook(|| {})
            .is_err()
    );
    Ok(())
}
