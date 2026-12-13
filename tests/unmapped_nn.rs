use xiyiml::{DType, Result, Tensor, func, nn::*, random::Rng};

#[path = "unmapped_nn/lazy.rs"]
mod lazy;
#[path = "unmapped_nn/modules.rs"]
mod modules;
#[path = "unmapped_nn/spatial.rs"]
mod spatial;

fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &e) in actual.iter().zip(expected) {
        assert!((a - e).abs() <= tolerance, "{a} differs from {e}");
    }
}

fn spatial_shape(dims: usize, width: usize) -> Vec<usize> {
    let mut shape = vec![1; dims + 2];
    *shape.last_mut().unwrap() = width;
    shape
}
