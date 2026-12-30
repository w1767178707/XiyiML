//! Differentiable adjoints for reference spatial kernels. Numeric first-order
//! paths retain their direct loops; graph VJPs use exact gather/scatter algebra.
use crate::{Result, Tensor};

pub(super) type Edges = Vec<Vec<(usize, f64)>>;

pub(super) fn scatter_sum(source: &Tensor, indices: &[usize], shape: &[usize]) -> Result<Tensor> {
    let size = shape.iter().product::<usize>();
    let indices = Tensor::from_i64(
        indices.iter().map(|&i| i as i64).collect(),
        vec![indices.len()],
    )?;
    Tensor::full(&[size], 0.0, source.dtype())?
        .scatter_add(0, &indices, &source.flatten()?)?
        .reshape(shape)
}

/// Adjoint of `output[y] = sum(weight * input[x])`. Fixed max-pool selections
/// are represented by a single edge; their selected subgradient has zero Hessian.
pub(super) fn linear_adjoint(g: &Tensor, edges: &Edges, input_shape: &[usize]) -> Result<Tensor> {
    let mut outputs = Vec::new();
    let mut inputs = Vec::new();
    let mut coefficients = Vec::new();
    for (output, row) in edges.iter().enumerate() {
        for &(input, coefficient) in row {
            outputs.push(output);
            inputs.push(input);
            coefficients.push(coefficient);
        }
    }
    let n = coefficients.len();
    let values = g
        .flatten()?
        .index_select(0, &outputs)?
        .mul(&Tensor::new_with_dtype(coefficients, vec![n], g.dtype())?)?;
    scatter_sum(&values, &inputs, input_shape)
}

pub(super) fn linear_operation(
    input: &Tensor,
    values: Vec<f64>,
    shape: Vec<usize>,
    edges: Edges,
) -> Result<Tensor> {
    let size = input.numel();
    let input_shape = input.shape();
    let edges = std::rc::Rc::new(edges);
    let numeric_edges = edges.clone();
    Tensor::operation_with_graph(
        values,
        shape,
        vec![input.clone()],
        move |g| {
            let mut dx = vec![0.0; size];
            for (&value, row) in g.iter().zip(numeric_edges.iter()) {
                for &(index, coefficient) in row {
                    dx[index] += value * coefficient;
                }
            }
            Ok(vec![dx])
        },
        move |g| Ok(vec![linear_adjoint(g, &edges, &input_shape)?]),
    )
}

/// Replay a reference expression only when a differentiable VJP is requested.
/// A fresh view per slot isolates partial derivatives even for f(x, x) or
/// f(x, g(x)). The outer traversal accumulates those contributions once.
pub(super) fn replay_vjp(
    parents: &[Tensor],
    seed: &Tensor,
    expression: impl FnOnce(&[Tensor]) -> Result<Tensor>,
) -> Result<Vec<Option<Tensor>>> {
    let slots = parents
        .iter()
        .map(|x| x.reshape(x.shape_ref()))
        .collect::<Result<Vec<_>>>()?;
    let active: Vec<_> = slots
        .iter()
        .filter(|v| v.requires_grad())
        .cloned()
        .collect();
    let out = expression(&slots)?;
    let mut gradients = out.local_gradients(&active, seed, true)?.into_iter();
    Ok(slots
        .iter()
        .map(|v| {
            if v.requires_grad() {
                gradients.next().flatten()
            } else {
                None
            }
        })
        .collect())
}
