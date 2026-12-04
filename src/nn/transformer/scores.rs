use crate::{DType, Result, Tensor};

/// Scaling has a constant derivative. Keep only row dimensions and the
/// optional diagonal for its backward, including for a causal score matrix.
pub(super) fn scale_scores(input: &Tensor, scale: f64, offset: Option<isize>) -> Result<Tensor> {
    let shape = input.shape();
    let rows = shape[shape.len() - 2];
    let cols = shape[shape.len() - 1];
    let transform = move |values: &mut [f64], blocked: f64| {
        if let Some(offset) = offset {
            for (i, row) in values.chunks_mut(cols.max(1)).enumerate() {
                let keep =
                    ((i % rows) as i128 + offset as i128 + 1).clamp(0, cols as i128) as usize;
                for x in &mut row[..keep] {
                    *x *= scale;
                }
                row[keep..].fill(blocked);
            }
        } else {
            for x in values {
                *x *= scale;
            }
        }
    };
    let mut data = input.data();
    transform(&mut data, f64::NEG_INFINITY);
    Tensor::operation_with_graph(
        data,
        shape,
        vec![input.clone()],
        move |g| {
            let mut dx = g.to_vec();
            transform(&mut dx, 0.);
            Ok(vec![dx])
        },
        move |g| {
            Ok(vec![if let Some(offset) = offset {
                g.tril(offset)?.scale(scale)?
            } else {
                g.scale(scale)?
            }])
        },
    )
}

// Reading K in its natural [key, feature] layout also lets the backward
// update dK directly, avoiding a materialized transpose in each direction.
pub(super) fn try_query_key(q: &Tensor, k: &Tensor) -> Option<Result<Tensor>> {
    let qs = q.shape();
    let ks = k.shape();
    let rank = qs.len();
    if !matches!(q.dtype(), DType::F32 | DType::F64)
        || crate::amp::is_autocast_enabled()
        || rank != ks.len()
        || qs[..rank - 2] != ks[..rank - 2]
        || qs.contains(&0)
        || ks.contains(&0)
    {
        return None;
    }
    let (rows, cols, dim) = (qs[rank - 2], ks[rank - 2], qs[rank - 1]);
    // Larger products already have a threaded, contiguous RHS matmul path.
    if rows.saturating_mul(cols).saturating_mul(q.numel() / rows) >= 262_144 {
        return None;
    }
    Some((|| {
        let mut shape = qs;
        shape[rank - 1] = cols;
        let mut data = vec![0.; crate::nn::checked_elements(&shape)?];
        let (queries, keys) = (q.data(), k.data());
        for ((query, key), head) in queries
            .chunks_exact(rows * dim)
            .zip(keys.chunks_exact(cols * dim))
            .zip(data.chunks_exact_mut(rows * cols))
        {
            for (row, out) in query.chunks_exact(dim).zip(head.chunks_exact_mut(cols)) {
                dot_rows(row, key, out);
            }
        }
        if !crate::is_grad_enabled() || (!q.requires_grad() && !k.requires_grad()) {
            return Tensor::new_with_dtype(data, shape, q.dtype());
        }
        let (graph_q, graph_k) = (q.clone(), k.clone());
        Tensor::operation_with_graph(
            data,
            shape,
            vec![q.clone(), k.clone()],
            move |grad| {
                let mut dq = vec![0.; queries.len()];
                let mut dk = vec![0.; keys.len()];
                for batch in 0..queries.len() / (rows * dim) {
                    let qr = batch * rows * dim..(batch + 1) * rows * dim;
                    let kr = batch * cols * dim..(batch + 1) * cols * dim;
                    let keys = &keys[kr.clone()];
                    let dk = &mut dk[kr];
                    let grad = &grad[batch * rows * cols..(batch + 1) * rows * cols];
                    for ((q, dq), g) in queries[qr.clone()]
                        .chunks_exact(dim)
                        .zip(dq[qr].chunks_exact_mut(dim))
                        .zip(grad.chunks_exact(cols))
                    {
                        for ((&g, k), dk) in g
                            .iter()
                            .zip(keys.chunks_exact(dim))
                            .zip(dk.chunks_exact_mut(dim))
                        {
                            add_scaled(dq, k, g);
                            add_scaled(dk, q, g);
                        }
                    }
                }
                Ok(vec![dq, dk])
            },
            move |g| {
                Ok(vec![
                    g.matmul(&graph_k)?,
                    g.transpose_dim(-2, -1)?.matmul(&graph_q)?,
                ])
            },
        )
    })())
}

pub(super) fn dot_rows(query: &[f64], keys: &[f64], out: &mut [f64]) {
    fn fixed<const D: usize>(q: &[f64; D], keys: &[f64], out: &mut [f64]) {
        for (s, k) in out.iter_mut().zip(keys.as_chunks::<D>().0) {
            *s = q.iter().zip(k).fold(0., |s, (&x, &y)| s + x * y);
        }
    }
    match query.len() {
        8 => fixed::<8>(query.try_into().unwrap(), keys, out),
        16 => fixed::<16>(query.try_into().unwrap(), keys, out),
        32 => fixed::<32>(query.try_into().unwrap(), keys, out),
        64 => fixed::<64>(query.try_into().unwrap(), keys, out),
        dim => {
            for (s, k) in out.iter_mut().zip(keys.chunks_exact(dim)) {
                *s = query.iter().zip(k).fold(0., |s, (&x, &y)| s + x * y);
            }
        }
    }
}

#[inline]
pub(super) fn add_scaled(out: &mut [f64], values: &[f64], scale: f64) {
    for (o, &x) in out.iter_mut().zip(values) {
        *o += scale * x;
    }
}
