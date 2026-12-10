use super::{checked_elements, higher::linear_operation};
use crate::{Error, Result, Tensor, is_grad_enabled};
use std::collections::BTreeMap;

fn axis_bins(
    start: f64,
    extent: f64,
    bins: usize,
    ratio: usize,
    limit: usize,
) -> Result<Vec<Vec<(usize, f64)>>> {
    let step = extent / bins as f64;
    let samples = if ratio == 0 {
        step.ceil() as usize
    } else {
        ratio
    };
    checked_elements(&[bins, samples])?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(bins)
        .map_err(|_| Error::InvalidShape("ROI Align grid exceeds capacity".into()))?;
    for bin in 0..bins {
        let mut weights = BTreeMap::new();
        for k in 0..samples {
            let pos = start + (bin as f64 + (k as f64 + 0.5) / samples as f64) * step;
            if pos < -1.0 || pos > limit as f64 {
                continue;
            }
            let pos = pos.clamp(0., (limit - 1) as f64);
            let low = pos.floor() as usize;
            let frac = pos - low as f64;
            *weights.entry(low).or_insert(0.) += (1. - frac) / samples as f64;
            if frac != 0. {
                *weights.entry(low + 1).or_insert(0.) += frac / samples as f64;
            }
        }
        result.push(weights.into_iter().collect());
    }
    Ok(result)
}

/// Average bilinear samples from NCHW features. Each ROI row is
/// `[batch, x1, y1, x2, y2]`. A sampling ratio of zero chooses the grid adaptively.
pub fn roi_align(
    input: &Tensor,
    boxes: &Tensor,
    output_size: [usize; 2],
    spatial_scale: f64,
    sampling_ratio: usize,
    aligned: bool,
) -> Result<Tensor> {
    let shape = input.shape();
    let [batches, channels, h, w] = shape.as_slice() else {
        return Err(Error::InvalidShape(
            "ROI Align requires NCHW features".into(),
        ));
    };
    let [ph, pw] = output_size;
    if !input.dtype().is_floating()
        || boxes.ndim() != 2
        || boxes.shape()[1] != 5
        || boxes.dtype() != input.dtype()
        || *h == 0
        || *w == 0
        || ph == 0
        || pw == 0
        || !spatial_scale.is_finite()
        || spatial_scale <= 0.
    {
        return Err(Error::InvalidArgument(
            "invalid ROI Align boxes, dtype, feature size or scale".into(),
        ));
    }
    let shape = vec![boxes.shape()[0], *channels, ph, pw];
    let count = checked_elements(&shape)?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(count)
        .map_err(|_| Error::InvalidShape("ROI Align output exceeds capacity".into()))?;
    let grad = is_grad_enabled() && input.requires_grad();
    let mut edges = Vec::new();
    let data = input.data();
    for row in boxes.data().as_chunks::<5>().0 {
        let batch = row[0];
        if !row.iter().all(|v| v.is_finite())
            || batch.fract() != 0.
            || batch < 0.
            || batch >= *batches as f64
        {
            return Err(Error::InvalidArgument(
                "invalid coordinates or batch index in ROI".into(),
            ));
        }
        let offset = if aligned { 0.5 } else { 0. };
        let axis = |lo: f64, hi: f64, bins: usize, limit: usize| {
            let start = lo * spatial_scale - offset;
            let extent = (hi * spatial_scale - offset) - start;
            if !start.is_finite() || !extent.is_finite() || extent < 0. {
                return Err(Error::InvalidArgument("invalid scaled ROI extent".into()));
            }
            axis_bins(
                start,
                if aligned { extent } else { extent.max(1.) },
                bins,
                sampling_ratio,
                limit,
            )
        };
        let ys = axis(row[2], row[4], ph, *h)?;
        let xs = axis(row[1], row[3], pw, *w)?;
        for c in 0..*channels {
            let base = (batch as usize * channels + c) * h * w;
            for y in &ys {
                for x in &xs {
                    let mut value = 0.;
                    let mut weights = Vec::new();
                    for &(iy, wy) in y {
                        for &(ix, wx) in x {
                            let i = base + iy * w + ix;
                            let weight = wy * wx;
                            value += weight * data[i];
                            if grad {
                                weights.push((i, weight));
                            }
                        }
                    }
                    output.push(value);
                    if grad {
                        edges.push(weights);
                    }
                }
            }
        }
    }
    if grad {
        linear_operation(input, output, shape, edges)
    } else {
        Tensor::new_with_dtype(output, shape, input.dtype())
    }
}
