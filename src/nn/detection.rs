//! Axis-aligned bounding boxes for CPU object detection.
use crate::{DType, Error, Result, Tensor};

/// Binary focal loss for independent classes. Set alpha to None to disable class weighting.
pub fn sigmoid_focal_loss(
    logits: &Tensor,
    targets: &Tensor,
    alpha: Option<f64>,
    gamma: f64,
    reduction: crate::loss::Reduction,
) -> Result<Tensor> {
    use crate::loss::{self, BinaryCrossEntropyOptions, Reduction};
    if alpha.is_some_and(|x| !(0.0..=1.0).contains(&x)) || !gamma.is_finite() || gamma < 0.0 {
        return Err(Error::InvalidArgument(
            "invalid focal loss alpha or gamma".into(),
        ));
    }
    let mut value = loss::binary_cross_entropy_with_logits_options(
        logits,
        targets,
        &BinaryCrossEntropyOptions {
            reduction: Reduction::None,
            ..Default::default()
        },
    )?;
    let ones = logits.ones_like()?;
    let negatives = ones.sub(targets)?;
    if gamma != 0. {
        let p = logits.sigmoid()?;
        let miss = ones.sub(&p)?.mul(targets)?.add(&p.mul(&negatives)?)?;
        value = value.mul(&miss.powf(gamma)?)?;
    }
    if let Some(alpha) = alpha {
        value = value.mul(&targets.scale(alpha)?.add(&negatives.scale(1. - alpha)?)?)?;
    }
    loss::reduce(value, reduction)
}
pub use super::roi_align::roi_align;

fn check_boxes(boxes: &Tensor) -> Result<()> {
    if boxes.ndim() < 2 || boxes.shape().last() != Some(&4) || !boxes.dtype().is_floating() {
        return Err(Error::InvalidArgument(
            "expected floating boxes shaped [..., N, 4]".into(),
        ));
    }
    Ok(())
}

fn corners(boxes: &Tensor) -> Result<[Tensor; 4]> {
    check_boxes(boxes)?;
    Ok([
        boxes.select(-1, 0)?,
        boxes.select(-1, 1)?,
        boxes.select(-1, 2)?,
        boxes.select(-1, 3)?,
    ])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoxFormat {
    Xyxy,
    Xywh,
    Cxcywh,
}

pub fn box_convert(boxes: &Tensor, from: BoxFormat, to: BoxFormat) -> Result<Tensor> {
    check_boxes(boxes)?;
    if from == to {
        return Ok(boxes.clone());
    }
    let [x, y, a, b] = corners(boxes)?;
    let (left, top, w, h) = match from {
        BoxFormat::Xyxy => {
            let w = a.sub(&x)?;
            let h = b.sub(&y)?;
            (x, y, w, h)
        }
        BoxFormat::Xywh => (x, y, a, b),
        BoxFormat::Cxcywh => (x.sub(&a.scale(0.5)?)?, y.sub(&b.scale(0.5)?)?, a, b),
    };
    let coords = match to {
        BoxFormat::Xyxy => [left.clone(), top.clone(), left.add(&w)?, top.add(&h)?],
        BoxFormat::Xywh => [left, top, w, h],
        BoxFormat::Cxcywh => [left.add(&w.scale(0.5)?)?, top.add(&h.scale(0.5)?)?, w, h],
    };
    Tensor::stack(&coords, boxes.ndim() - 1)
}

fn computation_boxes(boxes: &Tensor) -> Result<Tensor> {
    check_boxes(boxes)?;
    match boxes.dtype() {
        DType::F16 | DType::BF16 => boxes.to_dtype(DType::F32),
        _ => Ok(boxes.clone()),
    }
}

pub fn box_area(boxes: &Tensor) -> Result<Tensor> {
    let [x1, y1, x2, y2] = corners(&computation_boxes(boxes)?)?;
    x2.sub(&x1)?.mul(&y2.sub(&y1)?)
}

fn overlaps(a: &Tensor, b: &Tensor, generalized: bool) -> Result<Tensor> {
    let a = computation_boxes(a)?;
    let b = computation_boxes(b)?;
    let [ax, ay, ar, ab] = corners(&a)?;
    let [bx, by, br, bb] = corners(&b)?;
    let left = |t: &Tensor| t.unsqueeze(-1);
    let right = |t: &Tensor| t.unsqueeze(-2);
    let extent = |start_a: &Tensor,
                  start_b: &Tensor,
                  end_a: &Tensor,
                  end_b: &Tensor,
                  enclose: bool|
     -> Result<Tensor> {
        let (a0, b0, a1, b1) = (left(start_a)?, right(start_b)?, left(end_a)?, right(end_b)?);
        if enclose {
            a1.maximum(&b1)?.sub(&a0.minimum(&b0)?)
        } else {
            a1.minimum(&b1)?
                .sub(&a0.maximum(&b0)?)?
                .clamp(0., f64::INFINITY)
        }
    };
    let intersection =
        extent(&ax, &bx, &ar, &br, false)?.mul(&extent(&ay, &by, &ab, &bb, false)?)?;
    let union = left(&ar.sub(&ax)?.mul(&ab.sub(&ay)?)?)?
        .add(&right(&br.sub(&bx)?.mul(&bb.sub(&by)?)?)?)?
        .sub(&intersection)?;
    let iou = intersection.div(&union)?;
    if !generalized {
        return Ok(iou);
    }
    let cover = extent(&ax, &bx, &ar, &br, true)?.mul(&extent(&ay, &by, &ab, &bb, true)?)?;
    iou.sub(&cover.sub(&union)?.div(&cover)?)
}

pub fn box_iou(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    overlaps(a, b, false)
}
pub fn generalized_box_iou(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    overlaps(a, b, true)
}

pub fn clip_boxes_to_image(boxes: &Tensor, height: usize, width: usize) -> Result<Tensor> {
    let [x, y, r, b] = corners(boxes)?;
    Tensor::stack(
        &[
            x.clamp(0., width as f64)?,
            y.clamp(0., height as f64)?,
            r.clamp(0., width as f64)?,
            b.clamp(0., height as f64)?,
        ],
        boxes.ndim() - 1,
    )
}

fn rows(boxes: &Tensor) -> Result<Vec<f64>> {
    check_boxes(boxes)?;
    if boxes.ndim() != 2 {
        return Err(Error::InvalidShape("expected boxes shaped [N, 4]".into()));
    }
    Ok(boxes.data())
}

pub fn remove_small_boxes(boxes: &Tensor, min_size: f64) -> Result<Tensor> {
    let coords = rows(boxes)?;
    let kept: Vec<i64> = coords
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .filter(|(_, b)| b[2] - b[0] >= min_size && b[3] - b[1] >= min_size)
        .map(|(i, _)| i as i64)
        .collect();
    let n = kept.len();
    Tensor::from_i64(kept, [n])
}

fn suppress(
    boxes: &Tensor,
    scores: &Tensor,
    classes: Option<&[i64]>,
    threshold: f64,
) -> Result<Tensor> {
    let coords = rows(boxes)?;
    let n = coords.len() / 4;
    if scores.shape() != [n] || !scores.dtype().is_floating() || !threshold.is_finite() {
        return Err(Error::InvalidArgument(
            "expected one floating score per box and a finite threshold".into(),
        ));
    }
    let values = scores.data();
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    let areas: Vec<_> = coords
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| (b[2] - b[0]) * (b[3] - b[1]))
        .collect();
    let mut kept = Vec::<usize>::new();
    for i in order {
        let a = &coords[i * 4..i * 4 + 4];
        if kept.iter().any(|&j| {
            if classes.is_some_and(|ids| ids[i] != ids[j]) {
                return false;
            }
            let b = &coords[j * 4..j * 4 + 4];
            let intersection = (a[2].min(b[2]) - a[0].max(b[0])).max(0.)
                * (a[3].min(b[3]) - a[1].max(b[1])).max(0.);
            intersection / (areas[i] + areas[j] - intersection) > threshold
        }) {
            continue;
        }
        kept.push(i);
    }
    let len = kept.len();
    Tensor::from_i64(kept.into_iter().map(|i| i as i64).collect(), [len])
}

/// Returns I64 indices in descending score order, retaining input order on ties.
pub fn nms(boxes: &Tensor, scores: &Tensor, threshold: f64) -> Result<Tensor> {
    suppress(boxes, scores, None, threshold)
}
pub fn batched_nms(
    boxes: &Tensor,
    scores: &Tensor,
    classes: &Tensor,
    threshold: f64,
) -> Result<Tensor> {
    if classes.ndim() != 1 || classes.shape() != scores.shape() || classes.dtype() != DType::I64 {
        return Err(Error::InvalidArgument(
            "expected one I64 category per score".into(),
        ));
    }
    suppress(boxes, scores, Some(&classes.data_i64()?), threshold)
}
