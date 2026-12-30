use super::*;

/// Custom nonnegative pairwise distance callback. Given two [..,F] tensors,
/// return ([..] distances, left gradient, right gradient). Each row must be
/// independent and gradients must correspond to unit upstream derivatives.
pub type DistanceFunction<'a> =
    dyn Fn(&GpuTensor, &GpuTensor) -> Result<(GpuTensor, GpuTensor, GpuTensor)> + 'a;

fn pair(
    x: &GpuTensor,
    y: &GpuTensor,
    cosine: Option<(&GpuTensor, Reduction)>,
    power: Real,
    offset: Real,
) -> Result<(GpuTensor, GpuTensor, GpuTensor)> {
    let gpu = x.gpu();
    check(gpu, &[x, y])?;
    if !offset.is_finite() || power.is_nan() {
        return Err(invalid(
            "distance needs a finite offset and a valid norm order",
        ));
    }
    let (full, _) = map::broadcast_params(0, x.shape(), y.shape())?;
    let Some((&features, shape)) = full.split_last() else {
        return Err(invalid("distance needs a feature dimension"));
    };
    let out = GpuTensor::allocate(gpu, shape)?;
    let (labels, factor) = if let Some((labels, reduction)) = cosine {
        check(gpu, &[labels])?;
        if labels.shape() != shape || full.len() > 2 || x.shape().len() != y.shape().len() {
            return Err(invalid(
                "cosine embedding needs vectors/matrices and one label per row",
            ));
        }
        (labels, scale(&out, reduction))
    } else {
        (x, 1.)
    };
    let dx = GpuTensor::allocate(gpu, &full)?;
    let dy = GpuTensor::allocate(gpu, &full)?;
    gpu.segment(|| {
        let left = x.broadcast_to(&full)?;
        let right = y.broadcast_to(&full)?;
        run(
            gpu,
            &programs(gpu).distances,
            loss_source!("distances.wgsl"),
            out.numel(),
            &packed(
                [
                    out.numel() as u32,
                    features as u32,
                    cosine.is_some() as u32,
                    0,
                    0,
                    0,
                ],
                if cosine.is_some() { factor } else { power },
                offset,
            ),
            &[
                left.buffer(),
                right.buffer(),
                labels.buffer(),
                out.buffer(),
                dx.buffer(),
                dy.buffer(),
            ],
        )?;
        Ok((out, dx.fold_to(x.shape())?, dy.fold_to(y.shape())?))
    })
}

pub fn cosine_embedding_loss(
    x: &GpuTensor,
    y: &GpuTensor,
    targets: &GpuTensor,
    margin: Real,
    reduction: Reduction,
) -> Result<Objective> {
    x.gpu().segment(|| {
        let (out, dx, dy) = pair(x, y, Some((targets, reduction)), 2., margin)?;
        Ok((reduce(out, reduction)?, vec![dx, dy]))
    })
}

/// P-norm pairwise distance and the two gradients. Also suitable as a
/// component of a custom `DistanceFunction`. Inputs broadcast over the
/// final feature axis and leading dimensions. The returned gradients are
/// reduced to the input shapes. Order zero returns zero gradients.
pub fn pairwise_distance(
    x: &GpuTensor,
    y: &GpuTensor,
    p: Real,
    epsilon: Real,
) -> Result<(GpuTensor, GpuTensor, GpuTensor)> {
    pair(x, y, None, p, epsilon)
}

pub fn triplet_margin_loss(
    anchor: &GpuTensor,
    positive: &GpuTensor,
    negative: &GpuTensor,
    options: &TripletMarginOptions,
) -> Result<Objective> {
    triplet_margin_with_distance_loss(
        anchor,
        positive,
        negative,
        Some(&|x, y| pairwise_distance(x, y, options.p as _, options.epsilon as _)),
        &TripletDistanceOptions {
            margin: options.margin,
            swap: options.swap,
            reduction: options.reduction,
        },
    )
}

pub fn triplet_margin_with_distance_loss(
    anchor: &GpuTensor,
    positive: &GpuTensor,
    negative: &GpuTensor,
    distance: Option<&DistanceFunction<'_>>,
    options: &TripletDistanceOptions,
) -> Result<Objective> {
    let margin: Real = options.margin as _;
    let gpu = anchor.gpu();
    check(gpu, &[anchor, positive, negative])?;
    if !margin.is_finite()
        || margin <= 0.
        || anchor.shape.is_empty()
        || anchor.shape.len() != positive.shape.len()
        || anchor.shape.len() != negative.shape.len()
    {
        return Err(invalid(
            "triplet requires a positive finite margin and equal nonzero ranks",
        ));
    }
    gpu.segment(|| {
        let (xy, _) = map::broadcast_params(0, anchor.shape(), positive.shape())?;
        let (shape, _) = map::broadcast_params(0, &xy, negative.shape())?;
        let a = anchor.broadcast_to(&shape)?;
        let p = positive.broadcast_to(&shape)?;
        let n = negative.broadcast_to(&shape)?;
        let mut column = shape.clone();
        *column.last_mut().unwrap() = 1;
        let rows = &shape[..shape.len() - 1];
        let eval = |x: &GpuTensor, y: &GpuTensor| {
            let (d, u, v) = if let Some(fun) = distance {
                fun(x, y)?
            } else {
                pairwise_distance(x, y, 2., 1e-6)?
            };
            check(gpu, &[&d, &u, &v])?;
            if d.shape() != rows || u.shape() != shape || v.shape() != shape {
                return Err(invalid(
                    "expected one distance per row and two matching input gradients",
                ));
            }
            Ok((d, u, v))
        };
        let (ap, ap_a, ap_p) = eval(&a, &p)?;
        let (an, an_a, an_n) = eval(&a, &n)?;
        let pn = options.swap.then(|| eval(&p, &n)).transpose()?;
        let out = GpuTensor::allocate(gpu, rows)?;
        let dap = GpuTensor::allocate(gpu, &column)?;
        let dan = GpuTensor::allocate(gpu, &column)?;
        let dpn = GpuTensor::allocate(gpu, &column)?;
        run(
            gpu,
            &programs(gpu).triplet,
            loss_source!("triplet.wgsl"),
            out.numel(),
            &packed(
                [out.numel() as u32, options.swap as u32, 0, 0, 0, 0],
                margin,
                scale(&out, options.reduction),
            ),
            &[
                ap.buffer(),
                an.buffer(),
                pn.as_ref().map_or(&an, |v| &v.0).buffer(),
                out.buffer(),
                dap.buffer(),
                dan.buffer(),
                dpn.buffer(),
            ],
        )?;
        let da = ap_a.mul(&dap)?.add(&an_a.mul(&dan)?)?;
        let mut dp = ap_p.mul(&dap)?;
        let mut dn = an_n.mul(&dan)?;
        if let Some((_, pn_p, pn_n)) = pn {
            dp = dp.add(&pn_p.mul(&dpn)?)?;
            dn = dn.add(&pn_n.mul(&dpn)?)?;
        }
        Ok((
            reduce(out, options.reduction)?,
            vec![
                da.fold_to(anchor.shape())?,
                dp.fold_to(positive.shape())?,
                dn.fold_to(negative.shape())?,
            ],
        ))
    })
}
