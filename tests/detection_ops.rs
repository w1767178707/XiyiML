use xiyiml::nn::detection::*;
use xiyiml::{DType, Result, Tensor};

#[test]
fn roi_align_and_focal_loss_match_torchvision_cpu() -> Result<()> {
    let x = Tensor::parameter((0..16).map(f64::from).collect(), [1, 1, 4, 4])?;
    let boxes = Tensor::new(vec![0., -1., 0.5, 3.5, 3.25], [1, 5])?;
    for (ratio, aligned, expected, first_grad) in [
        (
            0,
            true,
            [1.9583333333333333, 4.625, 5.625, 10.125],
            0.177734375,
        ),
        (2, false, [5.09375, 7.125, 10.59375, 12.625], 0.05126953125),
    ] {
        x.zero_grad();
        let out = roi_align(&x, &boxes, [2, 2], 1., ratio, aligned)?;
        for (a, b) in out.data().into_iter().zip(expected) {
            assert!((a - b).abs() < 1e-12);
        }
        out.sum()?.backward()?;
        assert!((x.grad().unwrap()[0] - first_grad).abs() < 1e-12);
    }
    assert_eq!(
        roi_align(&x, &Tensor::new(vec![], [0, 5])?, [2, 3], 1., 0, true)?.shape(),
        [0, 1, 2, 3]
    );
    let z = Tensor::parameter(vec![-2., 0., 3.], [3])?;
    let target = Tensor::new(vec![1., 0., 1.], [3])?;
    let loss = sigmoid_focal_loss(&z, &target, Some(0.25), 2., xiyiml::loss::Reduction::Sum)?;
    assert!((loss.data()[0] - 0.5425119620414662).abs() < 1e-12);
    loss.backward()?;
    for (a, b) in z.grad().unwrap().into_iter().zip([
        -0.2691784326121205,
        0.22371509635498973,
        -7.871796162206977e-05,
    ]) {
        assert!((a - b).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn extrema_preserve_large_indices_and_split_floating_ties() -> Result<()> {
    let a = Tensor::parameter(vec![1., 0., -0., f64::NAN, 2.], [5])?;
    let b = Tensor::parameter(vec![1., -0., 0., 2., f64::NAN], [5])?;
    for v in [a.minimum(&b)?, a.maximum(&b)?] {
        let data = v.data();
        assert_eq!(data[2].to_bits(), (-0.0_f64).to_bits());
        assert!(data[3].is_nan() && data[4].is_nan());
        a.zero_grad();
        b.zero_grad();
        v.sum()?.backward()?;
        assert_eq!(a.grad().unwrap(), [0.5, 0.5, 0.5, 1., 1.]);
        assert_eq!(a.grad(), b.grad());
    }
    let large = Tensor::from_i64(vec![i64::MAX - 1, i64::MAX], [2])?;
    let less = Tensor::from_i64(vec![i64::MAX - 1], [])?;
    assert_eq!(large.maximum(&less)?.data_i64()?, [i64::MAX - 1, i64::MAX]);
    let x = Tensor::parameter(vec![1., 3.], [2, 1])?;
    let y = Tensor::parameter(vec![0., 2., 4.], [1, 3])?;
    x.minimum(&y)?.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [2., 1.]);
    assert_eq!(y.grad().unwrap(), [2., 1., 0.]);
    Ok(())
}

#[test]
fn iou_giou_broadcast_and_coordinate_gradients() -> Result<()> {
    let boxes = Tensor::parameter(vec![0., 0., 2., 2., 3., 0., 4., 1.], [1, 2, 4])?;
    let other = Tensor::new(vec![1., 1., 3., 3.], [1, 4])?;
    let iou = box_iou(&boxes, &other)?;
    assert_eq!(iou.shape(), [1, 2, 1]);
    assert!((iou.data()[0] - 1. / 7.).abs() < 1e-12);
    assert_eq!(iou.data()[1], 0.);
    let giou = generalized_box_iou(&boxes, &other)?;
    assert!((giou.data()[0] - (1. / 7. - 2. / 9.)).abs() < 1e-12);
    iou.sum()?.backward()?;
    let grad = boxes.grad().unwrap();
    for (idx, derivative) in grad.iter().enumerate().take(4) {
        let eval = |delta| -> Result<f64> {
            let mut coords = boxes.data();
            coords[idx] += delta;
            Ok(box_iou(&Tensor::new(coords, [1, 2, 4])?, &other)?.data()[0])
        };
        let estimate = (eval(1e-6)? - eval(-1e-6)?) / 2e-6;
        assert!((derivative - estimate).abs() < 1e-7);
    }
    let empty = Tensor::new(vec![], [0, 4])?;
    assert_eq!(box_iou(&empty, &other)?.shape(), [0, 1]);
    assert_eq!(box_area(&other.to_dtype(DType::F16)?)?.dtype(), DType::F32);
    Ok(())
}

#[test]
fn detection_filtering_preserves_class_and_order() -> Result<()> {
    let boxes = Tensor::new(vec![0., 0., 4., 4., 0., 0., 4., 4., 2., 2., 3., 3.], [3, 4])?;
    let scores = Tensor::new(vec![2., 2., 1.], [3])?;
    assert_eq!(nms(&boxes, &scores, 0.5)?.data_i64()?, [0, 2]);
    assert_eq!(
        batched_nms(&boxes, &scores, &Tensor::from_i64(vec![0, 1, 0], [3])?, 0.5)?.data_i64()?,
        [0, 1, 2]
    );
    assert_eq!(remove_small_boxes(&boxes, 2.)?.data_i64()?, [0, 1]);
    let center = box_convert(&boxes, BoxFormat::Xyxy, BoxFormat::Cxcywh)?;
    assert_eq!(
        box_convert(&center, BoxFormat::Cxcywh, BoxFormat::Xyxy)?.data(),
        boxes.data()
    );
    assert_eq!(
        box_area(&clip_boxes_to_image(&boxes, 2, 3)?)?.data(),
        [6., 6., 0.]
    );
    assert!(nms(&boxes, &scores.reshape(&[1, 3])?, 0.5).is_err());
    Ok(())
}
