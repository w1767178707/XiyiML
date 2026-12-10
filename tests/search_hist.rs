use std::collections::BTreeMap;
use xiyiml::{DType, Error, Result, Tensor, no_grad};

fn fixtures() -> BTreeMap<&'static str, &'static str> {
    include_str!("fixtures/search_hist_cpu.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| line.split_once('|').unwrap())
        .collect()
}
fn check(name: &str, tensor: &Tensor) {
    let f = fixtures();
    let expected = f[name];
    if tensor.dtype() == DType::I64 {
        let values = expected
            .split(',')
            .filter(|v| !v.is_empty())
            .map(|v| v.parse::<i64>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(tensor.data_i64().unwrap(), values, "{name}");
    } else {
        let values = expected
            .split(',')
            .filter(|v| !v.is_empty())
            .map(|v| v.parse::<f64>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(tensor.numel(), values.len(), "{name}");
        for (i, (actual, expected)) in tensor.data().into_iter().zip(values).enumerate() {
            assert!(
                actual == expected
                    || (actual.is_nan() && expected.is_nan())
                    || (actual - expected).abs() < 2e-6 * (1.0 + expected.abs()),
                "{name}[{i}]: {actual} != {expected}"
            );
        }
    }
}
fn search_check(
    name: &str,
    sequence: &Tensor,
    values: &Tensor,
    sorter: Option<&Tensor>,
) -> Result<()> {
    for right in [false, true] {
        let result = sequence.searchsorted(values, right, sorter)?;
        assert_eq!(result.shape(), values.shape());
        assert!(!result.requires_grad());
        check(
            &format!("{name}.{}", if right { "right" } else { "left" }),
            &result,
        );
    }
    Ok(())
}
fn hist_check(name: &str, result: (Tensor, Tensor)) {
    check(&format!("{name}.hist"), &result.0);
    check(&format!("{name}.edges"), &result.1);
}
fn dd_check(name: &str, result: (Tensor, Vec<Tensor>)) {
    check(&format!("{name}.hist"), &result.0);
    for (i, edge) in result.1.iter().enumerate() {
        check(&format!("{name}.edge{i}"), edge);
    }
}

#[test]
fn search_vectors_batches_sorters_and_noncontiguous_match_pytorch() -> Result<()> {
    search_check(
        "special",
        &Tensor::new(
            vec![f64::NEG_INFINITY, -1., 0., 0., 1., 4., f64::INFINITY],
            vec![7],
        )?,
        &Tensor::new(
            vec![
                f64::NEG_INFINITY,
                -2.,
                0.,
                0.5,
                1.,
                4.,
                f64::INFINITY,
                f64::NAN,
            ],
            vec![2, 4],
        )?,
        None,
    )?;
    search_check(
        "batch",
        &Tensor::new(vec![1., 3., 3., 7., 0., 2., 4., 9.], vec![2, 4])?,
        &Tensor::new(
            vec![0., 3., 8., f64::NEG_INFINITY, 2., f64::INFINITY],
            vec![2, 3],
        )?,
        None,
    )?;
    let sequence = Tensor::new(vec![3., 1., 1., 8., 4., 2., 9., 0.], vec![2, 4])?;
    let sorter = Tensor::from_i64(vec![1, 2, 0, 3, 3, 1, 0, 2], vec![2, 4])?;
    search_check(
        "sorter",
        &sequence,
        &Tensor::new(vec![0., 1., 3., 8., 0., 2., 8., 10.], vec![2, 4])?,
        Some(&sorter),
    )?;
    search_check(
        "noncontiguous",
        &Tensor::new(vec![0., 2., 4., 1., 3., 7.], vec![2, 3])?.transpose(0, 1)?,
        &Tensor::new(vec![0., 1., 3., 2., 4., 9.], vec![2, 3])?.transpose(0, 1)?,
        None,
    )?;
    search_check(
        "scalar",
        &Tensor::new(vec![1., 3., 5.], vec![3])?,
        &Tensor::new(vec![3.], vec![])?,
        None,
    )?;
    Ok(())
}

#[test]
fn exact_integer_mixed_and_half_searches_match_pytorch() -> Result<()> {
    let big = 1i64 << 60;
    search_check(
        "integer",
        &Tensor::from_i64(vec![i64::MIN, big, big + 1, big + 2, i64::MAX], vec![5])?,
        &Tensor::from_i64(
            vec![i64::MIN, big - 1, big, big + 1, big + 2, i64::MAX],
            vec![6],
        )?,
        None,
    )?;
    for (name, dtype) in [
        ("f16", DType::F16),
        ("bf16", DType::BF16),
        ("f32", DType::F32),
    ] {
        search_check(
            name,
            &Tensor::new_with_dtype(vec![-3., -0.25, 0.25, 2.], vec![4], dtype)?,
            &Tensor::new_with_dtype(vec![-4., -0.25, 0., 0.25, 3., f64::NAN], vec![6], dtype)?,
            None,
        )?;
    }
    search_check(
        "mixed",
        &Tensor::from_i64(vec![1, 2, 1i64 << 62], vec![3])?,
        &Tensor::new(
            vec![1., 2., f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
            vec![5],
        )?,
        None,
    )?;
    Ok(())
}

#[test]
fn bucketize_empty_sequences_and_empty_queries_are_defined() -> Result<()> {
    let input = Tensor::new(
        vec![f64::NEG_INFINITY, -1., 0., 1., 3., f64::INFINITY, f64::NAN],
        vec![1, 7],
    )?;
    let boundaries = Tensor::new(vec![-1., 0., 2.], vec![3])?;
    for right in [false, true] {
        check(
            if right { "bucket.right" } else { "bucket.left" },
            &input.bucketize(&boundaries, right)?,
        );
        assert_eq!(
            input
                .bucketize(&Tensor::new(vec![], vec![0])?, right)?
                .data_i64()?,
            vec![0; 7]
        );
    }
    let sequence = Tensor::new(vec![], vec![2, 0])?;
    assert_eq!(
        sequence
            .searchsorted(&Tensor::new(vec![1.; 6], vec![2, 3])?, false, None)?
            .data_i64()?,
        vec![0; 6]
    );
    assert_eq!(
        Tensor::new(vec![1.; 6], vec![2, 3])?
            .searchsorted(&Tensor::new(vec![], vec![2, 0])?, false, None)?
            .shape(),
        vec![2, 0]
    );
    assert_eq!(
        Tensor::new(vec![], vec![0, 3])?
            .searchsorted(&Tensor::new(vec![], vec![0, 2])?, false, None)?
            .shape(),
        vec![0, 2]
    );
    // A billion empty rows contain no data and must not be scanned row by row.
    let huge_empty = Tensor::new(vec![], vec![1_000_000_000, 0])?;
    let empty_sorter = Tensor::from_i64(vec![], huge_empty.shape())?;
    for sorter in [None, Some(&empty_sorter)] {
        assert_eq!(
            huge_empty.searchsorted(&huge_empty, false, sorter)?.shape(),
            huge_empty.shape()
        );
    }
    assert!(
        huge_empty
            .searchsorted(&huge_empty, false, Some(&huge_empty))
            .is_err()
    );
    Ok(())
}

#[test]
fn searches_reject_bad_shapes_order_sorters_and_boolean_dtype() -> Result<()> {
    let sequence = Tensor::new(vec![1., 2., 3.], vec![3])?;
    let values = Tensor::new(vec![1.], vec![1])?;
    for sorter in [
        Tensor::from_i64(vec![0, 0, 2], vec![3])?,
        Tensor::from_i64(vec![0, 1, 3], vec![3])?,
        Tensor::from_i64(vec![0, -1, 2], vec![3])?,
        Tensor::new(vec![0., 1., 2.], vec![3])?,
        Tensor::from_i64(vec![0, 1], vec![2])?,
        Tensor::from_i64(vec![2, 1, 0], vec![3])?,
    ] {
        assert!(
            sequence
                .searchsorted(&values, false, Some(&sorter))
                .is_err()
        );
    }
    assert!(
        Tensor::new(vec![1.], vec![])?
            .searchsorted(&values, false, None)
            .is_err()
    );
    assert!(
        Tensor::new(vec![2., 1.], vec![2])?
            .searchsorted(&values, false, None)
            .is_err()
    );
    assert!(
        Tensor::new(vec![f64::NAN], vec![1])?
            .searchsorted(&values, false, None)
            .is_err()
    );
    assert!(
        Tensor::from_bool(vec![false, true], vec![2])?
            .searchsorted(&values, false, None)
            .is_err()
    );
    assert!(
        sequence
            .searchsorted(&Tensor::from_bool(vec![true], vec![1])?, false, None)
            .is_err()
    );
    assert!(
        Tensor::new(vec![1.; 6], vec![2, 3])?
            .searchsorted(&values, false, None)
            .is_err()
    );
    assert!(
        values
            .bucketize(&Tensor::new(vec![1., 1.], vec![2])?, false)
            .is_err()
    );
    assert!(
        values
            .bucketize(&Tensor::new(vec![1.; 6], vec![2, 3])?, false)
            .is_err()
    );
    Ok(())
}

#[test]
fn equal_and_explicit_histogram_weight_density_match_pytorch() -> Result<()> {
    let x = Tensor::new(
        vec![-1., 0., 1., 2., 2.5, 3., f64::NAN, f64::INFINITY],
        vec![2, 4],
    )?;
    let w = Tensor::new(vec![1., 2., 3., 4., 0.5, 1.5, 2., 3.], vec![2, 4])?;
    let e = Tensor::new(vec![0., 0.5, 2., 3.], vec![4])?;
    for density in [false, true] {
        let suffix = if density { "density" } else { "count" };
        hist_check(
            &format!("equal.{suffix}"),
            x.histogram(3, Some((0., 3.)), Some(&w), density)?,
        );
        hist_check(
            &format!("edges.{suffix}"),
            x.transpose(0, 1)?
                .histogram_edges(&e, Some(&w.transpose(0, 1)?), density)?,
        );
    }
    Ok(())
}

#[test]
fn histogram_constant_empty_negative_weights_and_f32_match_pytorch() -> Result<()> {
    hist_check(
        "constant",
        Tensor::new(vec![2.; 3], vec![3])?.histogram(4, None, None, false)?,
    );
    hist_check(
        "empty",
        Tensor::new(vec![], vec![0, 2])?.histogram(3, None, None, false)?,
    );
    hist_check(
        "empty_density",
        Tensor::new(vec![], vec![0])?.histogram(3, None, None, true)?,
    );
    hist_check(
        "equal_range",
        Tensor::new(vec![2., 2., 1.5, 2.5], vec![4])?.histogram(2, Some((2., 2.)), None, false)?,
    );
    hist_check(
        "negative_weights",
        Tensor::new(vec![0., 1., 2.], vec![3])?.histogram(
            2,
            None,
            Some(&Tensor::new(vec![2., -1., 3.], vec![3])?),
            true,
        )?,
    );
    hist_check(
        "f32_hist",
        Tensor::new_with_dtype(
            (0..=10).map(|i| i as f64 / 10.).collect(),
            vec![11],
            DType::F32,
        )?
        .histogram(5, Some((0., 1.)), None, true)?,
    );
    // These are PyTorch F32 linspace edges, including the lower neighbor of
    // mathematically exact 2/3. Edge rounding must not put that point in bin 1.
    hist_check(
        "f32_boundary",
        Tensor::new_with_dtype(
            vec![0., 0.3333333432674408, 0.6666666269302368, 1.],
            vec![4],
            DType::F32,
        )?
        .histogram(3, Some((0., 1.)), None, false)?,
    );
    // Zero included total gives NaNs, rather than fabricated zero density.
    assert!(
        Tensor::new(vec![2.], vec![])?
            .histogram(2, Some((0., 1.)), None, true)?
            .0
            .data()
            .iter()
            .all(|v| v.is_nan())
    );
    Ok(())
}

#[test]
fn multidimensional_histograms_and_noncontiguous_weights_match_pytorch() -> Result<()> {
    let x = Tensor::new(
        vec![0., 0., 1., 1., 2., 2., 0., 2., 1., 0.5, 3., f64::NAN],
        vec![2, 3, 2],
    )?;
    let w = Tensor::new(vec![1., 2., 3., 4., 5., 6.], vec![2, 3])?;
    let e = vec![
        Tensor::new(vec![0., 0.5, 2.], vec![3])?,
        Tensor::new(vec![0., 1., 2.], vec![3])?,
    ];
    for density in [false, true] {
        let suffix = if density { "density" } else { "count" };
        let result = x.histogramdd(&[2, 2], Some(&[(0., 2.), (0., 2.)]), Some(&w), density)?;
        assert_eq!(result.0.shape(), vec![2, 2]);
        dd_check(&format!("dd_equal.{suffix}"), result);
        dd_check(
            &format!("dd_edges.{suffix}"),
            x.transpose(0, 1)?
                .histogramdd_edges(&e, Some(&w.transpose(0, 1)?), density)?,
        );
    }
    dd_check(
        "dd_auto",
        Tensor::new(vec![0., -2., 4., 2., 0., 4., 1., -1., 4.], vec![3, 3])?.histogramdd(
            &[2, 2, 2],
            None,
            None,
            false,
        )?,
    );
    dd_check(
        "dd_empty",
        Tensor::new(vec![], vec![0, 3])?.histogramdd(&[2, 3, 1], None, None, true)?,
    );
    dd_check(
        "dd_f32",
        Tensor::new_with_dtype(
            vec![0., 0., 0.2, 0.4, 0.7, 0.8, 1., 1.],
            vec![4, 2],
            DType::F32,
        )?
        .histogramdd(&[3, 2], None, None, true)?,
    );
    Ok(())
}

#[test]
fn histogram_backward_is_explicitly_unsupported_for_all_parents_and_edges() -> Result<()> {
    let x = Tensor::parameter(vec![0., 0.5, 1.], vec![3])?;
    let weight = Tensor::parameter(vec![1.; 3], vec![3])?;
    let edges = Tensor::parameter(vec![0., 0.5, 1.], vec![3])?;
    let (hist, returned_edges) = x.histogram_edges(&edges, Some(&weight), false)?;
    for output in [&hist, &returned_edges] {
        assert!(output.requires_grad());
        assert!(matches!(output.sum()?.backward(), Err(Error::Autograd(_))));
        assert!(
            output
                .sum()?
                .gradients(std::slice::from_ref(&x), None, true)
                .is_err()
        );
    }
    let detached = x.detach();
    let (hist, returned_edges) = detached.histogram(2, None, Some(&weight), false)?;
    assert!(hist.requires_grad() && returned_edges.requires_grad());
    assert!(hist.sum()?.backward().is_err());
    assert!(returned_edges.sum()?.backward().is_err());
    let result = no_grad(|| x.histogram(2, None, Some(&weight), true))?;
    assert!(!result.0.requires_grad() && !result.1.requires_grad());
    let dx = x.reshape(&[3, 1])?;
    let dd = dx.histogramdd_edges(std::slice::from_ref(&edges), Some(&weight), false)?;
    assert!(dd.0.sum()?.backward().is_err());
    assert!(dd.1[0].sum()?.backward().is_err());
    assert!(x.grad().is_none() && weight.grad().is_none() && edges.grad().is_none());
    Ok(())
}

#[test]
fn histograms_reject_invalid_dtype_range_edge_and_weight_inputs() -> Result<()> {
    let x = Tensor::new(vec![0., 1., 2.], vec![3])?;
    for dtype in [DType::I64, DType::Bool, DType::F16, DType::BF16] {
        assert!(x.to_dtype(dtype)?.histogram(2, None, None, false).is_err());
    }
    assert!(x.histogram(0, None, None, false).is_err());
    assert!(x.histogram(usize::MAX, None, None, false).is_err());
    for range in [(2., 1.), (f64::NAN, 2.), (0., f64::INFINITY)] {
        assert!(x.histogram(2, Some(range), None, false).is_err());
    }
    for data in [
        vec![],
        vec![0.],
        vec![1., 0.],
        vec![0., 0.],
        vec![0., f64::INFINITY],
        vec![f64::NAN, 2.],
    ] {
        let len = data.len();
        assert!(
            x.histogram_edges(&Tensor::new(data, vec![len])?, None, false)
                .is_err()
        );
    }
    assert!(
        Tensor::new(vec![f64::NAN], vec![1])?
            .histogram(2, None, None, false)
            .is_err()
    );
    assert!(
        x.histogram(2, None, Some(&Tensor::new(vec![1.; 3], vec![1, 3])?), false)
            .is_err()
    );
    assert!(
        x.histogram(
            2,
            None,
            Some(&Tensor::new_with_dtype(vec![1.; 3], vec![3], DType::F32)?),
            false
        )
        .is_err()
    );
    assert!(
        x.histogram_edges(
            &Tensor::new_with_dtype(vec![0., 2.], vec![2], DType::F32)?,
            None,
            false
        )
        .is_err()
    );
    assert!(
        x.histogram_edges(&Tensor::new(vec![0., 1., 2.], vec![1, 3])?, None, false)
            .is_err()
    );
    let dd = x.reshape(&[3, 1])?;
    assert!(dd.histogramdd(&[2, 2], None, None, false).is_err());
    assert!(dd.histogramdd(&[2], Some(&[]), None, false).is_err());
    assert!(x.histogramdd(&[2], None, None, false).is_err());
    assert!(
        Tensor::new(vec![], vec![2, 0])?
            .histogramdd(&[], None, None, false)
            .is_err()
    );
    assert!(dd.histogramdd_edges(&[], None, false).is_err());
    assert!(
        dd.histogramdd(
            &[2],
            None,
            Some(&Tensor::new(vec![1.; 3], vec![3, 1])?),
            false
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn f32_histogram_bin_edges_and_neighbors_match_pytorch() -> Result<()> {
    let fixtures = fixtures();
    for (r, range) in [(-1., 2.), (0.1, 0.9), (-2.3, 5.7)].into_iter().enumerate() {
        for bins in [2, 3, 4, 6] {
            let name = format!("f32_boundary_{r}_{bins}");
            let input = fixtures[format!("{name}.input").as_str()]
                .split(',')
                .map(|v| v.parse::<f64>().unwrap())
                .collect::<Vec<_>>();
            let length = input.len();
            let x = Tensor::new_with_dtype(input, vec![length], DType::F32)?;
            hist_check(&name, x.histogram(bins, Some(range), None, false)?);
        }
    }
    Ok(())
}
