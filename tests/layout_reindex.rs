use xiyiml::{DType, Result, Tensor};

fn check(y: Tensor, [b, rows, cols]: [usize; 3], index: impl Fn(usize, usize, usize) -> usize) {
    assert_eq!(y.dtype(), DType::F32);
    assert_eq!(y.shape(), [b, rows, cols]);
    let expected: Vec<_> = (0..b * rows * cols)
        .map(|p| index(p / (rows * cols), p / cols % rows, p % cols) as f64)
        .collect();
    assert_eq!(y.data(), expected);
}

#[test]
fn f32_layouts_match_source_offsets_on_a_strided_view() -> Result<()> {
    let x = Tensor::from_f32_values((0..30).map(|v| v as f32).collect(), vec![2, 5, 3])?
        .narrow(1, 1, 4)?
        .transpose(1, 2)?;
    assert!(!x.is_contiguous());
    let src = |b: usize, r: usize, c: usize| 15 * b + 3 * (c + 1) + r;
    check(x.flip(&[0, -1])?, [2, 3, 4], |b, r, c| src(1 - b, r, 3 - c));
    check(x.flip(&[-2, -1])?, [2, 3, 4], |b, r, c| {
        src(b, 2 - r, 3 - c)
    });
    check(x.flip(&[0, 1])?, [2, 3, 4], |b, r, c| src(1 - b, 2 - r, c));
    check(x.rot90(-1, [1, -1])?, [2, 4, 3], |b, r, c| src(b, 2 - c, r));
    check(x.repeat(&[1, 2, 3])?, [2, 6, 12], |b, r, c| {
        src(b, r % 3, c % 4)
    });
    check(x.tile(&[2])?, [2, 3, 8], |b, r, c| src(b, r, c % 4));

    let shifts = [isize::MAX, isize::MAX, isize::MIN, -1, -5];
    let shift = shifts[..4].iter().map(|&s| s as i128).sum::<i128>();
    check(
        x.roll(&shifts, &[1, -2, 1, -2, -1])?,
        [2, 3, 4],
        |b, r, c| src(b, (r as i128 - shift).rem_euclid(3) as usize, (c + 1) % 4),
    );
    check(x.roll(&[isize::MIN], &[])?, [2, 3, 4], |b, r, c| {
        let p = ((12 * b + 4 * r + c) as i128 - isize::MIN as i128).rem_euclid(24) as usize;
        src(p / 12, p / 4 % 3, p % 4)
    });

    let counts = Tensor::from_i64(vec![2, 0, 1], [3])?;
    check(
        x.repeat_interleave(&counts, Some(-2))?,
        [2, 3, 4],
        |b, r, c| src(b, [0, 0, 2][r], c),
    );
    let two = Tensor::from_i64(vec![2], [])?;
    check(x.repeat_interleave(&two, Some(1))?, [2, 6, 4], |b, r, c| {
        src(b, r / 2, c)
    });
    assert!(x.flip(&[-1, 2]).is_err());
    assert!(x.roll(&[1], &[1, 2]).is_err());
    Ok(())
}

#[test]
fn scalar_rank_padding_and_empty_axes_preserve_exact_i64() -> Result<()> {
    let q = (1_i64 << 54) + 1;
    let scalar = Tensor::from_i64(vec![q], [])?;
    assert_eq!(scalar.roll(&[-1], &[])?.flip(&[])?.data_i64()?, [q]);
    let x = Tensor::from_i64(vec![q, q + 1], [2])?;
    let repeated = x.repeat(&[3, 1, 2])?;
    assert_eq!(repeated.shape(), [3, 1, 4]);
    assert_eq!(repeated.data_i64()?, [q, q + 1].repeat(6));
    let zero = Tensor::from_i64(vec![0], [])?;
    let empty = repeated.repeat_interleave(&zero, Some(1))?;
    assert_eq!(empty.shape(), [3, 0, 4]);
    let moved = empty
        .roll(&[isize::MAX], &[1])?
        .flip(&[1])?
        .rot90(1, [0, 1])?;
    assert_eq!(moved.shape(), [0, 3, 4]);
    assert!(moved.data_i64()?.is_empty());
    assert_eq!(scalar.tile(&[2, 0])?.shape(), [2, 0]);
    assert!(x.repeat(&[usize::MAX]).is_err());
    Ok(())
}

#[test]
fn diff_prepends_once_before_repeated_subtraction() -> Result<()> {
    let x = Tensor::from_f32_values(vec![1., 4., 9., 2., 8., 18.], vec![2, 3])?.transpose(0, 1)?;
    let prefix = Tensor::from_f32_values(vec![-1., -2.], vec![1, 2])?;
    let y = x.diff(2, -2, Some(&prefix), None)?;
    assert_eq!(y.shape(), [2, 2]);
    assert_eq!(y.data(), [1., 2., 2., 4.]);
    let first = Tensor::from_i64(vec![i64::MAX], [1])?;
    let next = Tensor::from_i64(vec![i64::MIN], [1])?;
    assert_eq!(next.diff(1, 0, Some(&first), None)?.data_i64()?, [1]);
    Ok(())
}

#[test]
fn repeated_coordinates_accumulate_nonuniform_gradients() -> Result<()> {
    let x = Tensor::parameter(vec![0.; 6], [2, 3])?;
    let counts = Tensor::from_i64(vec![2, 0, 1], [3])?;
    let y = x
        .transpose(0, 1)?
        .repeat_interleave(&counts, Some(0))?
        .repeat(&[2, 3])?
        .flip(&[1])?
        .roll(&[-1], &[0])?;
    let seed: Vec<_> = (1..=36).map(f64::from).collect();
    let mut expected = [0.; 6];
    for (p, &g) in seed.iter().enumerate() {
        let row = 1 - p % 2;
        let col = [0, 0, 2][(p / 6 + 1) % 3];
        expected[3 * row + col] += g;
    }
    y.backward_with_grad(&seed)?;
    assert_eq!(x.grad().unwrap(), expected);
    Ok(())
}

#[test]
fn fused_differences_keep_intermediate_rounding_and_strides() -> Result<()> {
    let input = Tensor::from_f32_values(
        (0..84)
            .map(|i| [1e8, 1., -1e8, -0.25, 77., 0.001, 3.5][i % 7])
            .collect(),
        vec![2, 7, 6],
    )?;
    for axis in [1, -1] {
        let mut expected = input.clone();
        for order in 1..=5 {
            expected = expected.diff(1, axis, None, None)?;
            let actual = input.diff(order, axis, None, None)?;
            assert_eq!(actual.shape(), expected.shape());
            assert_eq!(actual.data(), expected.data());
        }
    }
    assert!(Tensor::cpu_collect_f32(vec![2], |v| v.push(1.)).is_err());
    Ok(())
}
