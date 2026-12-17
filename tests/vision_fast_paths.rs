use xiyiml::{
    DType, Result, Tensor,
    nn::{self, InterpolationMode::*, Module, PaddingMode::*},
    no_grad,
};

fn image(h: usize, w: usize) -> Result<Tensor> {
    let v = (0..6 * h * w)
        .map(|i| match i % 19 {
            0 => -0.0,
            1 => 1e-26,
            2 => -1e20,
            _ => (i % 757) as f32 / 31.0 - 8.0,
        })
        .collect();
    let x = Tensor::from_f32_values(v, vec![2, 3, h, w])?;
    x.set_requires_grad(true)?;
    Ok(x)
}

fn compare(f: impl Fn() -> Result<Tensor>) -> Result<()> {
    let reference = f()?;
    let fast = no_grad(f)?;
    assert!(reference.requires_grad());
    assert!(!fast.requires_grad());
    assert_eq!(fast.dtype(), DType::F32);
    assert_eq!(fast.shape(), reference.shape());
    assert_eq!(fast.data(), reference.data());
    Ok(())
}

#[test]
fn resize_matches_tracked_stencils() -> Result<()> {
    for (h, w) in [(1, 1), (1, 5), (3, 1), (3, 4), (8, 13)] {
        let x = image(h, w)?;
        for mode in [Bilinear, Nearest, NearestExact] {
            compare(|| nn::interpolate(&x, &[2 * h, 2 * w], mode, false))?;
        }
        for mode in [Bilinear, Bicubic] {
            for align in [false, true] {
                for target in [[1, 1], [5, 4], [h, 2], [2, w]] {
                    if target == [h, w] {
                        continue;
                    }
                    compare(|| nn::interpolate_antialias(&x, target, mode, align))?;
                }
            }
        }
        nn::interpolate(&x, &[2 * h, 2 * w], Bilinear, false)?
            .sum()?
            .backward()?;
        assert_eq!(x.grad().unwrap(), vec![4.; 6 * h * w]);
    }
    Ok(())
}

#[test]
fn cropped_and_extended_rows_and_patch_sums() -> Result<()> {
    let x = image(7, 11)?.transpose(2, 3)?;
    for pads in [[1, 2, 2, 1], [-1, 3, -2, 1], [5, 4, 0, -1], [0, 0, 1, 0]] {
        for mode in [Reflect, Replicate, Circular, Constant(3.5)] {
            compare(|| nn::pad(&x, &pads, mode))?;
        }
    }
    let patches = nn::Unfold {
        kernel_size: [3, 2],
        padding: [1, 2],
        stride: [2, 1],
        dilation: [1, 2],
    };
    let cols = patches.forward(&x)?;
    let fold = nn::Fold {
        output_size: [11, 7],
        options: patches,
    };
    assert_eq!(
        fold.forward(&cols)?.data(),
        fold.forward(&cols.to_dtype(DType::F64)?)?
            .to_dtype(DType::F32)?
            .data()
    );
    Ok(())
}
