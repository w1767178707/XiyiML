use super::checked_elements;
use crate::{DType, Result, Tensor, dtype::half, is_grad_enabled};

#[derive(Clone, Copy)]
struct Axis {
    count: usize,
    input: usize,
    output: usize,
}

// The copied interior is a rectangle. Its adjoint copies the same spans
// backwards into zeros, including when opposite edges crop and extend.
struct Window {
    source: usize,
    dest: usize,
    block: usize,
    axes: Vec<Axis>,
}
impl Window {
    fn new(
        shape: &[usize],
        output: &[usize],
        starts: &[usize],
        left: &[isize],
        cropped: &[usize],
    ) -> Self {
        let mut region = Self {
            source: 0,
            dest: 0,
            block: 1,
            axes: Vec::new(),
        };
        if cropped.contains(&0) {
            region.block = 0;
            return region;
        }
        let (mut src, mut dst) = (1, 1);
        let mut contiguous = true;
        for i in (0..shape.len()).rev() {
            region.source += src * starts[i];
            region.dest += dst * left[i] as usize;
            if contiguous {
                region.block *= cropped[i];
                contiguous = shape[i] == cropped[i] && output[i] == cropped[i];
            } else if cropped[i] > 1 {
                region.axes.push(Axis {
                    count: cropped[i],
                    input: src,
                    output: dst,
                });
            }
            src *= shape[i];
            dst *= output[i];
        }
        region
    }
    fn reverse(&mut self) {
        std::mem::swap(&mut self.source, &mut self.dest);
        for a in &mut self.axes {
            std::mem::swap(&mut a.input, &mut a.output);
        }
    }
    fn copy<T: Copy>(&self, from: &[T], count: usize, fill: T) -> Vec<T> {
        let mut out = vec![fill; count];
        self.write(from, &mut out);
        out
    }
    fn write<T: Copy>(&self, from: &[T], out: &mut [T]) {
        fn rows<T: Copy>(axes: &[Axis], x: &[T], y: &mut [T], block: usize) {
            if let [a] = axes {
                for i in 0..a.count {
                    y[i * a.output..][..block].copy_from_slice(&x[i * a.input..][..block]);
                }
            } else if let Some((a, rest)) = axes.split_last() {
                for i in 0..a.count {
                    rows(rest, &x[i * a.input..], &mut y[i * a.output..], block);
                }
            } else {
                y[..block].copy_from_slice(&x[..block]);
            }
        }
        if self.block > 0 {
            rows(
                &self.axes,
                &from[self.source..],
                &mut out[self.dest..],
                self.block,
            );
        }
    }
}
pub(super) fn pad(
    input: &Tensor,
    output: Vec<usize>,
    starts: &[usize],
    left: &[isize],
    cropped: &[usize],
    fill: f64,
    padding: &[isize],
) -> Result<Tensor> {
    let n = checked_elements(&output)?;
    let mut window = Window::new(&input.shape(), &output, starts, left, cropped);
    let y = match input.dtype() {
        DType::F64 => Tensor::new(input.with_f64_data(|v| window.copy(v, n, fill)), output)?,
        DType::F32 => Tensor::cpu_f32_destination(output, |out| {
            out.fill(fill as f32);
            input.with_f32_data(|v| window.write(v, out));
        })?,
        DType::F16 => Tensor::from_f16_bits(
            window.copy(&input.data_f16_bits()?, n, half::encode(fill, false)),
            output,
        )?,
        DType::BF16 => Tensor::from_bf16_bits(
            window.copy(&input.data_bf16_bits()?, n, half::encode(fill, true)),
            output,
        )?,
        DType::I64 => {
            let v = Tensor::full(&[], fill, DType::I64)?.data_i64()?[0];
            return Tensor::from_i64(window.copy(&input.data_i64()?, n, v), output);
        }
        DType::Bool => {
            return Tensor::from_bool(window.copy(&input.data_bool()?, n, fill != 0.), output);
        }
    };
    if !input.requires_grad() || !is_grad_enabled() {
        return Ok(y);
    }
    let len = input.numel();
    window.reverse();
    let reverse = padding
        .iter()
        .map(|p| p.checked_neg())
        .collect::<Option<Vec<_>>>();
    Ok(y.with_optional_vjp(
        vec![input.clone()],
        move |g| Ok(vec![Some(window.copy(g, len, 0.))]),
        move |g| {
            let pads = reverse
                .as_deref()
                .ok_or_else(|| crate::Error::InvalidShape("padding adjoint overflows".into()))?;
            Ok(vec![Some(super::pad(
                g,
                pads,
                super::PaddingMode::Constant(0.),
            )?)])
        },
    ))
}
