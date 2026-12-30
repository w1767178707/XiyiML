use super::*;
use xiyiml::nn::PaddingMode;

impl GpuTensor {
    /// Pad or crop trailing axes, starting at the last dimension.
    pub fn pad(&self, padding: &[isize], mode: PaddingMode) -> Result<Self> {
        self.pad_impl(padding, mode, None)
    }

    pub fn pad_vjp(&self, padding: &[isize], mode: PaddingMode, grad: &Self) -> Result<Self> {
        self.pad_impl(padding, mode, Some(grad))
    }

    fn pad_impl(&self, padding: &[isize], mode: PaddingMode, grad: Option<&Self>) -> Result<Self> {
        let gpu = &self.gpu;
        if self.tokens.is_some()
            || !padding.len().is_multiple_of(2)
            || padding.len() / 2 > self.shape.len()
        {
            return Err(invalid(
                "expected FP32 input and paired padding for trailing axes",
            ));
        }
        let (kind, fill) = match mode {
            PaddingMode::Constant(value) => (0, value as f32),
            PaddingMode::Reflect => (1, 0.),
            PaddingMode::Replicate => (2, 0.),
            PaddingMode::Circular => (3, 0.),
        };
        let mut output = self.shape.clone();
        let mut axes = Vec::new();
        for (i, &[lo, hi]) in padding.as_chunks::<2>().0.iter().enumerate() {
            if lo == 0 && hi == 0 {
                continue;
            }
            let axis = output.len() - 1 - i;
            let n = output[axis];
            let spec = mode.axis_layout(n, lo, hi)?;
            if n.max(spec.output) > i32::MAX as usize / 3
                || spec.left.unsigned_abs() > i32::MAX as usize / 3
            {
                return Err(invalid("padding axis exceeds device range"));
            }
            output[axis] = spec.output;
            axes.push((axis, spec));
        }
        gpu.bytes(&output)?;
        axes.sort_by_key(|&(axis, spec)| spec.output > self.shape[axis]);
        if let Some(g) = grad {
            gpu.check(g)?;
            if g.shape() != output || g.tokens.is_some() {
                return Err(invalid("gradient must match padded FP32 output"));
            }
            axes.reverse();
        }
        // Positive 3-D padding uses the same plane mapping. Its VJP
        // sums depth, then height, then width, matching the staged path.
        let volume = axes.len() == 3
            && axes.iter().all(|(i, _)| *i >= output.len() - 3)
            && padding.iter().all(|&n| n >= 0)
            && (grad.is_none() || kind != 2 || padding.iter().all(|&n| n <= 4));
        let plane = axes.len() == 2
            && axes.iter().all(|(i, _)| *i >= output.len() - 2)
            && (grad.is_none() || kind != 2 || padding.iter().all(|&n| n <= 32));
        if plane || volume {
            let vertical_first = axes[0].0 == output.len() - 2;
            axes.sort_by_key(|&(i, _)| i);
            let w = self.shape.len() - 1;
            let h = w - 1;
            let (sy, sx) = (axes[axes.len() - 2].1, axes[axes.len() - 1].1);
            let (depth, layers, front) = if volume {
                (self.shape[h - 1], output[h - 1], axes[0].1.left)
            } else {
                (0, 0, 0)
            };
            let shape = if grad.is_some() { &self.shape } else { &output };
            let count = (gpu.bytes(shape)? / 4) as u32;
            let blocks = count.div_ceil(256);
            let cfg = [
                count,
                self.shape[w] as u32,
                output[w] as u32,
                self.shape[h] as u32,
                kind,
                fill.to_bits(),
                output[h] as u32,
                sx.start as u32,
                sx.extent as u32,
                sx.left as u32,
                sy.start as u32,
                sy.extent as u32,
                sy.left as u32,
                u32::from(vertical_first),
                depth as u32,
                layers as u32,
                front as u32,
            ];
            let inputs: &[&Self] = match grad {
                Some(g) => &[self, g],
                None => &[self],
            };
            return gpu.0.padding.run(gpu, inputs, &cfg, || {
                let y = gpu.allocate(shape)?;
                gpu.record(|enc| {
                    gpu.dispatch(
                        enc,
                        if volume && grad.is_some() {
                            &gpu.0.pad_volume_grad
                        } else if grad.is_some() {
                            &gpu.0.pad_plane_grad
                        } else {
                            &gpu.0.pad_plane
                        },
                        &cfg,
                        &[&grad.unwrap_or(self).buffer, &y.buffer],
                        [blocks.min(65535), blocks.div_ceil(65535)],
                    )
                })?;
                Ok(y)
            });
        }
        gpu.segment(|| {
            let mut x = grad.unwrap_or(self).clone();
            for (axis, spec) in axes {
                let mut shape = x.shape.clone();
                let src = shape[axis];
                shape[axis] = if grad.is_some() {
                    self.shape[axis]
                } else {
                    spec.output
                };
                let y = gpu.allocate(&shape)?;
                let stride = shape[axis + 1..].iter().product::<usize>();
                let count = y.numel() as u32;
                let groups = count.div_ceil(256);
                let args = [
                    count,
                    src as u32,
                    shape[axis] as u32,
                    stride as u32,
                    kind,
                    fill.to_bits(),
                    grad.is_some() as u32,
                    spec.start as u32,
                    spec.extent as u32,
                    spec.left as u32,
                ];
                gpu.record(|enc| {
                    gpu.dispatch(
                        enc,
                        &gpu.0.pad_axis,
                        &args,
                        &[&x.buffer, &y.buffer],
                        [groups.min(65535), groups.div_ceil(65535)],
                    )
                })?;
                x = y;
            }
            Ok(x)
        })
    }
}
