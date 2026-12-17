use super::*;
use xiyiml::nn::{Fold, Unfold};

struct Patches {
    image: [usize; 4],
    columns: [usize; 3],
    grid: [usize; 2],
    options: Unfold,
}

fn shape_error() -> Error {
    Error::InvalidShape("invalid Fold/Unfold patch geometry or tensor shape".into())
}

impl Patches {
    fn new(image: [usize; 4], options: Unfold) -> Result<Self> {
        let [batch, c, h, w] = image;
        let [kh, kw] = options.kernel_size;
        let grid = options.out_dims(h, w)?;
        let [oh, ow] = grid;
        if image.contains(&0)
            || options
                .stride
                .iter()
                .chain(&options.dilation)
                .any(|&v| v > u32::MAX as usize)
            || [h, w]
                .into_iter()
                .zip(options.padding)
                .any(|(v, p)| v as u128 + 2 * p as u128 > u32::MAX as u128)
        {
            return Err(shape_error());
        }
        let channels = c
            .checked_mul(kh)
            .and_then(|n| n.checked_mul(kw))
            .ok_or_else(shape_error)?;
        let length = oh.checked_mul(ow).ok_or_else(shape_error)?;
        Ok(Self {
            image,
            columns: [batch, channels, length],
            grid,
            options,
        })
    }

    fn from_image(x: &GpuTensor, layer: &Unfold) -> Result<Self> {
        let image = x.shape().try_into().map_err(|_| shape_error())?;
        Self::new(image, *layer)
    }

    fn from_columns(x: &GpuTensor, layer: &Fold) -> Result<Self> {
        let &[b, c, _] = x.shape() else {
            return Err(shape_error());
        };
        let [kh, kw] = layer.options.kernel_size;
        let area = kh
            .checked_mul(kw)
            .filter(|&n| n != 0 && c.is_multiple_of(n))
            .ok_or_else(shape_error)?;
        let [h, w] = layer.output_size;
        let plan = Self::new([b, c / area, h, w], layer.options)?;
        if x.shape() != plan.columns {
            return Err(shape_error());
        }
        Ok(plan)
    }

    fn apply(&self, src: &GpuTensor, fold: bool) -> Result<GpuTensor> {
        let (input, output) = if fold {
            (&self.columns[..], &self.image[..])
        } else {
            (&self.image[..], &self.columns[..])
        };
        if src.shape() != input {
            return Err(shape_error());
        }
        let [_, _, h, w] = self.image;
        let [oh, ow] = self.grid;
        let Unfold {
            kernel_size: [kh, kw],
            dilation: [dh, dw],
            stride: [sh, sw],
            padding: [ph, pw],
        } = self.options;
        if [kh, kw, sh, sw] == [1; 4] && [ph, pw] == [0, 0] {
            return src.reshape(output);
        }
        let gpu = &src.gpu;
        let dst = gpu.allocate(output)?;
        let args = [
            h,
            w,
            oh,
            ow,
            kh,
            kw,
            dh,
            dw,
            sh,
            sw,
            ph,
            pw,
            dst.numel(),
            0,
            0,
            0,
        ]
        .map(|v| v as u32);
        let groups = (dst.numel() as u32).div_ceil(128);
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &gpu.0.patches[usize::from(fold)],
                &args,
                &[&src.buffer, &dst.buffer],
                [groups.min(65535), groups.div_ceil(65535)],
            )
        })?;
        Ok(dst)
    }
}

impl GpuTensor {
    /// Extract NCHW sliding windows as [batch, channels * KH * KW, OH * OW].
    pub fn unfold(&self, layer: &Unfold) -> Result<Self> {
        Patches::from_image(self, layer)?.apply(self, false)
    }

    /// Sum overlapping columns into an NCHW image, leaving uncovered pixels zero.
    pub fn fold(&self, layer: &Fold) -> Result<Self> {
        Patches::from_columns(self, layer)?.apply(self, true)
    }

    /// Input gradient of unfold for the original NCHW tensor.
    pub fn unfold_vjp(&self, layer: &Unfold, grad: &Self) -> Result<Self> {
        self.gpu.check(grad)?;
        Patches::from_image(self, layer)?.apply(grad, true)
    }

    /// Input gradient of fold for the original column tensor.
    pub fn fold_vjp(&self, layer: &Fold, grad: &Self) -> Result<Self> {
        self.gpu.check(grad)?;
        Patches::from_columns(self, layer)?.apply(grad, false)
    }
}
