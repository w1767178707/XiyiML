use super::*;
use xiyiml::nn::{ConfiguredConvOptions, ConvPadding, ConvPaddingMode};

#[derive(Debug)]
pub(super) struct Conv {
    pub(super) groups: usize,
    stride: Vec<usize>,
    dilation: Vec<usize>,
    padding: Vec<[usize; 2]>,
    mode: ConvPaddingMode,
}

impl GpuStdp {
    /// Borrow the device weights and geometry of a regular 1D, 2D or 3D layer.
    /// After training, assign `layer.weight = learner.weight().clone()` to use the update.
    pub fn from_conv(layer: &GpuConvNd, config: GpuStdpConfig) -> Result<Self> {
        if layer.output_padding().is_some() {
            return Err(invalid("STDP expects a non-transposed convolution"));
        }
        let w = layer.weight.shape();
        let c = layer.config();
        if w.len() != layer.spatial_rank() + 2
            || w[0] != c.out_channels
            || w[1].checked_mul(c.groups) != Some(c.in_channels)
            || &w[2..]
                != layer
                    .nd_config()
                    .map_or(c.kernel_size.as_slice(), |nd| &nd.kernel_size)
        {
            return Err(invalid("incompatible STDP layer weights"));
        }
        let (stride, dilation, padding) = layer
            .nd_config()
            .map_or((&c.stride[..], &c.dilation[..], &c.padding[..]), |nd| {
                (&nd.stride, &nd.dilation, &nd.padding)
            });
        if stride
            .iter()
            .chain(dilation)
            .any(|&x| x > u32::MAX as usize)
        {
            return Err(invalid("STDP window exceeds device index range"));
        }
        let conv = Conv {
            groups: c.groups,
            stride: stride.to_vec(),
            dilation: dilation.to_vec(),
            padding: padding.iter().map(|&x| [x, x]).collect(),
            mode: ConvPaddingMode::Zeros,
        };
        Self::new(&layer.weight, config, Some(conv))
    }

    /// Shared-kernel STDP on one to three spatial axes. Weight layout is
    /// [out_channels, in_channels/groups, ...kernel]. Observations are unpadded.
    pub fn conv<const D: usize>(
        weight: &GpuTensor,
        options: ConfiguredConvOptions<D>,
        config: GpuStdpConfig,
    ) -> Result<Self> {
        let w = weight.shape();
        let ConfiguredConvOptions {
            stride,
            dilation,
            groups,
            padding,
            padding_mode,
        } = options;
        if !(1..=3).contains(&D)
            || w.len() != D + 2
            || groups == 0
            || !w[0].is_multiple_of(groups)
            || w[1].checked_mul(groups).is_none()
            || stride
                .iter()
                .chain(&dilation)
                .any(|&v| v == 0 || v > u32::MAX as usize)
        {
            return Err(invalid(
                "invalid STDP convolution dimensions, groups, stride or dilation",
            ));
        }
        let padding = match padding {
            ConvPadding::Valid => vec![[0; 2]; D],
            ConvPadding::Symmetric(p) => p.map(|n| [n, n]).to_vec(),
            ConvPadding::Explicit(p) => p.to_vec(),
            ConvPadding::Same => {
                if stride != [1; D] {
                    return Err(invalid("same padding requires unit stride"));
                }
                w[2..]
                    .iter()
                    .zip(dilation)
                    .map(|(&k, d)| {
                        let total = (k - 1)
                            .checked_mul(d)
                            .ok_or_else(|| invalid("STDP kernel overflow"))?;
                        Ok([total / 2, total - total / 2])
                    })
                    .collect::<Result<_>>()?
            }
        };
        let conv = Conv {
            groups,
            stride: stride.to_vec(),
            dilation: dilation.to_vec(),
            padding,
            mode: padding_mode,
        };
        Self::new(weight, config, Some(conv))
    }
}

impl Conv {
    pub(super) fn prepare(
        &self,
        w: &[usize],
        pre: &GpuTensor,
        post: &GpuTensor,
        args: &mut [u32],
    ) -> Result<Option<GpuTensor>> {
        let mut padded = pre.shape().to_vec();
        let out = post.shape();
        // Seven vec4 uniforms. Spatial axes are fastest first, unused axes have unit extent.
        args[..24].fill(1);
        for (i, axis) in (0..self.stride.len()).rev().enumerate() {
            let n = pre.shape()[3 + axis];
            let [left, right] = self.padding[axis];
            let extent = n
                .checked_add(left)
                .and_then(|x| x.checked_add(right))
                .filter(|&v| v <= i32::MAX as usize)
                .ok_or_else(|| invalid("STDP padding overflow"))?;
            if (self.mode == ConvPaddingMode::Reflect && left.max(right) >= n)
                || (self.mode == ConvPaddingMode::Circular && left.max(right) > n)
            {
                return Err(invalid("STDP padding exceeds input extent"));
            }
            let last = (w[axis + 2] - 1)
                .checked_mul(self.dilation[axis])
                .ok_or_else(|| invalid("STDP kernel overflow"))?;
            if extent <= last || (extent - last - 1) / self.stride[axis] + 1 != out[3 + axis] {
                return Err(invalid("postsynaptic size disagrees with convolution"));
            }
            padded[axis + 3] = extent;
            args[i] = n as u32;
            args[4 + i] = extent as u32;
            args[8 + i] = out[3 + axis] as u32;
            args[12 + i] = w[2 + axis] as u32;
            args[16 + i] = self.stride[axis] as u32;
            args[20 + i] = self.dilation[axis] as u32;
            args[24 + i] = left as u32;
        }
        args[3] = pre.shape()[3..].iter().product::<usize>() as u32;
        args[11] = out[3..].iter().product::<usize>() as u32;
        args[15] = w[2..].iter().product::<usize>() as u32;
        args[19] = w[1] as u32;
        args[23] = (w[0] / self.groups) as u32;
        args[27] = match self.mode {
            ConvPaddingMode::Zeros => 0,
            ConvPaddingMode::Reflect => 1,
            ConvPaddingMode::Replicate => 2,
            ConvPaddingMode::Circular => 3,
        };
        let dest = (padded != pre.shape())
            .then(|| pre.gpu.allocate(&padded))
            .transpose()?;
        args[7] = padded[3..].iter().product::<usize>() as u32;
        Ok(dest)
    }
}
