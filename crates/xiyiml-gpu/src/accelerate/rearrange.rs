use super::*;

#[derive(Debug, Clone)]
pub(crate) enum Rearrange {
    Unpool(crate::vision_ops::GpuMaxUnpool),
    Resize(nn::InterpolationOptions),
    Pixel(usize),
    Unpixel(usize),
    Channel(usize),
    Unflatten(isize, Vec<isize>),
    Unfold(nn::Unfold),
    Fold(nn::Fold),
    Pad(Vec<isize>, nn::PaddingMode),
}

impl Rearrange {
    fn spatial_pad<const N: usize>(any: &dyn Any) -> Option<Self> {
        let (padding, mode) = any
            .downcast_ref::<nn::ReflectionPad<N>>()
            .map(nn::ReflectionPad::config)
            .or_else(|| {
                any.downcast_ref::<nn::ReplicationPad<N>>()
                    .map(nn::ReplicationPad::config)
            })
            .or_else(|| {
                any.downcast_ref::<nn::CircularPad<N>>()
                    .map(nn::CircularPad::config)
            })?;
        Some(Self::Pad(padding.to_vec(), mode))
    }

    pub(crate) fn layer(any: &dyn Any) -> Option<Self> {
        if let Some(m) = any.downcast_ref::<nn::InterpolationOptions>() {
            Some(Self::Resize(m.clone()))
        } else if let Some(m) = any.downcast_ref::<nn::PixelShuffle>() {
            Some(Self::Pixel(m.factor()))
        } else if let Some(m) = any.downcast_ref::<nn::PixelUnshuffle>() {
            Some(Self::Unpixel(m.factor()))
        } else if let Some(m) = any.downcast_ref::<nn::ChannelShuffle>() {
            Some(Self::Channel(m.groups()))
        } else if let Some(m) = any.downcast_ref::<nn::Unfold>() {
            Some(Self::Unfold(*m))
        } else if let Some(m) = any.downcast_ref::<nn::Fold>() {
            Some(Self::Fold(*m))
        } else if let Some(m) = any.downcast_ref::<nn::Unflatten>() {
            Some(Self::Unflatten(m.dim(), m.sizes().to_vec()))
        } else {
            Self::spatial_pad::<2>(any)
                .or_else(|| Self::spatial_pad::<4>(any))
                .or_else(|| Self::spatial_pad::<6>(any))
        }
    }

    pub(super) fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        match self {
            Self::Resize(m) => x.interpolate_with_options(m),
            Self::Unpool(m) => m.forward(x),
            Self::Pixel(r) => x.pixel_shuffle(*r),
            Self::Unpixel(r) => x.pixel_unshuffle(*r),
            Self::Channel(g) => x.channel_shuffle(*g),
            Self::Unflatten(d, s) => x.unflatten(*d, s),
            Self::Unfold(m) => x.unfold(m),
            Self::Fold(m) => x.fold(m),
            Self::Pad(padding, mode) => {
                let rank = padding.len() / 2 + 1;
                if ![rank, rank + 1].contains(&x.shape().len()) {
                    return Err(bad("expected channel-first input with optional batch"));
                }
                x.pad(padding, *mode)
            }
        }
    }

    pub(super) fn reverse(&self, x: &GpuTensor, grad: &GpuTensor) -> Result<GpuTensor> {
        match self {
            Self::Resize(m) => x.interpolate_with_options_vjp(m, grad),
            Self::Unpool(m) => m.backward(grad),
            Self::Pixel(r) => grad.pixel_unshuffle(*r),
            Self::Unpixel(r) => grad.pixel_shuffle(*r),
            Self::Channel(g) => grad.channel_shuffle(x.shape()[1] / g),
            Self::Unflatten(..) => grad.reshape(x.shape()),
            Self::Unfold(m) => x.unfold_vjp(m, grad),
            Self::Fold(m) => x.fold_vjp(m, grad),
            Self::Pad(padding, mode) => x.pad_vjp(padding, *mode, grad),
        }
    }
}

fn bad(message: &str) -> Error {
    Error::InvalidShape(message.into())
}

impl GpuTensor {
    /// Split one axis without copying. A single -1 infers the remaining extent.
    pub fn unflatten(&self, dim: isize, sizes: &[isize]) -> Result<Self> {
        self.reshape_infer(&unflatten_shape(self.shape(), dim, sizes)?)
    }

    pub fn channel_shuffle(&self, groups: usize) -> Result<Self> {
        let split = channel_layout(self.shape(), groups)?;
        if split[1] == 1 || split[2] == 1 {
            return Ok(self.clone());
        }
        self.reshape(&split)?.transpose(1, 2)?.reshape(self.shape())
    }

    pub fn pixel_shuffle(&self, factor: usize) -> Result<Self> {
        self.pixels(factor, false)
    }

    pub fn pixel_unshuffle(&self, factor: usize) -> Result<Self> {
        self.pixels(factor, true)
    }

    fn pixels(&self, r: usize, inverse: bool) -> Result<Self> {
        let (shape, split, axes) = pixel_layout(self.shape(), r, inverse)?;
        if r == 1 {
            return Ok(self.clone());
        }
        self.reshape(&split)?.permute(&axes)?.reshape(&shape)
    }
}

pub(crate) fn unflatten_shape(input: &[usize], dim: isize, sizes: &[isize]) -> Result<Vec<isize>> {
    let rank = input.len() as isize;
    if sizes.is_empty() || dim < -rank || dim >= rank {
        return Err(bad("unflatten needs a valid axis and nonempty sizes"));
    }
    let axis = if dim < 0 {
        (dim + rank) as usize
    } else {
        dim as usize
    };
    let mut shape = input.iter().map(|&v| v as isize).collect::<Vec<_>>();
    shape.splice(axis..=axis, sizes.iter().copied());
    Ok(shape)
}

pub(crate) fn channel_layout(s: &[usize], groups: usize) -> Result<[usize; 4]> {
    if s.len() < 3 || groups == 0 || !s[1].is_multiple_of(groups) {
        return Err(bad(
            "channel shuffle requires rank >= 3 and positive groups dividing C",
        ));
    }
    Ok([s[0], groups, s[1] / groups, s[2..].iter().product()])
}

pub(crate) fn pixel_layout(
    input: &[usize],
    r: usize,
    inverse: bool,
) -> Result<(Vec<usize>, [usize; 5], [usize; 5])> {
    let [prefix @ .., channels, height, width] = input else {
        return Err(bad("pixel shuffle requires [...,C,H,W]"));
    };
    let (c, h, w) = (*channels, *height, *width);
    let square = r
        .checked_mul(r)
        .filter(|&v| v != 0)
        .ok_or_else(|| bad("invalid pixel shuffle factor"))?;
    let mut shape = prefix.to_vec();
    let batch: usize = prefix.iter().product();
    // Collapse the prefix with channels to keep the permutation rank fixed.
    if inverse {
        if !h.is_multiple_of(r) || !w.is_multiple_of(r) {
            return Err(bad("pixel unshuffle spatial dimensions mismatch"));
        }
        shape.extend([c * square, h / r, w / r]);
        Ok((shape, [batch * c, h / r, r, w / r, r], [0, 2, 4, 1, 3]))
    } else {
        if !c.is_multiple_of(square) {
            return Err(bad("pixel shuffle requires divisible channels"));
        }
        shape.extend([c / square, h * r, w * r]);
        Ok((shape, [batch * (c / square), r, r, h, w], [0, 3, 1, 4, 2]))
    }
}
