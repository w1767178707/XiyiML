//! Use the compact kernels for both module descriptions and equivalent
//! functions. Keep their existing graph metadata for checkpoint compatibility.
use super::*;
use rearrange::Rearrange;

impl Bridge {
    pub(super) fn transform(&self, x: &V, back: Option<(&V, &V)>) -> Option<Result<V>> {
        let dy = back.map(|(_, dy)| dy);
        let upsample =
            |l: &nn::Upsample| x.resize16(&l.output_size, l.mode, l.align_corners, false, None, dy);
        Some(match &self.layer {
            Some(FloatLayer::Pure(op)) => match op.as_ref() {
                Kernel::Glu(axis) => x.glu16(*axis, dy),
                Kernel::LocalNorm(layer) => x.local16(layer, back),
                Kernel::Resample(l) => upsample(l),
                Kernel::Rearrange(op) => match op.as_ref() {
                    Rearrange::Pixel(r) => match dy {
                        Some(g) => g.pixel_unshuffle(*r),
                        None => x.pixel_shuffle(*r),
                    },
                    Rearrange::Unpixel(r) => match dy {
                        Some(g) => g.pixel_shuffle(*r),
                        None => x.pixel_unshuffle(*r),
                    },
                    Rearrange::Channel(groups) => match dy {
                        Some(g) => g.channel_shuffle(x.shape()[1] / groups),
                        None => x.channel_shuffle(*groups),
                    },
                    Rearrange::Unflatten(dim, sizes) => match dy {
                        Some(g) => g.reshape(x.shape()),
                        None => x.unflatten(*dim, sizes),
                    },
                    Rearrange::Resize(options) => x.resize_options16(options, dy),
                    Rearrange::Pad(padding, mode) => {
                        let rank = padding.len() / 2 + 1;
                        if ![rank, rank + 1].contains(&x.shape().len()) {
                            return Some(Err(invalid(
                                "expected channel-first input with optional batch",
                            )));
                        }
                        x.pad16(padding, *mode, dy)
                    }
                    _ => return None,
                },
                _ => return None,
            },
            None => match &self.route.steps.last()?.op {
                Op::Function(F::Transpose(a, b)) => dy.unwrap_or(x).transpose(*a, *b),
                Op::Function(F::Glu(axis)) => x.glu16(*axis, dy),
                Op::Function(F::Pad(padding, mode)) => x.pad16(padding, *mode, dy),
                Op::Function(F::Interpolate(l)) => upsample(l),
                Op::Function(F::InterpolateAntialias(size, mode, align)) => {
                    x.resize16(size, *mode, *align, true, None, dy)
                }
                _ => return None,
            },
            _ => return None,
        })
    }
}
