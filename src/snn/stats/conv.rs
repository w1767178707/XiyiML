use super::{LayerStats, Signal, activity, add, invalid, overflow};
use crate::{
    Result, Tensor,
    nn::{ConfiguredConv, ConfiguredConvOptions, Conv2d, ConvPadding, ConvPaddingMode},
};

#[derive(Clone, Copy)]
struct Axis {
    size: usize,
    stride: usize,
    dilation: usize,
    before: usize,
    output: usize,
}

impl Axis {
    // How many windows use this input for this kernel tap? Inverting the map
    // avoids constructing a padded tensor even with large replication borders.
    fn uses(self, input: usize, tap: usize, mode: ConvPaddingMode) -> usize {
        let Self {
            size,
            stride,
            dilation,
            before,
            output,
        } = self;
        let origin = tap * dilation;
        let target = input + before;
        let hit = |index: usize| {
            usize::from(
                index >= origin
                    && (index - origin).is_multiple_of(stride)
                    && (index - origin) / stride < output,
            )
        };
        let regular = hit(target);
        match mode {
            ConvPaddingMode::Zeros => regular,
            ConvPaddingMode::Reflect => {
                let left = if input > 0 && input <= before {
                    hit(before - input)
                } else {
                    0
                };
                let right = if input + 1 < size {
                    hit(before + (size - 1) + (size - 1 - input))
                } else {
                    0
                };
                regular + left + right
            }
            ConvPaddingMode::Circular => {
                regular + target.checked_sub(size).map_or(0, hit) + hit(target + size)
            }
            ConvPaddingMode::Replicate if size == 1 => output,
            ConvPaddingMode::Replicate if input == 0 => {
                if origin > target {
                    0
                } else {
                    output.min((target - origin) / stride + 1)
                }
            }
            ConvPaddingMode::Replicate if input + 1 == size => {
                output.saturating_sub(target.saturating_sub(origin).div_ceil(stride))
            }
            ConvPaddingMode::Replicate => regular,
        }
    }
}

impl LayerStats {
    /// Ordinary or transposed ConvNd, including the Conv1d and Conv3d aliases.
    pub fn conv_nd(input: &Tensor, layer: &crate::nn::ConvNd, signal: Signal) -> Result<Self> {
        let config = layer.config();
        if config.transposed {
            return Self::transposed(input, layer, signal);
        }
        fn count<const D: usize>(
            x: &Tensor,
            layer: &crate::nn::ConvNd,
            signal: Signal,
        ) -> Result<LayerStats> {
            let c = layer.config();
            let array = |v: &[usize]| -> Result<[usize; D]> {
                v.try_into()
                    .map_err(|_| invalid("invalid convolution dimensions"))
            };
            let options = ConfiguredConvOptions {
                stride: array(&c.stride)?,
                padding: ConvPadding::Symmetric(array(&c.padding)?),
                dilation: array(&c.dilation)?,
                groups: c.groups,
                padding_mode: ConvPaddingMode::Zeros,
            };
            LayerStats::convolution(x, &layer.weight, layer.bias.as_ref(), options, signal)
        }
        match config.kernel_size.len() {
            1 => count::<1>(input, layer, signal),
            2 => count::<2>(input, layer, signal),
            3 => count::<3>(input, layer, signal),
            _ => Err(invalid("invalid convolution dimensions")),
        }
    }

    fn transposed(input: &Tensor, layer: &crate::nn::ConvNd, signal: Signal) -> Result<Self> {
        let c = layer.config();
        let d = c.kernel_size.len();
        let shape = input.shape();
        let oc = c.out_channels / c.groups;
        let ws = layer.weight.shape();
        if shape.len() <= d
            || shape.contains(&0)
            || shape[shape.len() - d - 1] != c.in_channels
            || ws.get(..2) != Some(&[c.in_channels, oc])
            || ws[2..] != c.kernel_size
        {
            return Err(invalid(
                "invalid transposed convolution statistics geometry",
            ));
        }
        let spatial = &shape[shape.len() - d..];
        let plane = spatial.iter().product::<usize>();
        let taps = c.kernel_size.iter().product::<usize>();
        let rows = input.numel() / (c.in_channels * plane);
        let mut outputs = rows.checked_mul(c.out_channels).ok_or_else(overflow)?;
        let mut extents = [0i128; 3];
        for i in 0..d {
            let n = (spatial[i] - 1) as i128 * c.stride[i] as i128 - 2 * c.padding[i] as i128
                + (c.kernel_size[i] - 1) as i128 * c.dilation[i] as i128
                + 1
                + c.output_padding[i] as i128;
            let out = usize::try_from(n).map_err(|_| overflow())?;
            outputs = outputs
                .checked_mul(out)
                .filter(|&v| v > 0 && v <= isize::MAX as usize / 8)
                .ok_or_else(overflow)?;
            extents[i] = n;
        }
        let sites = activity(input, c.in_channels * plane, signal)?;
        let mut stats = Self::synapse(
            input,
            &layer.weight,
            layer.bias.as_ref(),
            c.out_channels,
            outputs,
            &sites,
            signal,
        )?;
        // Scatter each input through the kernel. Cropped taps count only in the dense reference.
        add(&mut stats.dense_macs, (rows * plane) as u64, stats.weights)?;
        let mut degrees = vec![0u64; c.in_channels * taps];
        for (i, row) in layer.weight.data().chunks_exact(taps).enumerate() {
            for (tap, &w) in row.iter().enumerate() {
                if !w.is_finite() {
                    return Err(invalid("nonfinite synapse weight"));
                }
                if w != 0. {
                    degrees[(i / oc) * taps + tap] += 1;
                    stats.nonzero_weights += 1;
                }
            }
        }
        for offset in 0..plane {
            'kernel: for tap in 0..taps {
                let (mut x, mut k) = (offset, tap);
                for i in (0..d).rev() {
                    let out = (x % spatial[i]) as i128 * c.stride[i] as i128
                        + (k % c.kernel_size[i]) as i128 * c.dilation[i] as i128
                        - c.padding[i] as i128;
                    if !(0..extents[i]).contains(&out) {
                        continue 'kernel;
                    }
                    x /= spatial[i];
                    k /= c.kernel_size[i];
                }
                for ic in 0..c.in_channels {
                    let degree = degrees[ic * taps + tap];
                    stats.valid_connections += (oc * rows) as u64;
                    stats.nonzero_connections += degree * rows as u64;
                    stats.connect(sites[ic * plane + offset], degree, signal)?;
                }
            }
        }
        Ok(stats)
    }

    pub fn conv2d(input: &Tensor, layer: &Conv2d, signal: Signal) -> Result<Self> {
        let c = layer.config();
        if layer.weight.shape()
            != [
                c.out_channels,
                c.in_channels / c.groups,
                c.kernel_size[0],
                c.kernel_size[1],
            ]
        {
            return Err(invalid("convolution weight shape changed"));
        }
        let options = ConfiguredConvOptions {
            groups: c.groups,
            stride: c.stride,
            dilation: c.dilation,
            padding: ConvPadding::Symmetric(c.padding),
            padding_mode: ConvPaddingMode::Zeros,
        };
        Self::convolution(input, &layer.weight, layer.bias.as_ref(), options, signal)
    }

    /// Grouped 1D/2D/3D convolution, accepting any leading batch/time axes.
    pub fn conv<const D: usize>(
        input: &Tensor,
        layer: &ConfiguredConv<D>,
        signal: Signal,
    ) -> Result<Self> {
        Self::convolution(
            input,
            &layer.weight,
            layer.bias.as_ref(),
            layer.options(),
            signal,
        )
    }

    fn convolution<const D: usize>(
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        options: ConfiguredConvOptions<D>,
        signal: Signal,
    ) -> Result<Self> {
        let shape = input.shape();
        let ws = weight.shape();
        if !(1..=3).contains(&D)
            || ws.len() != D + 2
            || ws.contains(&0)
            || shape.len() <= D
            || shape.contains(&0)
            || options.groups == 0
            || !ws[0].is_multiple_of(options.groups)
            || options.stride.contains(&0)
            || options.dilation.contains(&0)
            || (options.padding == ConvPadding::Same && options.stride != [1; D])
        {
            return Err(invalid("invalid convolution statistics geometry"));
        }
        let spatial = &shape[shape.len() - D..];
        let channels = shape[shape.len() - D - 1];
        if ws[1].checked_mul(options.groups) != Some(channels) {
            return Err(invalid("convolution statistics channel mismatch"));
        }
        let outputs_per_group = ws[0] / options.groups;
        let plane = spatial.iter().product::<usize>();
        let rows = input.numel() / (channels * plane);
        let kernel = &ws[2..];
        let taps = kernel.iter().product::<usize>();
        let mut axes = Vec::with_capacity(D);
        let mut out_plane = 1usize;
        let mut padded = rows * channels;
        for i in 0..D {
            let size = spatial[i];
            let stride = options.stride[i];
            let dilation = options.dilation[i];
            let span = (kernel[i] - 1).checked_mul(dilation).ok_or_else(overflow)?;
            let [before, after] = match options.padding {
                ConvPadding::Valid => [0; 2],
                ConvPadding::Same => [span / 2, span - span / 2],
                ConvPadding::Symmetric(p) => [p[i]; 2],
                ConvPadding::Explicit(p) => p[i],
            };
            if (options.padding_mode == ConvPaddingMode::Reflect && before.max(after) >= size)
                || (options.padding_mode == ConvPaddingMode::Circular && before.max(after) > size)
            {
                return Err(invalid("convolution padding exceeds input boundary"));
            }
            let extent = size
                .checked_add(before)
                .and_then(|v| v.checked_add(after))
                .ok_or_else(overflow)?;
            padded = padded
                .checked_mul(extent)
                .filter(|&n| n <= isize::MAX as usize / 8)
                .ok_or_else(overflow)?;
            if span >= extent {
                return Err(invalid("convolution kernel exceeds padded input"));
            }
            let output = (extent - span - 1) / stride + 1;
            out_plane = out_plane.checked_mul(output).ok_or_else(overflow)?;
            axes.push(Axis {
                size,
                stride,
                dilation,
                before,
                output,
            });
        }
        let outputs = out_plane
            .checked_mul(rows)
            .and_then(|v| v.checked_mul(ws[0]))
            .filter(|&v| v <= isize::MAX as usize / 8)
            .ok_or_else(overflow)?;
        let sites = activity(input, channels * plane, signal)?;
        let mut stats = Self::synapse(input, weight, bias, ws[0], outputs, &sites, signal)?;
        add(&mut stats.dense_macs, outputs as u64, (ws[1] * taps) as u64)?;
        // Each group's output channels contribute to its own input channels only.
        let mut fanout = vec![0u64; channels * taps];
        for (oc, row) in weight.data().chunks_exact(ws[1] * taps).enumerate() {
            let base = (oc / outputs_per_group) * ws[1];
            for (ic, weights) in row.chunks_exact(taps).enumerate() {
                for (k, &w) in weights.iter().enumerate() {
                    if !w.is_finite() {
                        return Err(invalid("nonfinite convolution weight"));
                    }
                    if w != 0. {
                        fanout[k * channels + base + ic] += 1;
                        stats.nonzero_weights += 1;
                    }
                }
            }
        }
        let mut edge_count = vec![0u64; sites.len()];
        let mut kernel_index = [0usize; D];
        let mut valid = 0u64;
        for (k, degrees) in fanout.chunks_exact(channels).enumerate() {
            let mut index = k;
            for i in (0..D).rev() {
                kernel_index[i] = index % kernel[i];
                index /= kernel[i];
            }
            for offset in 0..plane {
                let mut index = offset;
                let mut uses = 1usize;
                for i in (0..D).rev() {
                    let coord = index % spatial[i];
                    index /= spatial[i];
                    uses *= axes[i].uses(coord, kernel_index[i], options.padding_mode);
                    if uses == 0 {
                        break;
                    }
                }
                if uses == 0 {
                    continue;
                }
                // Each partial count is bounded by the checked dense MAC total.
                valid += uses as u64;
                for (ic, &degree) in degrees.iter().enumerate() {
                    edge_count[ic * plane + offset] += degree * uses as u64;
                }
            }
        }
        stats.valid_connections = valid * channels as u64 * outputs_per_group as u64 * rows as u64;
        for (site, degree) in sites.into_iter().zip(edge_count) {
            stats.nonzero_connections += degree * rows as u64;
            stats.connect(site, degree, signal)?;
        }
        Ok(stats)
    }
}
