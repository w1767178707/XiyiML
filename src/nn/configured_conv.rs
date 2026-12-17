//! Convolution padding policies, composed with the existing safe spatial kernel.
use super::{ConvNd, ConvNdConfig, Module, PaddingMode, checked_elements, pad};
use crate::{Error, Result, Tensor, random::Rng};

/// Spatial-axis order, from first to last (H,W for 2D). Explicit pairs are
/// `[before, after]`, unlike the reversed order accepted by `nn::pad`.
/// Convolution options are nonnegative; use a separate pad operation to crop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvPadding<const D: usize> {
    Valid,
    Same,
    Symmetric([usize; D]),
    Explicit([[usize; 2]; D]),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ConvPaddingMode {
    #[default]
    Zeros,
    Reflect,
    Replicate,
    Circular,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConfiguredConvOptions<const D: usize> {
    pub stride: [usize; D],
    pub dilation: [usize; D],
    pub groups: usize,
    pub padding: ConvPadding<D>,
    pub padding_mode: ConvPaddingMode,
}
impl<const D: usize> Default for ConfiguredConvOptions<D> {
    fn default() -> Self {
        Self {
            stride: [1; D],
            dilation: [1; D],
            groups: 1,
            padding: ConvPadding::Valid,
            padding_mode: ConvPaddingMode::Zeros,
        }
    }
}
fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

impl<const D: usize> ConfiguredConvOptions<D> {
    fn pairs(&self, kernel: &[usize]) -> Result<[[usize; 2]; D]> {
        if !(1..=3).contains(&D)
            || kernel.len() != D
            || kernel.contains(&0)
            || self.groups == 0
            || self.stride.contains(&0)
            || self.dilation.contains(&0)
        {
            return Err(invalid(
                "configured convolution needs 1..=3 positive spatial axes, stride, dilation and groups",
            ));
        }
        if matches!(self.padding, ConvPadding::Same) && self.stride.iter().any(|&s| s != 1) {
            return Err(invalid("same convolution padding requires stride one"));
        }
        let mut pairs = [[0; 2]; D];
        for axis in 0..D {
            let effective = self.dilation[axis]
                .checked_mul(kernel[axis] - 1)
                .and_then(|v| v.checked_add(1))
                .ok_or_else(|| invalid("effective convolution kernel overflows"))?;
            pairs[axis] = match self.padding {
                ConvPadding::Valid => [0, 0],
                ConvPadding::Same => [(effective - 1) / 2, (effective - 1) - (effective - 1) / 2],
                ConvPadding::Symmetric(p) => [p[axis]; 2],
                ConvPadding::Explicit(p) => p[axis],
            };
            if pairs[axis].iter().any(|&p| p > isize::MAX as usize) {
                return Err(invalid("convolution padding exceeds signed index range"));
            }
        }
        Ok(pairs)
    }
}

fn configured<const D: usize>(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    options: ConfiguredConvOptions<D>,
) -> Result<Tensor> {
    let ws = weight.shape();
    if !(1..=3).contains(&D) || ws.len() != D + 2 || ws.contains(&0) {
        return Err(invalid(
            "configured convolution weight needs positive [out,in/groups,spatial...] shape",
        ));
    }
    let pairs = options.pairs(&ws[2..])?;
    let in_channels = ws[1]
        .checked_mul(options.groups)
        .ok_or_else(|| invalid("convolution channel count overflows"))?;
    if !ws[0].is_multiple_of(options.groups) || bias.is_some_and(|b| b.shape() != [ws[0]]) {
        return Err(invalid(
            "configured convolution groups or bias shape mismatch",
        ));
    }
    if !input.dtype().is_floating()
        || !weight.dtype().is_floating()
        || bias.is_some_and(|b| !b.dtype().is_floating())
    {
        return Err(invalid("configured convolution requires floating tensors"));
    }
    // The spatial kernel owns autocast and matching-dtype validation, including
    // mixed F32 masters and half activations under a caller autocast context.
    let shape = input.shape();
    let unbatched = shape.len() == D + 1;
    if shape.len() != D + 2 && !unbatched {
        return Err(invalid(
            "configured convolution requires batched or unbatched spatial input",
        ));
    }
    let channel_axis = usize::from(!unbatched);
    if shape[channel_axis] != in_channels || shape[channel_axis + 1..].contains(&0) {
        return Err(invalid(
            "configured convolution input channels or spatial shape mismatch",
        ));
    }
    checked_elements(&shape[channel_axis + 1..])?;
    let mut padded_shape = shape.clone();
    let mut output_shape = vec![if unbatched { 1 } else { shape[0] }, ws[0]];
    let mut padding = Vec::with_capacity(D * 2);
    for axis in 0..D {
        let size = shape[channel_axis + 1 + axis];
        let [before, after] = pairs[axis];
        match options.padding_mode {
            ConvPaddingMode::Reflect if before >= size || after >= size => {
                return Err(invalid(
                    "reflect padding must be smaller than the input spatial axis",
                ));
            }
            ConvPaddingMode::Circular if before > size || after > size => {
                return Err(invalid(
                    "circular convolution padding cannot wrap an input axis more than once",
                ));
            }
            _ => {}
        }
        let extent = size
            .checked_add(before)
            .and_then(|v| v.checked_add(after))
            .ok_or_else(|| invalid("padded convolution shape overflows"))?;
        padded_shape[channel_axis + 1 + axis] = extent;
        let effective = options.dilation[axis]
            .checked_mul(ws[axis + 2] - 1)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| invalid("effective kernel overflows"))?;
        if extent < effective {
            return Err(invalid(
                "configured convolution kernel exceeds padded input",
            ));
        }
        output_shape.push((extent - effective) / options.stride[axis] + 1);
    }
    checked_elements(&padded_shape)?;
    checked_elements(&output_shape)?;
    checked_elements(&padded_shape[channel_axis + 1..])?;
    checked_elements(&output_shape[2..])?;
    for pair in pairs.iter().rev() {
        padding.extend(pair.iter().map(|&v| v as isize));
    }
    let mode = match options.padding_mode {
        ConvPaddingMode::Zeros => PaddingMode::Constant(0.0),
        ConvPaddingMode::Reflect => PaddingMode::Reflect,
        ConvPaddingMode::Replicate => PaddingMode::Replicate,
        ConvPaddingMode::Circular => PaddingMode::Circular,
    };
    // Avoid allocating/copying the complete input for the common valid case.
    let input = if pairs.iter().all(|p| *p == [0, 0]) {
        input.clone()
    } else {
        pad(input, &padding, mode)?
    };
    let input = if unbatched {
        input.unsqueeze(0)?
    } else {
        input
    };
    let mut config = ConvNdConfig::new(in_channels, ws[0], ws[2..].to_vec());
    config.stride = options.stride.to_vec();
    config.dilation = options.dilation.to_vec();
    config.groups = options.groups;
    config.bias = bias.is_some();
    let convolution = ConvNd::from_tensors(config, weight.clone(), bias.cloned())?;
    let out = convolution.forward(&input)?;
    if unbatched {
        out.squeeze(Some(0))
    } else {
        Ok(out)
    }
}

macro_rules! functions {
    ($name:ident,$d:literal) => {
        /// Explicit-parameter convolution with same/valid or numeric padding,
        /// including reflected, replicated and circular boundary modes.
        pub fn $name(
            input: &Tensor,
            weight: &Tensor,
            bias: Option<&Tensor>,
            options: ConfiguredConvOptions<$d>,
        ) -> Result<Tensor> {
            configured(input, weight, bias, options)
        }
    };
}
functions!(conv1d_configured, 1);
functions!(conv2d_configured, 2);
functions!(conv3d_configured, 3);

/// Registered convolution with explicit padding policy. Parameters are shared
/// leaves; from_parameters preserves their identity and gradient-tracking flag.
/// This wrapper is for ordinary convolution, not transposed convolution.
#[derive(Debug)]
pub struct ConfiguredConv<const D: usize> {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    options: ConfiguredConvOptions<D>,
    expected_weight: Vec<usize>,
    training: bool,
}
impl<const D: usize> ConfiguredConv<D> {
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel: [usize; D],
        options: ConfiguredConvOptions<D>,
        bias: bool,
        rng: &mut Rng,
    ) -> Result<Self> {
        options.pairs(&kernel)?;
        if in_channels == 0
            || out_channels == 0
            || !in_channels.is_multiple_of(options.groups)
            || !out_channels.is_multiple_of(options.groups)
        {
            return Err(invalid(
                "configured convolution channels must be positive and divisible by groups",
            ));
        }
        let mut config = ConvNdConfig::new(in_channels, out_channels, kernel.to_vec());
        config.stride = options.stride.to_vec();
        config.dilation = options.dilation.to_vec();
        config.groups = options.groups;
        config.bias = bias;
        let layer = ConvNd::new(config, rng)?;
        Self::from_parameters(layer.weight, layer.bias, options)
    }
    pub fn from_parameters(
        weight: Tensor,
        bias: Option<Tensor>,
        options: ConfiguredConvOptions<D>,
    ) -> Result<Self> {
        let shape = weight.shape();
        if !(1..=3).contains(&D)
            || shape.len() != D + 2
            || shape.contains(&0)
            || !weight.is_leaf()
            || !weight.dtype().is_floating()
        {
            return Err(invalid(
                "registered configured convolution weight must be a positive floating leaf",
            ));
        }
        options.pairs(&shape[2..])?;
        if !shape[0].is_multiple_of(options.groups)
            || shape[1].checked_mul(options.groups).is_none()
            || bias.as_ref().is_some_and(|b| {
                !b.is_leaf() || b.shape() != [shape[0]] || b.dtype() != weight.dtype()
            })
        {
            return Err(invalid(
                "registered convolution bias or group configuration mismatch",
            ));
        }
        Ok(Self {
            weight,
            bias,
            options,
            expected_weight: shape,
            training: true,
        })
    }
    pub fn options(&self) -> ConfiguredConvOptions<D> {
        self.options
    }

    /// Effective [before, after] padding per spatial axis, in kernel order.
    pub fn padding_pairs(&self) -> Result<[[usize; 2]; D]> {
        if self.weight.shape() != self.expected_weight {
            return Err(invalid("configured convolution weight shape changed"));
        }
        self.options.pairs(&self.expected_weight[2..])
    }
}
impl<const D: usize> Module for ConfiguredConv<D> {
    fn forward_with_state(
        &self,
        input: &Tensor,
        state: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        let weight = state.get("weight")?;
        if weight.shape() != self.expected_weight {
            return Err(invalid("configured convolution weight shape changed"));
        }
        let bias = self.bias.as_ref().map(|_| state.get("bias")).transpose()?;
        configured(input, weight, bias, self.options)
    }
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if self.weight.shape() != self.expected_weight {
            return Err(invalid("configured convolution weight shape changed"));
        }
        configured(input, &self.weight, self.bias.as_ref(), self.options)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut values = vec![("weight".into(), self.weight.clone())];
        if let Some(b) = &self.bias {
            values.push(("bias".into(), b.clone()));
        }
        values
    }
    fn train(&mut self) {
        self.training = true;
    }
    fn eval(&mut self) {
        self.training = false;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}
pub type ConfiguredConv1d = ConfiguredConv<1>;
pub type ConfiguredConv2d = ConfiguredConv<2>;
pub type ConfiguredConv3d = ConfiguredConv<3>;
