use super::*;
use nn::{ConfiguredConv, ConvNdConfig, ConvPaddingMode, PaddingMode};

#[derive(Debug, Clone)]
pub(super) struct Convolution {
    pub(super) layer: GpuConv2d,
    pub(super) padding: Option<(Vec<isize>, PaddingMode)>,
}

impl Convolution {
    pub(super) fn lower(gpu: &Gpu, any: &dyn Any) -> Result<Option<Self>> {
        let layer = if let Some(l) = any.downcast_ref::<ConfiguredConv<1>>() {
            return Self::configured(gpu, l).map(Some);
        } else if let Some(l) = any.downcast_ref::<ConfiguredConv<2>>() {
            return Self::configured(gpu, l).map(Some);
        } else if let Some(l) = any.downcast_ref::<ConfiguredConv<3>>() {
            return Self::configured(gpu, l).map(Some);
        } else if let Some(l) = any.downcast_ref::<nn::Conv2d>() {
            GpuConv2d::from_cpu(gpu, l)?
        } else if let Some(l) = any.downcast_ref::<nn::ConvNd>()
            && l.config().kernel_size.len() <= 3
        {
            GpuConv2d::from_nd(gpu, l)?
        } else if let Some(l) = any.downcast_ref::<nn::ConvTranspose1d>() {
            GpuConv2d::from_nd(gpu, l)?
        } else if let Some(l) = any.downcast_ref::<nn::ConvTranspose2d>() {
            GpuConv2d::from_nd(gpu, l)?
        } else if let Some(l) = any.downcast_ref::<nn::ConvTranspose3d>() {
            GpuConv2d::from_nd(gpu, l)?
        } else {
            return Ok(None);
        };
        Ok(Some(Self {
            layer,
            padding: None,
        }))
    }

    fn configured<const D: usize>(gpu: &Gpu, l: &ConfiguredConv<D>) -> Result<Self> {
        let (cfg, padding) = configured_spec(l)?;
        let layer = GpuConv2d::from_tensors(
            &cfg,
            gpu.upload(&l.weight)?,
            l.bias.as_ref().map(|b| gpu.upload(b)).transpose()?,
        )?;
        Ok(Self { layer, padding })
    }
    fn padded(&self, x: &GpuTensor, pad: &[isize], mode: PaddingMode) -> Result<GpuTensor> {
        let d = self.layer.spatial_rank();
        let shape = x.shape();
        if !matches!(shape.len().checked_sub(d), Some(1 | 2))
            || shape[shape.len() - d - 1] != self.layer.config().in_channels
        {
            return Err(invalid(
                "configured convolution input rank or channel mismatch",
            ));
        }
        if matches!(mode, PaddingMode::Circular)
            && pad
                .as_chunks::<2>()
                .0
                .iter()
                .zip(shape.iter().rev())
                .any(|(p, &n)| p[0] as usize > n || p[1] as usize > n)
        {
            return Err(invalid("circular convolution padding exceeds one wrap"));
        }
        x.pad(pad, mode)
    }
    pub(super) fn forward(&self, x: &GpuTensor, relu: bool) -> Result<GpuTensor> {
        if let Some(rounding) = x.gpu.rounded_operands() {
            let mut rounded = self.clone();
            rounded.layer.weight = self.layer.weight.round_precision(rounding)?;
            let bias = rounded.layer.take_bias();
            let raw = rounded.run_forward(&x.round_precision(rounding)?, false)?;
            return raw.round_with_bias(rounding, bias.as_ref(), self.layer.spatial_rank(), relu);
        }
        self.run_forward(x, relu)
    }
    fn run_forward(&self, x: &GpuTensor, relu: bool) -> Result<GpuTensor> {
        let padded;
        let x = if let Some((pad, mode)) = &self.padding {
            padded = self.padded(x, pad, *mode)?;
            &padded
        } else {
            x
        };
        if relu {
            self.layer.forward_relu(x)
        } else {
            self.layer.forward(x)
        }
    }
    pub(super) fn backward_selected(
        &self,
        x: &GpuTensor,
        dy: &GpuTensor,
        need_input: bool,
        need_weight: bool,
        need_bias: bool,
    ) -> Result<(Option<GpuTensor>, Option<GpuTensor>, Option<GpuTensor>)> {
        if let Some(rounding) = x.gpu.rounded_operands() {
            let mut rounded = self.clone();
            if need_input {
                rounded.layer.weight = self.layer.weight.round_precision(rounding)?;
            }
            let input = if need_weight {
                x.round_precision(rounding)?
            } else {
                x.clone()
            };
            let (dx, dw, db) = rounded.run_backward(
                &input,
                &dy.round_precision(rounding)?,
                need_input,
                need_weight,
                need_bias,
            )?;
            let cast = |v: Option<GpuTensor>| v.map(|t| t.round_precision(rounding)).transpose();
            return Ok((cast(dx)?, cast(dw)?, cast(db)?));
        }
        self.run_backward(x, dy, need_input, need_weight, need_bias)
    }

    fn run_backward(
        &self,
        x: &GpuTensor,
        dy: &GpuTensor,
        need_input: bool,
        need_weight: bool,
        need_bias: bool,
    ) -> Result<(Option<GpuTensor>, Option<GpuTensor>, Option<GpuTensor>)> {
        let Some((pad, mode)) = &self.padding else {
            return self
                .layer
                .backward_selected(x, dy, need_input, need_weight, need_bias);
        };
        let padded = self.padded(x, pad, *mode)?;
        let (dx, dw, db) =
            self.layer
                .backward_selected(&padded, dy, need_input, need_weight, need_bias)?;
        let dx = dx.map(|g| x.pad_vjp(pad, *mode, &g)).transpose()?;
        Ok((dx, dw, db))
    }
}

pub(crate) type Border = Option<(Vec<isize>, PaddingMode)>;
pub(crate) fn configured_spec<const D: usize>(
    l: &ConfiguredConv<D>,
) -> Result<(ConvNdConfig, Border)> {
    let options = l.options();
    let pairs = l.padding_pairs()?;
    let shape = l.weight.shape();
    let mut cfg = ConvNdConfig::new(shape[1] * options.groups, shape[0], shape[2..].to_vec());
    cfg.stride = options.stride.to_vec();
    cfg.dilation = options.dilation.to_vec();
    cfg.groups = options.groups;
    cfg.bias = l.bias.is_some();
    // Symmetric zero padding can be folded into the regular convolution kernel.
    let padding = if pairs.iter().all(|p| *p == [0, 0]) {
        None
    } else if options.padding_mode == ConvPaddingMode::Zeros && pairs.iter().all(|[a, b]| a == b) {
        cfg.padding = pairs.iter().map(|p| p[0]).collect();
        None
    } else {
        let mode = match options.padding_mode {
            ConvPaddingMode::Zeros => PaddingMode::Constant(0.),
            ConvPaddingMode::Reflect => PaddingMode::Reflect,
            ConvPaddingMode::Replicate => PaddingMode::Replicate,
            ConvPaddingMode::Circular => PaddingMode::Circular,
        };
        Some((
            pairs
                .into_iter()
                .rev()
                .flatten()
                .map(|v| v as isize)
                .collect(),
            mode,
        ))
    };
    Ok((cfg, padding))
}
