use super::{training::LayerStep, *};
use xiyiml::snn::layer::{TemporalWiseAttention, WsConv2d, WsLinear};

#[derive(Clone, Debug)]
pub(super) struct Standardized {
    weight: GpuTensor,
    bias: Option<GpuTensor>,
    gain: Option<GpuTensor>,
    conv: Option<GpuConv2d>,
    eps: f32,
}

impl Standardized {
    pub(super) fn lower(gpu: &Gpu, any: &dyn Any) -> Result<Option<Self>> {
        let (weight, bias, conv, gain, eps) = if let Some(l) = any.downcast_ref::<WsLinear>() {
            (
                gpu.upload(&l.module.weight)?,
                l.module.bias.as_ref().map(|b| gpu.upload(b)).transpose()?,
                None,
                &l.gain,
                l.eps(),
            )
        } else if let Some(c) = any.downcast_ref::<WsConv2d>() {
            let op = GpuConv2d::from_cpu(gpu, &c.module)?;
            (
                op.weight.clone(),
                op.bias.clone(),
                Some(op),
                &c.gain,
                c.eps(),
            )
        } else {
            return Ok(None);
        };
        let eps = eps as f32;
        if !eps.is_finite() || eps <= 0. {
            return Err(invalid(
                "weight standardization needs positive finite F32 epsilon",
            ));
        }
        let mut dims = weight.shape().to_vec();
        if dims.len() < 2 || weight.numel() / dims[0] < 2 {
            return Err(invalid("weight standardization needs fan-in > 1"));
        }
        dims[1..].fill(1);
        if gain.as_ref().is_some_and(|g| g.shape() != dims) {
            return Err(invalid("invalid standardization gain shape"));
        }
        let gain = gain.as_ref().map(|g| gpu.upload(g)).transpose()?;
        Ok(Some(Self {
            weight,
            bias,
            gain,
            eps,
            conv,
        }))
    }

    pub(super) fn parameters(&self) -> Vec<&GpuTensor> {
        std::iter::once(&self.weight)
            .chain(&self.bias)
            .chain(&self.gain)
            .collect()
    }

    fn normalize(&self, dy: Option<&GpuTensor>) -> Result<(GpuTensor, Option<GpuTensor>)> {
        let gpu = &self.weight.gpu;
        let shape = self.weight.shape();
        let rows = shape[0] as u32;
        let fan = self.weight.numel() as u32 / rows;
        let out = gpu.allocate(shape)?;
        let gain = self.gain.as_ref().map_or(&gpu.0.dummy, |g| &g.buffer);
        let dg = dy
            .map(|_| gpu.allocate(self.gain.as_ref().map_or(&shape[..1], GpuTensor::shape)))
            .transpose()?;
        let mut buffers = vec![&self.weight.buffer, gain, &out.buffer];
        if let (Some(dy), Some(dg)) = (dy, &dg) {
            if dy.shape() != shape {
                return Err(invalid("weight gradient shape mismatch"));
            }
            buffers.extend([&*dy.buffer, &*dg.buffer]);
        }
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &gpu.0.standardized[usize::from(dy.is_some())],
                &[
                    rows,
                    fan,
                    self.eps.to_bits(),
                    u32::from(self.gain.is_some()),
                ],
                &buffers,
                [rows.min(65535), rows.div_ceil(65535)],
            )
        })?;
        Ok((out, dg))
    }

    pub(super) fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        let weight = self.normalize(None)?.0;
        if let Some(conv) = &self.conv {
            let mut op = conv.clone();
            op.weight = weight;
            op.forward(x)
        } else {
            x.linear(&weight, self.bias.as_ref())
        }
    }

    pub(super) fn reverse(
        &self,
        x: &GpuTensor,
        dy: &GpuTensor,
        params: &[Tensor],
        step: &mut LayerStep<'_>,
        need_input: bool,
    ) -> Result<Option<GpuTensor>> {
        let gi = 1 + usize::from(self.bias.is_some());
        let gain = self.gain.as_ref().filter(|_| params[gi].requires_grad());
        let bias = self.bias.as_ref().filter(|_| params[1].requires_grad());
        let train = params[0].requires_grad();
        let dw = train || gain.is_some();
        let (dx, dw, db) = if let Some(c) = &self.conv {
            let mut op = c.clone();
            if need_input {
                op.weight = self.normalize(None)?.0;
            }
            op.backward_selected(x, dy, need_input, dw, bias.is_some())?
        } else {
            let [out, input] = self.weight.matrix()?;
            let rows = x.numel() / input;
            let dy = dy.reshape(&[rows, out])?;
            let dx = need_input
                .then(|| dy.matmul(&self.normalize(None)?.0)?.reshape(x.shape()))
                .transpose()?;
            let grad = dw
                .then(|| dy.matrix_product(&x.reshape(&[rows, input])?, true, false))
                .transpose()?;
            (dx, grad, Some(dy))
        };
        if let Some(g) = dw {
            let (dw, dg) = self.normalize(Some(&g))?;
            if train {
                step.apply(0, &self.weight, &dw)?;
            }
            if let (Some(g), Some(dg)) = (gain, dg) {
                step.apply(gi, g, &dg)?;
            }
        }
        if let (Some(b), Some(db)) = (bias, db) {
            step.apply(1, b, &db)?;
        }
        Ok(dx)
    }
}

#[derive(Debug, Clone)]
pub(super) struct TimeGate {
    pub(super) down: GpuTensor,
    pub(super) up: GpuTensor,
}

impl TimeGate {
    pub(super) fn new(gpu: &Gpu, layer: &TemporalWiseAttention) -> Result<Self> {
        let parameters = layer.parameters();
        Ok(Self {
            down: gpu.upload(&parameters[0])?,
            up: gpu.upload(&parameters[1])?,
        })
    }

    fn gate(&self, x: &GpuTensor) -> Result<[GpuTensor; 3]> {
        let dims = x.shape();
        if !matches!(dims.len(), 3 | 5) || dims[1] != self.down.shape()[1] {
            return Err(invalid(
                "temporal attention expects [B,T,F] or [B,T,C,H,W] with matching steps",
            ));
        }
        let (b, t) = (dims[0], dims[1]);
        let flat = x.reshape(&[b, t, x.numel() / b / t])?;
        let pooled = flat
            .mean_dim(2, false)?
            .concat(&flat.max_dim(2, false)?, 0)?;
        let hidden = pooled.linear_relu(&self.down, None)?;
        let logits = hidden
            .linear(&self.up, None)?
            .reshape(&[2, b, t])?
            .sum_dim(0, false)?;
        Ok([pooled, hidden, logits])
    }

    pub(super) fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        let [_, _, score] = self.gate(x)?;
        let mut dims = x.shape().to_vec();
        dims[2..].fill(1);
        x.mul(&score.sigmoid()?.reshape(&dims)?)
    }

    pub(super) fn reverse(
        &self,
        x: &GpuTensor,
        dy: &GpuTensor,
        params: &[Tensor],
        step: &mut LayerStep<'_>,
        need_input: bool,
    ) -> Result<Option<GpuTensor>> {
        let [pooled, hidden, score] = self.gate(x)?;
        let (b, t) = (x.shape()[0], x.shape()[1]);
        let f = x.numel() / b / t;
        let d = dy.mul(x)?.reshape(&[b, t, f])?.sum_dim(2, false)?;
        let d = score.activation_vjp(Activation::Sigmoid, &d)?;
        let d = d.concat(&d, 0)?;
        let dh = hidden.activation_vjp(Activation::Relu, &d.matmul(&self.up)?)?;
        let dx = if need_input {
            let branches = dh.matmul(&self.down)?;
            let avg = branches
                .narrow(0, 0, b)?
                .scale(1. / f as f32)?
                .reshape(&[b, t, 1])?;
            let peak = branches.narrow(0, b, b)?.reshape(&[b, t, 1, 1])?;
            // CPU gather sends the maximum branch to the first winner, even for tied spikes.
            let maxima =
                x.gpu
                    .adaptive_max_pool2d_backward(&x.reshape(&[b, t, 1, f])?, [1, 1], &peak)?;
            let direct = dy
                .reshape(&[b, t, f])?
                .mul(&score.sigmoid()?.reshape(&[b, t, 1])?)?;
            Some(
                direct
                    .add(&avg)?
                    .add(&maxima.reshape(&[b, t, f])?)?
                    .reshape(x.shape())?,
            )
        } else {
            None
        };
        if params[0].requires_grad() {
            step.apply(0, &self.down, &dh.matrix_product(&pooled, true, false)?)?;
        }
        if params[1].requires_grad() {
            step.apply(1, &self.up, &d.matrix_product(&hidden, true, false)?)?;
        }
        Ok(dx)
    }
}
