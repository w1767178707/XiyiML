use super::*;
use spikes::finite;
use xiyiml::{
    nn::Module,
    snn::{
        Surrogate,
        coding::{FewSpikeNode, HgNode, OutlierAwareThresholdNode},
    },
};

/// A snapshot of a fixed few-spike decoder. Inputs and gate sums must be finite.
#[derive(Debug, Clone)]
pub struct GpuFewSpike {
    table: GpuTensor,
    params: [u32; 16],
}

impl GpuFewSpike {
    pub fn from_cpu(gpu: &Gpu, node: &FewSpikeNode) -> Result<Self> {
        Self::new(gpu, node, node.k(), node.surrogate(), None)
    }

    pub fn from_hg(gpu: &Gpu, node: &HgNode) -> Result<Self> {
        Self::new(gpu, node, node.k(), node.surrogate(), None)
    }

    pub fn from_outlier_aware(gpu: &Gpu, node: &OutlierAwareThresholdNode) -> Result<Self> {
        Self::new(
            gpu,
            node,
            node.k(),
            node.surrogate(),
            Some(node.outlier_bounds()),
        )
    }

    fn new(
        gpu: &Gpu,
        node: &dyn Module,
        k: usize,
        surrogate: Surrogate,
        bounds: Option<(f64, Option<f64>)>,
    ) -> Result<Self> {
        let buffers = node.named_buffers();
        let lookup = |name: &str| buffers.iter().find(|(n, _)| n == name).map(|(_, t)| t);
        let gates = lookup("gate_thresholds");
        let rows = if bounds.is_some() {
            2
        } else {
            1 + gates.map_or(0, Tensor::numel)
        };
        gpu.bytes(&[3, rows, k])?;
        let mut table = Vec::with_capacity(3 * rows * k + gates.map_or(0, Tensor::numel));
        for name in ["theta", "h", "d", "gate_thresholds"] {
            let Some(t) = lookup(name) else {
                if name == "gate_thresholds" {
                    break;
                }
                return Err(invalid("missing few-spike coefficients"));
            };
            if !t.dtype().is_floating()
                || t.requires_grad()
                || (name != "gate_thresholds" && t.numel() != rows * k)
            {
                return Err(invalid("invalid few-spike buffers"));
            }
            for v in t.data() {
                table.push(finite(v)?);
            }
        }
        if table[3 * rows * k..].windows(2).any(|w| w[0] >= w[1]) {
            return Err(invalid("few-spike gates must increase strictly in F32"));
        }
        let mut params = [0; 16];
        params[1] = k as u32;
        params[2] = rows as u32;
        if let Some((split, cap)) = bounds {
            params[3] = 1;
            params[4] = finite(split)?.to_bits();
            params[5] = finite(cap.unwrap_or(0.))?.to_bits();
        }
        spikes::set_surrogate(&mut params, surrogate)?;
        let shape = vec![table.len()];
        Ok(Self {
            table: gpu.upload(&Tensor::from_f32_values(table, shape)?)?,
            params,
        })
    }

    /// Sum the K weighted emissions per input element.
    pub fn single_step(&self, x: &GpuTensor) -> Result<GpuTensor> {
        self.run(x, false, None)
    }

    /// Decode the sum of K time-major frames, keeping the K emissions separate.
    pub fn multi_step(&self, x: &GpuTensor) -> Result<GpuTensor> {
        self.run(x, true, None)
    }

    pub fn single_step_vjp(&self, x: &GpuTensor, grad: &GpuTensor) -> Result<GpuTensor> {
        self.run(x, false, Some(grad))
    }

    pub fn multi_step_vjp(&self, x: &GpuTensor, grad: &GpuTensor) -> Result<GpuTensor> {
        self.run(x, true, Some(grad))
    }

    fn run(&self, x: &GpuTensor, sequence: bool, grad: Option<&GpuTensor>) -> Result<GpuTensor> {
        let gpu = &self.table.gpu;
        gpu.check(x)?;
        let mut p = self.params;
        let k = p[1] as usize;
        if x.tokens.is_some() || (sequence && x.shape().first() != Some(&k)) {
            return Err(invalid("expected F32 activations or K time-major frames"));
        }
        if let Some(dy) = grad {
            gpu.check(dy)?;
            if dy.tokens.is_some() || dy.shape() != x.shape() {
                return Err(invalid("few-spike gradient must match input"));
            }
        }
        p[0] = (x.numel() / if sequence { k } else { 1 }) as u32;
        p[6] = sequence as u32;
        p[7] = grad.is_some() as u32;
        let groups = p[0].div_ceil(128);
        let y = gpu.allocate(x.shape())?;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &gpu.0.few_spike,
                &p,
                &[
                    &x.buffer,
                    &self.table.buffer,
                    &grad.unwrap_or(x).buffer,
                    &y.buffer,
                ],
                [groups.min(65535), groups.div_ceil(65535)],
            )
        })?;
        Ok(y)
    }
}
