//! F64 binding of the standard HH sequence and temporal-mean layer.
use super::*;
use xiyiml::{
    nn::{Module, StepMode},
    optim::AdamConfig,
    snn::SpikingLayer,
};

type Value = GpuCableTensor64;
type Gradients = GpuCableGradients<Value>;

#[derive(Debug, Clone)]
pub struct GpuHhLayer64<'a> {
    source: &'a SpikingLayer<HhCable>,
    pub(super) cell: GpuHhCable64,
    pub(super) mode: StepMode,
    active: Vec<bool>,
}

impl Gpu {
    pub fn accelerate_hh_f64<'a>(
        &self,
        layer: &'a SpikingLayer<HhCable>,
    ) -> Result<GpuHhLayer64<'a>> {
        GpuHhLayer64::resident(layer, GpuHhCable64::from_cpu_f64(self, layer.cell())?)
    }
}

impl<'a> GpuHhLayer64<'a> {
    pub(super) fn resident(layer: &'a SpikingLayer<HhCable>, cell: GpuHhCable64) -> Result<Self> {
        let mode = layer.step_mode().unwrap_or(StepMode::BatchFirst);
        if mode == StepMode::Single {
            return Err(invalid(
                "use single_step_with_state for stateful HH inference",
            ));
        }
        Ok(GpuHhLayer64 {
            cell,
            mode,
            source: layer,
            active: layer
                .parameters()
                .iter()
                .map(Tensor::requires_grad)
                .collect(),
        })
    }
}

pub(super) struct Layout {
    ordered: Vec<usize>,
    time_major: Vec<usize>,
    axis: usize,
}

impl Layout {
    pub(super) fn new(input: &Value, mode: StepMode) -> Result<Self> {
        let ordered = input.shape().to_vec();
        if ordered.len() < 3 {
            return Err(invalid("expected time, batch and compartment axes"));
        }
        let axis = match mode {
            StepMode::BatchFirst => 1,
            StepMode::TimeLast => ordered.len() - 1,
            _ => 0,
        };
        let mut time_major = ordered.clone();
        let t = time_major.remove(axis);
        time_major.insert(0, t);
        Ok(Self {
            ordered,
            time_major,
            axis,
        })
    }
    pub(super) fn convert(&self, x: &Value, op: u32) -> Result<Value> {
        let shape = match op {
            1 => self.ordered.as_slice(),
            2 => &self.time_major[1..],
            _ => &self.time_major,
        };
        let src = match op {
            0 => self.ordered.as_slice(),
            3 => &self.time_major[1..],
            _ => &self.time_major,
        };
        if x.shape() != src {
            return Err(invalid("F64 cable layer tensor shape mismatch"));
        }
        if self.axis == 0 && op <= 1 {
            return Ok(x.clone());
        }
        let gpu = x.gpu();
        let pipeline = gpu.cached_program(
            &gpu.0.cable_layout64,
            ["arrange"],
            &[],
            include_str!("../cable_layout64.wgsl"),
        )?;
        let out = Value::allocate(gpu, shape)?;
        let outer = self.ordered[..self.axis].iter().product::<usize>();
        let inner = self.ordered[self.axis + 1..].iter().product::<usize>();
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &pipeline[0],
                &[self.time_major[0] as u32, outer as u32, inner as u32, op],
                &[x.buffer(), out.buffer()],
                grid_for_cable(out.numel() as u32),
            )?;
            Ok(out)
        })
    }
}

impl<'a> GpuHhLayer64<'a> {
    pub fn gpu(&self) -> &Gpu {
        &self.cell.gpu
    }
    pub fn source(&self) -> &'a SpikingLayer<HhCable> {
        self.source
    }
    pub fn sync_to_cpu(&self) -> Result<()> {
        let weights = self
            .cell
            .parameters()
            .iter()
            .map(|v| v.to_cpu())
            .collect::<Result<Vec<_>>>()?;
        for (target, value) in self.source.parameters().iter().zip(weights) {
            target.assign(&value.data())?;
        }
        Ok(())
    }
    pub fn adam(&self, config: AdamConfig) -> Result<GpuCableAdam64> {
        self.check_active()?;
        self.cell.adam(config)
    }
    fn check_active(&self) -> Result<()> {
        if !self.active.iter().any(|&v| v)
            || !self
                .source
                .parameters()
                .iter()
                .map(Tensor::requires_grad)
                .eq(self.active.iter().copied())
        {
            return Err(invalid(
                "no trainable F64 HH parameters or frozen flags changed, rebind the layer",
            ));
        }
        Ok(())
    }
    pub fn predict(&self, x: &Tensor) -> Result<Tensor> {
        self.predict_prepared(&self.gpu().upload_cable_f64(x)?)
    }
    pub fn predict_prepared(&self, x: &Value) -> Result<Tensor> {
        x.check(self.gpu())?;
        let layout = Layout::new(x, self.mode)?;
        self.gpu()
            .segment(|| {
                let (y, _) = self
                    .cell
                    .multi_step_with_state(&layout.convert(x, 0)?, None)?;
                layout.convert(&y, if self.source.is_rate() { 2 } else { 1 })
            })?
            .to_cpu()
    }
    fn gradients(&self, x: &Value, seed: &Value, mse: bool) -> Result<(Value, Gradients)> {
        x.check(self.gpu())?;
        seed.check(self.gpu())?;
        let layout = Layout::new(x, self.mode)?;
        let rate = self.source.is_rate();
        self.gpu().segment(|| {
            let pass = self.cell.training(&layout.convert(x, 0)?, None)?;
            let output = layout.convert(pass.output(), if rate { 2 } else { 1 })?;
            let (loss, dy) = if mse {
                pass.mse_seed(&output, seed)?
            } else {
                (output, seed.clone())
            };
            let mut g = pass.backward(&layout.convert(&dy, if rate { 3 } else { 0 })?, None)?;
            if !mse {
                g.grad_input = layout.convert(&g.grad_input, 1)?;
            }
            Ok((loss, g))
        })
    }
    pub fn vjp(&self, x: &Tensor, dy: &Tensor) -> Result<ModelGradients> {
        let (out, g) = self.gradients(
            &self.gpu().upload_cable_f64(x)?,
            &self.gpu().upload_cable_f64(dy)?,
            false,
        )?;
        let deriv = std::iter::once(g.grad_channels)
            .chain(g.grad_synapse_log_gains)
            .chain(g.grad_geometry_log_gains);
        let parameters = self
            .source
            .parameters()
            .into_iter()
            .zip(deriv)
            .map(|(t, d)| Ok((t.id(), t.requires_grad().then(|| d.to_cpu()).transpose()?)))
            .collect::<Result<_>>()?;
        Ok(ModelGradients {
            outputs: vec![out.to_cpu()?],
            inputs: vec![Some(g.grad_input.to_cpu()?)],
            parameters,
        })
    }
    fn apply(
        &mut self,
        g: &Gradients,
        lr: f64,
        adam: Option<&mut GpuCableAdam64>,
        check: UpdateCheck<'_>,
    ) -> Result<Option<f64>> {
        self.check_active()?;
        if let Some(a) = adam {
            a.update(&mut self.cell, g, &self.active, check)
        } else {
            self.cell.sgd_active(g, lr, &self.active, check)
        }
    }
    pub fn step_gradients(
        &mut self,
        x: &Tensor,
        dy: &Tensor,
        lr: f64,
        adam: Option<&mut GpuCableAdam64>,
    ) -> Result<()> {
        let (_, g) = self.gradients(
            &self.gpu().upload_cable_f64(x)?,
            &self.gpu().upload_cable_f64(dy)?,
            false,
        )?;
        self.apply(&g, lr, adam, UpdateCheck::Checked).map(drop)
    }
    pub fn train_mse(
        &mut self,
        x: &Value,
        target: &Value,
        lr: f64,
        adam: Option<&mut GpuCableAdam64>,
    ) -> Result<f64> {
        let (loss, g) = self.gradients(x, target, true)?;
        self.apply(&g, lr, adam, UpdateCheck::Mse(&loss))?
            .ok_or_else(|| invalid("missing HH MSE loss"))
    }
}
