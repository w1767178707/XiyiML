//! Compile the primal and one directional derivative into a paired lane.
//! One reverse scan returns both the gradient and its directional derivative.
use super::*;

pub(in crate::accelerate) struct Directional<V = GpuTensor> {
    pub(in crate::accelerate) cell: Arc<Recurrence<V>>,
    pub(in crate::accelerate) params: Vec<V>,
}
pub(in crate::accelerate) struct Product<V = GpuTensor> {
    pub value: [V; 2],
    pub state: Option<V>,
    pub products: Vec<V>,
}

impl<V: Lane> Recurrence<V> {
    pub(in crate::accelerate) fn directional(
        &self,
        params: &[V],
        direction: &[V],
        gpu: &Gpu,
    ) -> Result<Directional<V>> {
        if direction.len() != params.len() {
            return Err(invalid("spike parameter direction count mismatch"));
        }
        let cell = self.directional.compiled(|| {
            let mut shapes = Vec::new();
            let mut slots = self.statics.clone();
            let mut weights = params.iter();
            for v in &self.statics {
                let t = v
                    .as_ref()
                    .or_else(|| weights.next())
                    .ok_or_else(|| invalid("missing spike parameter"))?;
                shapes.push(t.shape().to_vec());
                slots.push(if v.is_some() {
                    Some(V::allocate(gpu, t.shape())?)
                } else {
                    None
                });
            }
            shapes.extend_from_within(..);
            let mut cell = Self::compile(
                gpu,
                self.program.clone(),
                shapes,
                slots,
                self.mode,
                self.rate,
                true,
            )?;
            cell.clif_training = self.clif_training;
            cell.channel_axis = self.channel_axis;
            Ok(cell)
        })?;
        Ok(Directional {
            cell,
            params: [params, direction].concat(),
        })
    }
}

fn pair<V: Lane>([a, b]: [&V; 2], channels: usize, last: bool) -> Result<V> {
    if a.shape() != b.shape() || a.token_info().is_some() || b.token_info().is_some() {
        return Err(invalid(
            "spike tangent must match the floating point primal",
        ));
    }
    let dim = a
        .shape()
        .len()
        .checked_sub(usize::from(last) + usize::from(channels > 1))
        .ok_or_else(|| invalid("spike tangent is missing a channel axis"))?;
    if channels == 1 {
        let mut shape = a.shape().to_vec();
        shape.insert(dim, 1);
        a.view(&shape)?.concat(&b.view(&shape)?, dim)
    } else {
        a.concat(b, dim)
    }
}
fn split<V: Lane>(x: &V, channels: usize, last: bool) -> Result<[V; 2]> {
    let mut shape = x.shape().to_vec();
    let d = shape.len() - 1 - usize::from(last);
    if channels == 1 {
        shape.remove(d);
    } else {
        shape[d] = channels;
    }
    let half = |i| x.narrow(d, i * channels, channels)?.view(&shape);
    Ok([half(0)?, half(1)?])
}

impl<V: Lane> Directional<V> {
    pub(in crate::accelerate) fn apply(
        &self,
        x: [&V; 2],
        initial: Option<&V>,
        dy: Option<[&V; 2]>,
        terminal: Option<&V>,
        capture: Capture,
    ) -> Result<Product<V>> {
        let c = &self.cell;
        let last = c.mode == StepMode::TimeLast;
        let input = pair(x, c.inputs / 2, last)?;
        let seed = dy
            .map(|g| pair(g, c.outputs / 2, last && !c.rate))
            .transpose()?;
        let pass = c.run(
            &input,
            &self.params,
            seed.as_ref(),
            initial,
            terminal,
            capture,
        )?;
        let value = if dy.is_some() {
            split(&pass.value, c.inputs / 2, last)?
        } else {
            split(&pass.value, c.outputs / 2, last && !c.rate)?
        };
        let products = pass
            .gradients
            .into_iter()
            .skip(self.params.len() / 2)
            .collect();
        Ok(Product {
            value,
            state: pass.state,
            products,
        })
    }
}

/// The same cell only occurs under one layout in a bound graph.
#[derive(Clone, Debug)]
pub(crate) struct SpikeDerivatives<V = GpuTensor>(Arc<std::sync::OnceLock<Arc<Recurrence<V>>>>);

impl<V> Default for SpikeDerivatives<V> {
    fn default() -> Self {
        Self(Arc::default())
    }
}

impl<V> SpikeDerivatives<V> {
    /// Cache only successful compilations. If two callers compile concurrently,
    /// both use the first successful pipeline published for this binding.
    pub(in crate::accelerate) fn compiled(
        &self,
        build: impl FnOnce() -> Result<Recurrence<V>>,
    ) -> Result<Arc<Recurrence<V>>> {
        if let Some(cell) = self.0.get() {
            return Ok(cell.clone());
        }
        let cell = Arc::new(build()?);
        Ok(self.0.get_or_init(|| cell).clone())
    }
}

impl Directional {
    pub(in crate::accelerate) fn from_layer(
        layer: &Kernel<'_>,
        dw: &[GpuTensor],
        gpu: &Gpu,
    ) -> Result<Option<Self>> {
        match layer {
            Kernel::Registered(r) if let Some(cell) = r.recurrence() => {
                cell.directional(&r.params, dw, gpu).map(Some)
            }
            Kernel::Spikes(n, mode, rate) => {
                let cell = n.derivatives.compiled(|| {
                    let program = n.derivative_program()?;
                    let count = 2 * program.trainable.len();
                    Recurrence::compile(
                        gpu,
                        Arc::new(program),
                        vec![vec![]; count],
                        vec![None; count],
                        *mode,
                        *rate,
                        true,
                    )
                })?;
                let params = n.w().into_iter().chain(dw).cloned().collect();
                Ok(Some(Self { cell, params }))
            }
            _ => Ok(None),
        }
    }
}
