//! First and mixed forward derivatives of the discrete HH scan.
use super::*;

/// Tangents for an HH Jacobian- or Hessian-vector product. Omitted components are zero.
/// Shapes match the original inputs, boundary and parameter tensors.
#[derive(Debug, Clone)]
pub struct GpuCableDirection<'a, T = GpuTensor> {
    pub input: Option<&'a T>,
    pub initial: Option<&'a T>,
    pub channels: Option<&'a T>,
    pub synapse_log_gains: Option<&'a T>,
    pub geometry_log_gains: Option<&'a T>,
}
impl<T> Default for GpuCableDirection<'_, T> {
    fn default() -> Self {
        Self {
            input: None,
            initial: None,
            channels: None,
            synapse_log_gains: None,
            geometry_log_gains: None,
        }
    }
}

struct Hessian<'a, T> {
    seed: &'a T,
    tail: Option<&'a T>,
    mse: bool,
    gradients: &'a GpuCableGradients<T>,
}

impl<T: CableTensor> GpuCablePass<T> {
    /// Compute the output Jacobian times a direction. The result has the
    /// same shape and dtype as the readout. Spikes use the ATan surrogate.
    /// Each trajectory runs once, with no parameter-coordinate reduction.
    /// Failed implicit solves produce NaN for that trajectory.
    pub fn jvp(&self, d: &GpuCableDirection<'_, T>) -> Result<T> {
        let output = T::allocate(&self.cell.gpu, self.output.shape())?;
        self.differentiate(d, &output, None)?;
        Ok(output)
    }

    /// Compute H v for dot(output, seed) + dot(terminal, terminal_seed).
    /// Seeds are constants. Spikes use ATan surrogate derivatives. No host replay or finite
    /// differencing. Each independent sample evaluates its own mixed partials.
    pub fn hessian_vector_product(
        &self,
        direction: &GpuCableDirection<'_, T>,
        seed: &T,
        terminal_seed: Option<&T>,
    ) -> Result<GpuCableGradients<T>> {
        self.hvp(direction, seed, terminal_seed, false)
    }

    /// Compute H v for mean((readout-target)^2), including loss curvature.
    pub fn mse_hessian_vector_product(
        &self,
        direction: &GpuCableDirection<'_, T>,
        target: &T,
    ) -> Result<GpuCableGradients<T>> {
        self.hvp(direction, target, None, true)
    }

    fn hvp(
        &self,
        d: &GpuCableDirection<'_, T>,
        seed: &T,
        tail: Option<&T>,
        mse: bool,
    ) -> Result<GpuCableGradients<T>> {
        let cell = &self.cell;
        let gpu = &cell.gpu;
        cell.check(seed, self.output.shape())?;
        if let Some(t) = tail {
            cell.check(t, self.state.shape())?;
        }
        let gradients =
            cell.allocate_gradients(T::allocate(gpu, self.input.shape())?, self.state.shape())?;
        self.differentiate(
            d,
            &gradients.grad_input,
            Some(Hessian {
                seed,
                tail,
                mse,
                gradients: &gradients,
            }),
        )?;
        Ok(gradients)
    }

    fn differentiate(
        &self,
        d: &GpuCableDirection<'_, T>,
        output: &T,
        hessian: Option<Hessian<'_, T>>,
    ) -> Result<()> {
        let cell = &self.cell;
        let gpu = &cell.gpu;
        let mut p = self.history.params;
        let mut slots = vec![(&cell.channels, d.channels)];
        for (weight, tangent) in [
            (cell.synapses.as_ref(), d.synapse_log_gains),
            (cell.geometry.as_ref(), d.geometry_log_gains),
        ] {
            if let Some(t) = weight {
                slots.push((t, tangent));
            } else if tangent.is_some() {
                return Err(invalid("direction supplied for missing HH parameter"));
            }
        }
        slots.push((&self.input, d.input));
        slots.push((&self.state, d.initial));
        for &(t, dir) in &slots {
            if let Some(v) = dir {
                cell.check(v, t.shape())?;
            }
        }
        let (lanes, n, s) = (p[1] as usize, p[2] as usize, p[3] as usize);
        let len = 4 * n + s;
        let weights = 10 * n + s + if p[20] != 0 { 3 * n + s } else { 0 };
        let columns = if hessian.is_some() {
            len + weights + n * p[0] as usize
        } else {
            1
        };
        let jobs = columns
            .checked_mul(lanes)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| invalid("HH derivative dimensions exceed GPU indexing"))?;
        let words = if cell.wide.is_some() { 2 } else { 1 };
        let count = slots.iter().map(|(t, _)| t.numel()).sum::<usize>();
        let values = T::allocate(gpu, &[count - self.state.numel()])?;
        let direction = T::allocate(gpu, &[count])?;
        let (seeds, packed) = if let Some(h) = &hessian {
            p[7] = (p[7] & !3) | u32::from(h.tail.is_some()) | (u32::from(h.mse) << 1);
            let seeds = T::allocate(gpu, &[h.seed.numel() + h.tail.map_or(0, T::numel)])?;
            (Some(seeds), gpu.allocate(&[lanes, len + weights, words])?)
        } else {
            // The common pipeline still needs a distinct writable binding.
            p[6] |= 4;
            p[7] &= !3;
            (None, gpu.allocate(&[words])?)
        };
        // Bound temporary memory independently of T, batch and direction count.
        let stride = 4 * (2 * len + (5 + (p[6] & 1) as usize) * n) * words;
        let tile = (8 * 1024 * 1024 / 4 / stride).max(1).min(jobs as usize);
        let scratch = gpu.allocate(&[stride, tile])?;
        let mode = cell.mode();
        let kernel = gpu.cached_program(
            &gpu.0.cable_hvp[mode],
            ["hvp"],
            &[],
            cable_source!(mode, "hh_rates.wgsl", "cable_params.wgsl", "cable_hvp.wgsl"),
        )?;
        p[6] |= u32::from(cell.geometry.is_some() && p[20] == 0) << 1;
        gpu.record(|enc| {
            // WebGPU initializes omitted tangents to zero. Packing keeps the
            // complete solver within the minimum eight storage bindings.
            let mut pos = 0;
            for (i, &(v, tangent)) in slots.iter().enumerate() {
                let bytes = v.buffer().size();
                if i + 1 != slots.len() {
                    enc.copy_buffer_to_buffer(v.buffer(), 0, values.buffer(), pos, bytes);
                }
                if let Some(t) = tangent {
                    enc.copy_buffer_to_buffer(t.buffer(), 0, direction.buffer(), pos, bytes);
                }
                pos += bytes;
            }
            if let (Some(h), Some(seeds)) = (&hessian, &seeds) {
                let seed = h.seed.buffer();
                enc.copy_buffer_to_buffer(seed, 0, seeds.buffer(), 0, seed.size());
                if let Some(t) = h.tail {
                    enc.copy_buffer_to_buffer(
                        t.buffer(),
                        0,
                        seeds.buffer(),
                        seed.size(),
                        t.buffer().size(),
                    );
                }
            }
            for start in (0..jobs).step_by(tile) {
                p[23] = start;
                let wide;
                let uniform: &[u32] = if let Some(c) = &cell.wide {
                    wide = wide_uniform(&p, c);
                    &wide
                } else {
                    &p
                };
                gpu.dispatch(
                    enc,
                    &kernel[0],
                    uniform,
                    &[
                        &cell.topology,
                        values.buffer(),
                        direction.buffer(),
                        seeds.as_ref().map_or(&gpu.0.dummy, T::buffer),
                        &self.history.work.buffer,
                        &scratch.buffer,
                        &packed.buffer,
                        output.buffer(),
                    ],
                    grid_for_cable((jobs - start).min(tile as u32)),
                )?;
            }
            if let Some(h) = &hessian {
                cell.unpack(enc, &p, &packed.buffer, h.gradients)?;
            }
            Ok(())
        })
    }
}
