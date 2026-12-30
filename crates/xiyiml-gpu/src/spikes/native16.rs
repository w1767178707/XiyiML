//! Compact, native half-precision IF/LIF scans and detached graph metadata.
use super::*;
use GpuTensor16 as V;
use xiyiml::nn::StepMode;

/// A native FP16 snapshot. Input, states, outputs, gradients and the optional
/// learnable scalar reside in 16-bit buffers. Requires Vulkan SHADER_F16.
#[derive(Debug, Clone)]
pub struct GpuNeuron16 {
    scan: NativeScan,
    weight: Option<V>,
}

/// Native half-precision spike outputs and adjoints.
#[derive(Debug)]
pub struct SpikeVjp16 {
    pub spikes: V,
    /// Last frame or, for [GpuNeuron16::trajectory_vjp], the entire trajectory.
    pub voltage: V,
    pub grad_input: V,
    pub grad_initial: V,
    /// Gradient of the scalar log gain or decay logit. Default reduction is F32.
    pub grad_w: Option<V>,
}

// The graph owns all weights, including shared scalars. This object never
// keeps a copy of an F32 parameter alongside the packed graph weight.
#[derive(Clone)]
pub(crate) struct NativeScan {
    gpu: Gpu,
    params: Params,
    layout: Option<StepMode>,
}

// Packed checkpoint signatures include the compiled step descriptions.
// Device handles, counters and the initial value of a learnable scalar
// must not be part of the identity of an otherwise identical graph.
impl std::fmt::Debug for NativeScan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut params = self.params;
        if params[2] >= 6 {
            params[6] = 0; // Factor is computed from the compact parameter.
            params[18] = 0; // F32 device-weight flag.
            params[20] = 0; // Initial F32 log gain or logit.
        }
        f.debug_struct("NativeScan")
            .field("params", &params)
            .field("layout", &self.layout)
            .finish()
    }
}

impl Gpu {
    fn native_spike_program(&self) -> Result<&[ComputePipeline; 4]> {
        if !self.supports_f16() {
            return Err(invalid("native FP16 spiking requires Vulkan SHADER_F16"));
        }
        self.cached_program(
            &self.0.native_spikes,
            ["forward", "backward", "reduce_weight", "sgd"],
            &[],
            include_str!("native16.wgsl"),
        )
    }
}

fn representable(v: f32) -> bool {
    v == 0. || (5.960_464_5e-8..=65504.).contains(&v.abs())
}

impl GpuNeuron {
    /// Create an independent FP16 snapshot from the current device parameter.
    /// Unlike [Self::with_precision], this requires native half arithmetic.
    pub fn native_f16(&self) -> Result<GpuNeuron16> {
        let scan = NativeScan::new(self, DType::F16, None, false)?;
        let weight = self.w().map(|w| w.pack16(DType::F16)).transpose()?;
        Ok(GpuNeuron16 { scan, weight })
    }
}

impl NativeScan {
    pub(crate) fn new(
        cell: &GpuNeuron,
        dtype: DType,
        layout: Option<StepMode>,
        rate: bool,
    ) -> Result<Self> {
        if dtype != DType::F16 {
            return Err(invalid(
                "native compact spike arithmetic requires F16, BF16 is unsupported",
            ));
        }
        let mut params = cell.params;
        if !matches!(params[2], 0 | 1 | 3 | 6 | 7 | 9) {
            return Err(invalid(
                "native FP16 supports IF, LIF and their parametric variants",
            ));
        }
        set_surrogate(&mut params, cell.config.surrogate)?;
        if [4, 5, 6, 10, 13]
            .into_iter()
            .any(|i| !representable(f32::from_bits(params[i])))
        {
            return Err(invalid("spiking scalar outside finite FP16 range"));
        }
        // A harmonic's integer frequency must fit in half precision.
        if params[9] == 12 && params[14] > 32752 {
            return Err(invalid("too many Fourier terms for FP16"));
        }
        cell.gpu.native_spike_program()?;
        params[8] = rate as u32;
        params[17] = layout.is_none() as u32;
        // Native scans always bind the compact weight, independent of the
        // source cell's F32 live-weight flag.
        params[18] = 0;
        Ok(Self {
            gpu: cell.gpu.clone(),
            params,
            layout,
        })
    }

    /// Keep a frame at each boundary without changing the graph's time axis.
    pub(crate) fn stateful(&self) -> Self {
        let mut scan = self.clone();
        scan.params[17] = 1;
        scan
    }

    // Pre-v2 frame checkpoints used factored zero-rest LIF recurrences.
    // Keep the canonical scan intact so migration can switch back in place.
    pub(crate) fn for_frame_replay(&self, replay: bool) -> std::borrow::Cow<'_, Self> {
        use std::borrow::Cow;
        if !replay || !matches!(self.params[2], 3 | 9) || f32::from_bits(self.params[5]) != 0. {
            return Cow::Borrowed(self);
        }
        let mut scan = self.clone();
        if scan.params[2] == 3 {
            let tau = f32::from_bits(scan.params[6]);
            scan.params[6] = ((1. - 1. / f64::from(tau)) as f32).to_bits();
        }
        scan.params[2] -= 1;
        Cow::Owned(scan)
    }

    fn dims(&self, x: &V, initial: Option<&V>, weight: Option<&V>) -> Result<(Params, Vec<usize>)> {
        x.check(&self.gpu, DType::F16)?;
        let mut p = self.params;
        let frame = scan_dimensions(&mut p, x.shape(), self.layout)?;
        if let Some(v) = initial {
            v.check(&self.gpu, DType::F16)?;
            if v.shape() != frame {
                return Err(invalid("FP16 initial state must match one frame"));
            }
            p[7] = 1;
        }
        if (p[2] >= 6) != weight.is_some() {
            return Err(invalid("FP16 spiking parameter mismatch"));
        }
        if let Some(w) = weight {
            w.check(&self.gpu, DType::F16)?;
            if !w.shape().is_empty() {
                return Err(invalid("expected a scalar FP16 spiking parameter"));
            }
        }
        Ok((p, frame))
    }

    fn alloc(&self, shape: &[usize]) -> Result<V> {
        V::allocate(&self.gpu, shape, DType::F16)
    }

    fn read<'a>(&'a self, value: Option<&'a V>) -> &'a Buffer {
        value.map_or(&self.gpu.0.dummy, |t| &t.buffer)
    }

    pub(crate) fn forward(
        &self,
        x: &V,
        initial: Option<&V>,
        weight: Option<&V>,
        retain: bool,
    ) -> Result<(V, V, V)> {
        let (mut p, frame) = self.dims(x, initial, weight)?;
        p[16] = retain as u32;
        let spikes = self.alloc(if p[8] != 0 { &frame } else { x.shape() })?;
        let state = self.alloc(if p[17] == 0 {
            &[]
        } else if p[15] != 0 {
            x.shape()
        } else {
            &frame
        })?;
        let history = self.alloc(if retain { x.shape() } else { &[] })?;
        let kernel = &self.gpu.native_spike_program()?[0];
        self.gpu.record(|enc| {
            self.gpu.dispatch(
                enc,
                kernel,
                &p,
                &[
                    &x.buffer,
                    self.read(initial),
                    self.read(weight),
                    &history.buffer,
                    &spikes.buffer,
                    &state.buffer,
                ],
                grid_128(p[1] as usize),
            )?;
            Ok((spikes, state, history))
        })
    }

    // Consume the private history exactly once. The reverse scan overwrites
    // each pre-reset charge with dx after all reads of that charge are done.
    pub(crate) fn backward(
        &self,
        x: &V,
        initial: Option<&V>,
        weight: Option<&V>,
        history: V,
        dy: &V,
        dv: Option<&V>,
    ) -> Result<(V, V, Option<V>)> {
        let (mut p, frame) = self.dims(x, initial, weight)?;
        dy.check(&self.gpu, DType::F16)?;
        if dy.shape()
            != if p[8] != 0 {
                frame.as_slice()
            } else {
                x.shape()
            }
        {
            return Err(invalid("FP16 spike gradient shape mismatch"));
        }
        if let Some(v) = dv {
            v.check(&self.gpu, DType::F16)?;
            if v.shape()
                != if p[15] != 0 {
                    x.shape()
                } else {
                    frame.as_slice()
                }
            {
                return Err(invalid("FP16 voltage gradient shape mismatch"));
            }
            p[12] = 1;
        }
        let grad_initial = self.alloc(if p[17] != 0 { &frame } else { &[] })?;
        let grad_w = weight.map(|_| self.alloc(&[])).transpose()?;
        let width = p[1] as usize;
        let kernels = self.gpu.native_spike_program()?;
        let eager = if p[18] != 0 {
            Some(self.gpu.cached_program(
                &self.gpu.0.eager_spikes,
                ["backward_torch", "reduce_torch"],
                &[],
                include_str!("native16.wgsl"),
            )?)
        } else {
            None
        };
        let frames = if eager.is_some() { p[0] as usize } else { 1 };
        self.gpu.record(|enc| {
            let direct = grad_w.as_ref().filter(|_| width <= 128);
            let partial = if direct.is_none() {
                let groups = if weight.is_some() {
                    width.div_ceil(128)
                } else {
                    1
                };
                Some(self.gpu.allocate(&[frames, groups])?)
            } else {
                None
            };
            let target: &Buffer = match (direct, &partial) {
                (Some(w), _) => &w.buffer,
                (_, Some(tmp)) => &tmp.buffer,
                _ => unreachable!(),
            };

            self.gpu.dispatch(
                enc,
                eager.map_or(&kernels[1], |ops| &ops[0]),
                &p,
                &[
                    &x.buffer,
                    self.read(initial),
                    self.read(weight),
                    &history.buffer,
                    &dy.buffer,
                    self.read(dv),
                    &grad_initial.buffer,
                    target,
                ],
                grid_128(width),
            )?;
            if let (Some(w), Some(partial)) = (&grad_w, &partial) {
                if let Some(ops) = eager {
                    self.gpu.dispatch(
                        enc,
                        &ops[1],
                        &p,
                        &[&partial.buffer, &w.buffer, self.read(weight)],
                        [1, 1],
                    )?;
                } else {
                    self.gpu.dispatch(
                        enc,
                        &kernels[2],
                        &p,
                        &[&partial.buffer, &w.buffer],
                        [1, 1],
                    )?;
                }
            }
            Ok((history, grad_initial, grad_w))
        })
    }
}

impl GpuNeuron16 {
    /// Match eager PyTorch's frame-wise gradient rounding for sigmoid PLIF.
    /// The default accumulates the shared weight gradient in F32 for greater
    /// accuracy. This option reduces each frame before adding in F16 and
    /// for each reverse-time addition. Above 128 elements it needs one
    /// F32 partial per frame per workgroup. No host transfers.
    ///
    /// Select the same policy for all chunks of a sequence. Each call
    /// returns its own rounded scalar gradient. For the rounding order of
    /// an unsplit eager sequence, use one [Self::spikes_vjp] call.
    /// Pass false to restore the default policy without changing weights.
    pub fn with_torch_rounding(mut self, enabled: bool) -> Result<Self> {
        if enabled && (!matches!(self.scan.params[2], 7 | 9) || self.scan.params[9] != 0) {
            return Err(invalid(
                "torch rounding requires native FP16 PLIF with a sigmoid surrogate",
            ));
        }
        self.scan.params[18] = u32::from(enabled);
        Ok(self)
    }

    /// The compact PLIF decay logit or parametric IF log gain.
    pub fn w(&self) -> Option<&V> {
        self.weight.as_ref()
    }

    /// Native time-major scan. Returns spikes and the final post-reset voltage.
    pub fn multi_step_with_state(&self, x: &V, initial: Option<&V>) -> Result<(V, V)> {
        self.scan
            .forward(x, initial, self.w(), false)
            .map(|(y, v, _)| (y, v))
    }

    fn trace(&self) -> NativeScan {
        let mut scan = self.scan.clone();
        scan.params[15] = 1;
        scan
    }

    /// Return the post-reset FP16 voltage at each time step.
    pub fn multi_step_trace(&self, x: &V, initial: Option<&V>) -> Result<(V, V)> {
        self.trace()
            .forward(x, initial, self.w(), false)
            .map(|(y, v, _)| (y, v))
    }

    /// Backpropagate through the complete sequence, optionally seeding the last voltage.
    pub fn spikes_vjp(
        &self,
        x: &V,
        initial: Option<&V>,
        dy: &V,
        grad_final: Option<&V>,
    ) -> Result<SpikeVjp16> {
        self.vjp(&self.scan, x, initial, dy, grad_final)
    }

    /// Differentiate spikes and the entire post-reset trajectory.
    pub fn trajectory_vjp(
        &self,
        x: &V,
        initial: Option<&V>,
        dy: &V,
        grad_voltage: &V,
    ) -> Result<SpikeVjp16> {
        self.vjp(&self.trace(), x, initial, dy, Some(grad_voltage))
    }

    fn vjp(
        &self,
        scan: &NativeScan,
        x: &V,
        initial: Option<&V>,
        dy: &V,
        dv: Option<&V>,
    ) -> Result<SpikeVjp16> {
        scan.gpu.segment(|| {
            let (spikes, voltage, history) = scan.forward(x, initial, self.w(), true)?;
            let (grad_input, grad_initial, grad_w) =
                scan.backward(x, initial, self.w(), history, dy, dv)?;
            Ok(SpikeVjp16 {
                spikes,
                voltage,
                grad_input,
                grad_initial,
                grad_w,
            })
        })
    }

    /// Apply a native FP16 SGD step to the scalar. For dynamic loss scaling
    /// and nonfinite-step rejection use the compact graph optimizer instead.
    pub fn step(&mut self, grad: &V, lr: f32) -> Result<()> {
        let w = self.w().ok_or_else(|| invalid("neuron has no parameter"))?;
        grad.check(&self.scan.gpu, DType::F16)?;
        if !grad.shape().is_empty() || !representable(lr) || lr <= 0. {
            return Err(invalid(
                "expected a scalar gradient and positive FP16 learning rate",
            ));
        }
        let mut p = self.scan.params;
        p[6] = lr.to_bits();
        let next = self.scan.alloc(&[])?;
        let gpu = &self.scan.gpu;
        let kernel = &gpu.native_spike_program()?[3];
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                kernel,
                &p,
                &[&w.buffer, &grad.buffer, &next.buffer],
                [1, 1],
            )
        })?;
        self.weight = Some(next);
        Ok(())
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn missing_half_feature_rejects_native_spikes() -> Result<()> {
    let adapter = Gpu::adapters()?
        .into_iter()
        .next()
        .ok_or_else(|| invalid("no hardware GPU"))?;
    let gpu = Gpu::open_with_features(adapter, wgpu::Features::empty())?;
    assert!(!gpu.supports_f16());
    let cell = GpuNeuron::integrate_and_fire(&gpu, Default::default())?;
    assert!(cell.native_f16().is_err());
    Ok(())
}
