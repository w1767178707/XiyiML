//! Implicit voltage updates for branched HH cells and chemical synapses.
mod parallel;
mod rank;
pub(crate) use precision::CableTensor;
pub use precision::GpuCableTensor64;
use precision::UpdateCheck;
/// End-to-end double precision, including state boundaries and gradient reduction.
pub type GpuHhCable64 = GpuHhCable<GpuCableTensor64>;

// 0 = F32, 1 = F32 boundary with F64 compute, 2 = F64 everywhere.
macro_rules! cable_shader {
    ($file:literal) => {
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/", $file))
    };
}
macro_rules! cable_source {
    ($variant:expr, $($file:literal),+) => {
        match $variant {
            0 => concat!(cable_shader!("hh_real.wgsl"),"\nalias Io = f32;\n",$(cable_shader!($file),"\n"),+),
            1 => concat!(cable_shader!("hh_real64.wgsl"),"\nalias Io = f32;\n",$(cable_shader!($file),"\n"),+),
            _ => concat!(cable_shader!("hh_real64.wgsl"),"\nalias Io = f64;\n",$(cable_shader!($file),"\n"),+),
        }
    };
}
mod adam64;
mod edit;
pub use edit::GpuHhTrainer;
mod conv64;
mod graph64;
pub use graph64::{DataParallel64, SpikeGraphDirection64, SpikeGraphGradients64, SpikeGraphTape64};
mod ops64;
mod random64;
pub(crate) use graph64::{Model64, Prediction64, SpikeReaders};
mod higher;
mod layer64;
mod precision;
pub use adam64::GpuCableAdam64;
pub use layer64::GpuHhLayer64;
mod train64;
use super::*;
pub use higher::GpuCableDirection;
use xiyiml::snn::{HhCable, HhReadout, HhSolver, Model};

fn wide_uniform(p: &[u32; 24], constants: &[f64; 13]) -> [u32; 40] {
    // Align the vec4<f64> initial state at byte 96, then round
    // the complete uniform to a multiple of its 32-byte alignment.
    let mut params = [0u32; 40];
    params[..8].copy_from_slice(&p[..8]);
    params[8..32].copy_from_slice(bytemuck::cast_slice(&constants[..12]));
    params[32..34].copy_from_slice(&p[20..22]);
    params[34..36].copy_from_slice(bytemuck::cast_slice(&constants[12..]));
    params[36] = p[23];
    params
}

fn grid_for_cable(len: u32) -> [u32; 2] {
    let groups = len.div_ceil(64);
    [groups.min(65535), groups.div_ceil(65535)]
}

fn fp(x: f64) -> Result<u32> {
    let v = x as f32;
    if !v.is_finite() || (v == 0. && x != 0.) {
        return Err(invalid("HH cable coefficient out of F32 range"));
    }
    Ok(v.to_bits())
}

impl Gpu {
    /// Hardware support for native double-precision HH integration and BPTT.
    pub fn supports_cable_f64(&self) -> bool {
        self.supports_f64()
    }

    // Compile on first use only, independently of network size and topology.
    fn cable_pipelines(&self, p: &[u32; 24], mode: usize) -> Result<&[ComputePipeline; 2]> {
        // Keep nonlinear loop control and shape pullbacks out of the common
        // split solver. Topology and batch sizes do not trigger compilation.
        let joint = p[5] == 2;
        let learn = p[20] != 0;
        let variant = usize::from(joint) + 2 * usize::from(learn) + 4 * mode;
        let source = cable_source!(
            mode,
            "hh_rates.wgsl",
            "cable_params.wgsl",
            "cable.wgsl",
            "cable_rank.wgsl"
        );
        self.cached_program(
            &self.0.cable[variant],
            ["scan", "reverse_scan"],
            &[
                ("joint", f64::from(joint)),
                ("learn_geometry", f64::from(learn)),
            ],
            source,
        )
    }

    fn parallel_cable_pipelines(
        &self,
        p: &[u32; 24],
        mode: usize,
        plan: &parallel::Plan,
    ) -> Result<&[ComputePipeline; 2]> {
        let (joint, learn, syn) = (p[5] == 2, p[20] != 0, p[3] != 0);
        let variant = usize::from(joint) + 2 * usize::from(learn) + 4 * usize::from(syn) + 8 * mode;
        let external = plan.shared_nodes == 0;
        let small = plan.shared_nodes == parallel::SMALL;
        let family = if small { 2 } else { usize::from(external) };
        self.cached_program(
            &self.0.cable_parallel[family][variant],
            ["scan_parallel", "reverse_parallel"],
            &[
                ("joint", f64::from(joint)),
                ("learn_geometry", f64::from(learn)),
                ("has_synapses", f64::from(syn)),
                ("storage_rows", f64::from(external)),
                ("shared_nodes", plan.shared_nodes.max(1) as f64),
                ("BLOCK", if small { parallel::SMALL as f64 } else { 128. }),
            ],
            cable_source!(
                mode,
                "hh_rates.wgsl",
                "cable_params.wgsl",
                "cable.wgsl",
                "cable_rank.wgsl",
                "cable_parallel.wgsl"
            ),
        )
    }
}

/// Device snapshot of an HH forest. Explicit calls take time-major currents.
/// For optimizer updates use an accelerated `SpikingLayer<HhCable>`.
#[derive(Debug, Clone)]
pub struct GpuHhCable<T = GpuTensor> {
    gpu: Gpu,
    topology: Buffer,
    channels: T,
    synapses: Option<T>,
    geometry: Option<T>,
    parallel: Option<parallel::Plan>,
    rank_words: usize,
    wide: Option<Arc<[f64; 13]>>,
    params: [u32; 24],
}

#[derive(Debug, Clone)]
struct History {
    work: GpuTensor,
    effective: Option<GpuTensor>,
    params: [u32; 24],
    grid: [u32; 2],
}

/// Outputs and device-resident substep history for one forward evaluation.
#[derive(Debug, Clone)]
pub struct GpuCablePass<T = GpuTensor> {
    cell: GpuHhCable<T>,
    input: T,
    output: T,
    state: T,
    history: History,
}

/// First-order derivatives in the same order and shapes as the CPU tensors.
#[derive(Debug)]
pub struct GpuCableGradients<T = GpuTensor> {
    pub grad_input: T,
    pub grad_initial: T,
    pub grad_channels: T,
    pub grad_synapse_log_gains: Option<T>,
    pub grad_geometry_log_gains: Option<T>,
}

impl GpuHhCable {
    pub(crate) fn with_geometry_gains(&self, gains: GpuTensor) -> Result<Self> {
        let base = self
            .geometry
            .as_ref()
            .ok_or_else(|| invalid("trainable geometry required for axial gating"))?;
        self.check(&gains, base.shape())?;
        Ok(Self {
            geometry: Some(gains),
            ..self.clone()
        })
    }

    pub fn from_cpu(gpu: &Gpu, cell: &HhCable) -> Result<Self> {
        Self::build(gpu, cell)
    }
}

impl GpuHhCable64 {
    /// All parameters must be F64. No additional with_gpu_f64 flag is necessary.
    pub fn from_cpu_f64(gpu: &Gpu, cell: &HhCable) -> Result<Self> {
        Self::build(gpu, cell)
    }
    pub fn channels(&self) -> &GpuCableTensor64 {
        &self.channels
    }
    pub fn synapse_log_gains(&self) -> Option<&GpuCableTensor64> {
        self.synapses.as_ref()
    }
    pub fn geometry_log_gains(&self) -> Option<&GpuCableTensor64> {
        self.geometry.as_ref()
    }
}

impl<T: CableTensor> GpuHhCable<T> {
    fn mode(&self) -> usize {
        usize::from(self.wide.is_some()) + usize::from(T::DOUBLE)
    }
    fn build(gpu: &Gpu, cell: &HhCable) -> Result<Self> {
        Self::build_with(gpu, cell, |t| T::upload(gpu, t))
    }
    fn build_with(
        gpu: &Gpu,
        cell: &HhCable,
        mut load: impl FnMut(&Tensor) -> Result<T>,
    ) -> Result<Self> {
        let wide = cell.gpu_f64() || T::DOUBLE;
        if wide && !gpu.supports_cable_f64() {
            return Err(invalid(
                "double-precision HH requires Vulkan shaderFloat64 support",
            ));
        }
        let nodes = cell.morphology().nodes();
        // Keep this order aligned with parameters() and HhCableMap.
        let channels = load(cell.channels())?;
        let synapses = cell.synapse_log_gains().map(&mut load).transpose()?;
        let geometry = cell.geometry_log_gains().map(load).transpose()?;
        let n = nodes.len();
        let s = cell.synapses().len();
        gpu.bytes(&[n, 10])?;
        let len = s
            .checked_mul(7)
            .and_then(|k| k.checked_add(3 * n))
            .and_then(|k| k.checked_add(if geometry.is_some() { n + s } else { 0 }))
            .ok_or_else(|| invalid("oversize cable topology"))?;
        let words = if wide { 2 } else { 1 };
        gpu.bytes(&[len, words])?;
        let independent = s == 0 && nodes.iter().all(|node| node.parent.is_none());
        let base = cell.base();
        let dt = base.dt / cell.substeps() as f64;
        let mut topology = Vec::with_capacity(len * words);
        let index = |v: u32| {
            if wide {
                bytemuck::cast(f64::from(v))
            } else {
                [v, 0]
            }
        };
        let number = |v: f64| -> Result<[u32; 2]> {
            if !v.is_finite() {
                return Err(invalid("nonfinite HH topology coefficient"));
            }
            Ok(if wide { bytemuck::cast(v) } else { [fp(v)?, 0] })
        };
        let mut push = |value: [u32; 2]| topology.extend_from_slice(&value[..words]);
        for node in nodes {
            push(index(node.parent.map_or(u32::MAX, |x| x as u32)));
            push(number(node.area_cm2 * 1e5)?);
            push(number(node.axial_ms * 1e5)?);
        }
        for e in cell.synapses() {
            push(index(e.pre as u32));
            push(index(e.post as u32));
            for x in [
                e.g_max,
                e.e_rev,
                e.v_half,
                1. / e.slope,
                if cell.solver() == HhSolver::Implicit {
                    dt / (e.tau + dt)
                } else {
                    -(-dt / e.tau).exp_m1()
                },
            ] {
                push(number(x)?);
            }
        }
        if geometry.is_some() {
            for node in nodes {
                push(number(node.half_resistance_ohm())?);
            }
            for e in cell.synapses() {
                push(number(dt / e.tau)?);
            }
        }
        let parallel = parallel::Plan::new(gpu, cell, wide, &mut topology)?;
        let rank_words = rank::append(gpu, cell, wide, &mut topology);
        gpu.bytes(&[topology.len()])?;
        let mut params = [0; 24];
        // Independent populations map every neuron to its own invocation.
        params[2] = if independent { 1 } else { n as u32 };
        params[3] = s as u32;
        params[4] =
            u32::try_from(cell.substeps()).map_err(|_| invalid("too many HH cable substeps"))?;
        params[5] = match cell.solver() {
            HhSolver::RushLarsen => 0,
            HhSolver::BackwardEuler => 1,
            HhSolver::Implicit => 2,
        };
        params[20] = u32::from(geometry.is_some() && !independent);
        params[21] = u32::try_from(cell.iterations())
            .map_err(|_| invalid("HH iteration limit exceeds GPU indexing"))?;
        if !wide {
            params[22] = fp(cell.tolerance())?;
        }
        params[6] = u32::from(cell.readout() == HhReadout::Spikes);
        params[7] = if independent { (n as u32) << 2 } else { 0 };
        let mut constants = [0.; 13];
        constants[..8].copy_from_slice(&[
            dt,
            base.threshold,
            cell.surrogate_alpha(),
            base.capacitance,
            base.g_na,
            base.g_k,
            base.g_leak,
            base.rate_scale,
        ]);
        constants[8..12].copy_from_slice(&base.initial());
        constants[12] = cell.tolerance();
        for (word, value) in params[8..20].iter_mut().zip(constants) {
            if !wide {
                *word = fp(value)?;
            }
        }
        Ok(Self {
            gpu: gpu.clone(),
            topology: gpu.init(&topology, Usage::STORAGE),
            parallel,
            rank_words,
            wide: wide.then(|| Arc::new(constants)),
            geometry,
            params,
            channels,
            synapses,
        })
    }

    pub(crate) fn has_synapses(&self) -> bool {
        self.synapses.is_some()
    }

    pub(crate) fn parameters(&self) -> Vec<&T> {
        std::iter::once(&self.channels)
            .chain(&self.synapses)
            .chain(&self.geometry)
            .collect()
    }

    /// Whether this cell will use a workgroup to solve each tree forest.
    pub fn uses_parallel_tree(&self, batch: usize) -> bool {
        self.plan(batch).is_some()
    }

    fn plan(&self, batch: usize) -> Option<&parallel::Plan> {
        self.parallel.as_ref().filter(|plan| plan.use_for(batch))
    }

    fn bind_scan(
        &self,
        p: &[u32; 24],
        buffers: &[&Buffer],
        grid: [u32; 2],
        reverse: bool,
    ) -> Result<Dispatch> {
        let mut p = *p;
        let (kernels, grid) = if let Some(plan) = self.plan(p[1] as usize) {
            p[23] = plan.levels;
            (
                self.gpu.parallel_cable_pipelines(&p, self.mode(), plan)?,
                [p[1], 1],
            )
        } else {
            (self.gpu.cable_pipelines(&p, self.mode())?, grid)
        };
        let wide;
        let uniform: &[u32] = if let Some(constants) = &self.wide {
            wide = wide_uniform(&p, constants);
            &wide
        } else {
            &p
        };
        self.gpu
            .prepare(&kernels[usize::from(reverse)], uniform, buffers, grid)
    }

    // Mixed mode narrows the terminal state once, after the scan.
    fn result_buffer(&self, dst: &T) -> Result<(Buffer, Option<Dispatch>)> {
        if self.mode() != 1 {
            return Ok((dst.buffer().clone(), None));
        }
        let gpu = &self.gpu;
        let kernels = gpu.cached_program(
            &gpu.0.cable_cast,
            ["narrow_result"],
            &[],
            include_str!("cable_cast.wgsl"),
        )?;
        let len = dst.numel() as u32;
        let tmp = gpu.allocate(&[dst.numel(), 2])?;
        let cast = gpu.prepare(
            &kernels[0],
            &[len],
            &[&tmp.buffer, dst.buffer()],
            grid_for_cable(len),
        )?;
        Ok(((*tmp.buffer).clone(), Some(cast)))
    }

    fn check(&self, t: &T, shape: &[usize]) -> Result<()> {
        t.check(&self.gpu)?;
        if t.shape() != shape {
            return Err(Error::InvalidShape(format!(
                "expected continuous HH tensor {shape:?}, got {:?}",
                t.shape()
            )));
        }
        Ok(())
    }

    /// Advance a single frame [..., compartments] without a host transfer.
    pub fn single_step_with_state(&self, input: &T, initial: Option<&T>) -> Result<(T, T)> {
        let (y, state) = self.multi_step_with_state(
            &input.view(&[&[1usize][..], input.shape()].concat())?,
            initial,
        )?;
        Ok((y.view(input.shape())?, state))
    }

    /// Inference uses two state slots regardless of sequence length.
    pub fn multi_step_with_state(&self, input: &T, initial: Option<&T>) -> Result<(T, T)> {
        let (y, state, _) = self.run(input, initial, false)?;
        Ok((y, state))
    }

    /// Record the initial state and each substep once for the implicit adjoint.
    pub fn training(&self, input: &T, initial: Option<&T>) -> Result<GpuCablePass<T>> {
        let (output, state, history) = self.run(input, initial, true)?;
        Ok(GpuCablePass {
            cell: self.clone(),
            input: input.clone(),
            output,
            state,
            history: history.ok_or_else(|| invalid("missing HH cable history"))?,
        })
    }

    fn run(&self, input: &T, initial: Option<&T>, record: bool) -> Result<(T, T, Option<History>)> {
        let gpu = &self.gpu;
        input.check(gpu)?;
        let shape = input.shape();
        let n = self.channels.shape()[0];
        if shape.len() < 2 || shape.last() != Some(&n) {
            return Err(Error::InvalidShape(format!(
                "expected continuous [time, ..., {n}] HH currents"
            )));
        }
        let mut p = self.params;
        let mut state_shape = shape[1..].to_vec();
        *state_shape.last_mut().unwrap() = 4 * n + p[3] as usize;
        if let Some(t) = initial {
            self.check(t, &state_shape)?;
        }
        let lanes = input.numel() / shape[0] / p[2] as usize;
        p[0] = shape[0] as u32;
        p[1] = lanes as u32;
        p[7] |= u32::from(initial.is_some()) | (u32::from(record) << 1);
        let frames = p[0]
            .checked_mul(p[4])
            .and_then(|t| t.checked_add(1))
            .ok_or_else(|| invalid("cable substep count exceeds GPU indexing"))?;
        let rows = if record { frames as usize } else { 2 };
        // A population has B*N lanes and just one cell per lane. Using
        // the full population width here allocates N copies of the tape.
        let n = p[2] as usize;
        let independent = p[7] >> 2 != 0;
        let plan = self.plan(lanes);
        // Shared trees keep both Hines coefficients on chip. Only the
        // serial and storage-backed solvers need rows after the state tape.
        let hines = if independent || plan.is_some_and(|plan| plan.shared_nodes != 0) {
            0
        } else {
            2 * n
        };
        let implicit_scratch = if independent || p[5] != 2 {
            0
        } else if !record {
            // Forward iteration needs just the estimate and last residual.
            2 * n
        } else {
            // Parallel adjoints keep a separate pending iterate until all
            // cross-node reads finish. The serial solver reuses its diagonal.
            (5 + usize::from(plan.is_some())) * n + p[3] as usize
        };
        let cols = rows
            .checked_mul(4 * n + p[3] as usize)
            .and_then(|t| t.checked_add(hines + implicit_scratch))
            .ok_or_else(|| invalid("cable history too large"))?;
        let words = if self.wide.is_some() { 2 } else { 1 };
        let work = if independent && !record {
            // The scalar solver keeps the entire state in registers.
            gpu.allocate(&[words])?
        } else {
            gpu.allocate(&[cols, lanes, words])?
        };
        let output = T::allocate(gpu, shape)?;
        let state = T::allocate(gpu, &state_shape)?;
        let grid = grid_for_cable(p[1]);
        let (effective, update) = if let Some(geometry) = &self.geometry
            && p[20] != 0
        {
            let buffer = gpu.allocate(&[(self.topology.size() / 4) as usize])?;
            let kernels = gpu.cached_program(
                &gpu.0.cable_geometry[self.mode()],
                ["build_geometry"],
                &[],
                cable_source!(self.mode(), "cable_geometry.wgsl"),
            )?;
            let op = gpu.prepare(
                &kernels[0],
                &p,
                &[&self.topology, geometry.buffer(), &buffer.buffer],
                grid_for_cable(p[2].max(p[3])),
            )?;
            (Some(buffer), Some(op))
        } else {
            (None, None)
        };
        let (result, cast) = self.result_buffer(&state)?;
        let op = self.bind_scan(
            &p,
            &[
                effective.as_ref().map_or(&self.topology, |t| &*t.buffer),
                self.channels.buffer(),
                self.synapses.as_ref().map_or(&gpu.0.dummy, |s| s.buffer()),
                input.buffer(),
                output.buffer(),
                initial.map_or(&gpu.0.dummy, |s| s.buffer()),
                &work.buffer,
                &result,
            ],
            grid,
            false,
        )?;
        gpu.record(|enc| {
            if let Some(update) = update {
                update.encode(enc);
            }
            op.encode(enc);
            if let Some(cast) = cast {
                cast.encode(enc);
            }
            Ok((
                output,
                state,
                record.then_some(History {
                    work,
                    effective,
                    params: p,
                    grid,
                }),
            ))
        })
    }
}

impl<T: CableTensor> GpuCablePass<T> {
    /// Synchronize one scalar to check the output and terminal state. An unconverged
    /// nonlinear iteration marks its trajectory with NaN on the device.
    pub fn check_convergence(&self) -> Result<()> {
        check_scan(&self.state, std::iter::once(&self.output), "voltage")
    }

    pub fn output(&self) -> &T {
        &self.output
    }
    pub fn state(&self) -> &T {
        &self.state
    }

    /// Storage bytes for the state tape and solver scratch, excluding workgroup memory.
    pub fn workspace_bytes(&self) -> u64 {
        self.history.work.buffer.size()
    }

    /// Supply one cotangent per frame output and optionally a final-state seed.
    pub fn backward(
        &self,
        grad_output: &T,
        grad_state: Option<&T>,
    ) -> Result<GpuCableGradients<T>> {
        let cell = &self.cell;
        let gpu = &cell.gpu;
        cell.check(grad_output, self.output.shape())?;
        if let Some(seed) = grad_state {
            cell.check(seed, self.state.shape())?;
        }
        let mut p = self.history.params;
        p[7] = (p[7] & !1) | u32::from(grad_state.is_some());
        let (lanes, n, s) = (p[1] as usize, p[2] as usize, p[3] as usize);
        let state_len = 4 * n + s;
        let physical = if p[20] != 0 { 3 * n + s } else { 0 };
        let weights = 10 * n + s + physical;
        let dx = T::allocate(gpu, self.output.shape())?;
        let words = if cell.wide.is_some() { 2 } else { 1 };
        let mut stride = state_len + weights;
        // The rank check reuses a bounded suffix on the existing result
        // binding. Do not reduce the maximum previously supported batch.
        if cell.rank_words != 0 && gpu.bytes(&[lanes, stride + cell.rank_words, words]).is_ok() {
            stride += cell.rank_words;
        }
        let result = gpu.allocate(&[lanes, stride, words])?;
        let op = cell.bind_scan(
            &p,
            &[
                self.history
                    .effective
                    .as_ref()
                    .map_or(&cell.topology, |t| &*t.buffer),
                cell.channels.buffer(),
                cell.synapses.as_ref().map_or(&gpu.0.dummy, |s| s.buffer()),
                grad_output.buffer(),
                dx.buffer(),
                grad_state.map_or(&gpu.0.dummy, |s| s.buffer()),
                &self.history.work.buffer,
                &result.buffer,
            ],
            self.history.grid,
            true,
        )?;
        let gradients = cell.allocate_gradients(dx, self.state.shape())?;
        gpu.record(|enc| {
            op.encode(enc);
            cell.unpack(enc, &p, &result.buffer, &gradients)?;
            Ok(gradients)
        })
    }
}

impl<T: CableTensor> GpuHhCable<T> {
    fn allocate_gradients(&self, dx: T, state_shape: &[usize]) -> Result<GpuCableGradients<T>> {
        let allocate = |t: &T| T::allocate(&self.gpu, t.shape());
        Ok(GpuCableGradients {
            grad_input: dx,
            grad_initial: T::allocate(&self.gpu, state_shape)?,
            grad_channels: allocate(&self.channels)?,
            grad_synapse_log_gains: self.synapses.as_ref().map(allocate).transpose()?,
            grad_geometry_log_gains: self.geometry.as_ref().map(allocate).transpose()?,
        })
    }

    fn unpack(
        &self,
        enc: &mut CommandEncoder,
        p: &[u32; 24],
        packed: &Buffer,
        g: &GpuCableGradients<T>,
    ) -> Result<()> {
        let (lanes, n, s) = (p[1], p[2], p[3]);
        let state = 4 * n + s;
        let weights = 10 * n + s + if p[20] != 0 { 3 * n + s } else { 0 };
        let width = (p[7] >> 2).max(1);
        let columns =
            self.channels.numel() + s as usize + self.geometry.as_ref().map_or(0, T::numel);
        // Packed storage already bounds columns*rows by the device limit.
        let rows = if lanes / width >= 64 { 8 } else { 1 };
        let tmp = (self.synapses.is_some() || self.geometry.is_some())
            .then(|| T::allocate(&self.gpu, &[columns]))
            .transpose()?;
        let dst = tmp.as_ref().unwrap_or(&g.grad_channels);
        let mode = self.mode();
        let kernel = self.gpu.cached_program(
            &self.gpu.0.cable_reduce[mode],
            ["unpack"],
            &[],
            cable_source!(mode, "cable_reduce.wgsl"),
        )?;
        self.gpu.dispatch(
            enc,
            &kernel[0],
            &[
                lanes,
                state,
                weights,
                width,
                lanes / width,
                columns as u32,
                rows,
                0,
            ],
            &[packed, g.grad_initial.buffer(), dst.buffer()],
            grid_for_cable((lanes * state).max(columns as u32 * rows)),
        )?;
        if let Some(src) = tmp {
            let mut offset = 0;
            for out in std::iter::once(&g.grad_channels)
                .chain(&g.grad_synapse_log_gains)
                .chain(&g.grad_geometry_log_gains)
            {
                let size = out.buffer().size();
                enc.copy_buffer_to_buffer(src.buffer(), offset, out.buffer(), 0, size);
                offset += size;
            }
        }
        Ok(())
    }
}

impl<T: CableTensor> GpuCableGradients<T> {
    /// Synchronize one scalar to check the adjoint before using the gradients.
    pub fn check_convergence(&self) -> Result<()> {
        check_scan(
            &self.grad_initial,
            [&self.grad_input, &self.grad_channels]
                .into_iter()
                .chain(&self.grad_synapse_log_gains)
                .chain(&self.grad_geometry_log_gains),
            "adjoint",
        )
    }
}

fn check_scan<'a, T: CableTensor + 'a>(
    state: &'a T,
    others: impl Iterator<Item = &'a T>,
    name: &str,
) -> Result<()> {
    if precision::all_finite(state.gpu(), std::iter::once(state).chain(others))? {
        Ok(())
    } else {
        Err(invalid(format!(
            "HH {name} was nonfinite or did not converge. Check the inputs, increase substeps or adjust with_iterations"
        )))
    }
}
