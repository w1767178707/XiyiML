//! Vulkan compute with F32 storage, opt-in F16 products, and F64 model execution on compatible GPUs.
//! Upload and download detach CPU autograd.
#![forbid(unsafe_code)]

mod accelerate;
mod adapter;
pub use accelerate::{
    Accelerate, Accelerated, AcceleratedAdam, BilinearGrad, BoundInference, DynamicSequence,
    FusionReport,
};
pub use accelerate::{
    DataParallel, GpuEma, GpuFptt, GraphDirection, GraphFptt, GraphGradients, data_parallel,
};
pub use accelerate::{GpuLayerSample, GpuMemory, GpuMonitor, GpuRecord};
pub use accelerate::{GpuMomentum, GpuOptimizer, GpuOptimizerConfig, GpuTrainingState};
pub use accelerate::{GpuOperator, GpuRegistry};
pub use accelerate::{GpuOttt, GpuOtttAdam, HhAdamSnapshot};
pub use accelerate::{SpikeCalibration, SpikeNetworkPlan, SpikeTrainer};
pub use adapter::VulkanProfile;
mod attention;
pub use attention::AttentionGrad;
mod decode;
pub use decode::GpuKvCache;
mod batched;
mod cable;
pub use cable::DataParallel64;
pub use cable::{
    GpuCableAdam64, GpuCableDirection, GpuCableGradients, GpuCablePass, GpuCableTensor64,
    GpuHhCable, GpuHhCable64, GpuHhLayer64, GpuHhTrainer,
};
pub mod attention_ext;
mod commands;
mod control_flow;
pub use control_flow::{
    DeviceLoop, DeviceLoopSession, DeviceRun, GpuRowGradients, GpuRows, GpuSegments, GpuWindow,
    LoopEdit, LoopRoute, LoopSlot,
};
mod grouped;
pub mod losses;
pub mod quantization;
mod regression;
mod sequence;
pub use sequence::{GpuSequence, SequenceStats};
mod storage;
mod sync_batch;
pub use sync_batch::{SyncBatch, SyncBatch64, SyncBatchGrad, SyncBatchGrad64};
mod vector;
pub mod vision_ops;
pub use commands::{BoundCompute, GpuReplay};
use commands::{CommandEncoder, Program};
pub use vector::{GumbelSample, GumbelSample64};
mod dynamics;
pub use dynamics::{GpuHhGradients, GpuHhPass, GpuStatefulNeuron, StatefulVjp};
const SCAN: &str = concat!(
    include_str!("rounding.wgsl"),
    include_str!("quantization/fp8.wgsl"),
    "\n",
    include_str!("spikes.wgsl"),
    "\n",
    include_str!("surrogate.wgsl")
);
mod embedding;
pub use embedding::{BagOffsets, GpuEmbedding, GpuEmbedding64};
mod events;
pub use events::{
    GpuPackedSpikes, GpuSpikeEvents, GpuSpikeLinear, PackedLinearGrad, SpikeLinearVjp,
};
pub use events::{GpuSpikeLinear16, PackedLinearGrad16};
pub use vision::GpuSpikeConv;
mod few_spike;
pub use few_spike::GpuFewSpike;
mod mamba;
pub use mamba::{GpuMamba3, GpuMamba3PackedVjp, GpuMamba3State, GpuMamba3Vjp};
mod flow;
mod inplace;
pub use inplace::{GpuRng, InplaceMode};
mod layout;
mod map;
mod matrix_layout;
pub mod native_bf16;
pub use native_bf16::{
    NativeBf16Activation, NativeBf16Gradients, NativeBf16Kernel, NativeBf16Layer, NativeBf16Linear,
    NativeBf16Model, NativeBf16ModelGradients, NativeBf16Optimizer,
};
mod packed16;
mod padding;
mod patches;
mod pooling;
pub use accelerate::{Accelerated16, GraphGradients16, SpikeStream, SpikeStream16};
pub use accelerate::{SpikeDirection64, SpikeTape64, SpikeTapeGradients64};
pub use accelerate::{SpikeTape, SpikeTapeGradients};
pub use accelerate::{SpikeTape16, SpikeTapeGradients16};
pub use cable::{SpikeGraphDirection64, SpikeGraphGradients64, SpikeGraphTape64};
pub use packed16::{AcceleratedAdam16, GpuFractionalPool16, GpuTensor16};
mod resample;
pub use pooling::GpuFractionalPool;
mod vision;
pub use map::Activation;
/// Activation configuration with double-precision scalar parameters.
pub type Activation64 = Activation<f64>;
pub use vision::{Conv2dGrad, GpuConv2d};
pub use vision::{Conv2dGrad as ConvNdGrad, GpuConv2d as GpuConvNd};
mod mlp;
mod plasticity;
mod readback;
pub use readback::GpuReadback;
mod rows;
mod runner;
pub use plasticity::{GpuStdp, GpuStdpConfig, GpuStdpState};
pub use runner::{
    Device, GpuHhModelTrainer, InferenceStream, ModelAdam, ModelDirection, ModelHhAdamSnapshot,
    ModelRunner, Prediction, PreparedBatch,
};
pub use xiyiml::autograd::ModelGradients;
mod recurrent;
mod slot_coding;
mod spike_memory;
mod spikes;
mod srm;
mod temporal;
pub use mlp::{GpuAdam, GpuBatches, GpuLabels, GpuMlp, GpuSamples, Target};
pub use recurrent::{
    GpuPackedSequence, GpuPackedSequence64, GpuRecurrent, GpuRecurrent64, RecurrentState,
    RecurrentState64, RecurrentVjp, RecurrentVjp64,
};
pub use spike_memory::{SpikeBackwardPlan, SpikeGradients};
pub use spikes::GpuVoltage8;
pub use spikes::{Dynamics, GpuNeuron, GpuNeuron16, SpikePrecision, SpikeVjp, SpikeVjp16};
pub use srm::{GpuSrm, GpuSrmGradState, GpuSrmState, SrmVjp};
pub use temporal::{GpuTemporal, TemporalVjp};

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline, util::DeviceExt};
use xiyiml::{Error, Result, Tensor};

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidArgument(message.into())
}

fn backend(error: impl std::fmt::Display) -> Error {
    invalid(format!("Vulkan compute: {error}"))
}

// Flat 128-lane kernels reconstruct their group as x + 65535 * y.
fn grid_128(elements: usize) -> [u32; 2] {
    let groups = (elements as u32).div_ceil(128);
    [groups.min(65535), groups.div_ceil(65535)]
}

#[derive(Debug)]
struct Context {
    device_loss: Arc<std::sync::OnceLock<String>>,
    pending: Option<Mutex<commands::SubmissionBatch>>,
    losses64: losses::Programs,
    losses: losses::Programs,
    vision_ops: vision_ops::Pipelines,
    attention_ext: attention_ext::Pipelines,
    scan_higher: std::sync::OnceLock<[ComputePipeline; 2]>,
    vector64: std::sync::OnceLock<[ComputePipeline; 5]>,
    vector: std::sync::OnceLock<[ComputePipeline; 5]>,
    cable: [std::sync::OnceLock<[ComputePipeline; 2]>; 12],
    cable_parallel: [[std::sync::OnceLock<[ComputePipeline; 2]>; 24]; 3],
    cable_geometry: [std::sync::OnceLock<[ComputePipeline; 1]>; 3],
    cable_finite: [std::sync::OnceLock<[ComputePipeline; 1]>; 2],
    inplace: std::sync::OnceLock<[ComputePipeline; 1]>,
    branches: std::sync::OnceLock<[ComputePipeline; 7]>,
    compact_rows: std::sync::OnceLock<[ComputePipeline; 4]>,
    windows: std::sync::OnceLock<[ComputePipeline; 8]>,
    optimizer: [std::sync::OnceLock<[ComputePipeline; 1]>; 2],
    conv64: std::sync::OnceLock<[ComputePipeline; 7]>,
    pad64: std::sync::OnceLock<[ComputePipeline; 1]>,
    pool64: std::sync::OnceLock<[ComputePipeline; 6]>,
    patches64: std::sync::OnceLock<[ComputePipeline; 2]>,
    affine64: std::sync::OnceLock<[ComputePipeline; 2]>,
    unpool64: std::sync::OnceLock<[ComputePipeline; 2]>,
    grid64: std::sync::OnceLock<[ComputePipeline; 3]>,
    resample64: std::sync::OnceLock<[ComputePipeline; 1]>,
    random64: std::sync::OnceLock<[ComputePipeline; 4]>,
    norm64: std::sync::OnceLock<[ComputePipeline; 7]>,
    layout64: std::sync::OnceLock<[ComputePipeline; 1]>,
    rows64: std::sync::OnceLock<[ComputePipeline; 2]>,
    graph64: std::sync::OnceLock<[ComputePipeline; 9]>,
    cable_adam64: std::sync::OnceLock<[ComputePipeline; 1]>,
    cable_layout64: std::sync::OnceLock<[ComputePipeline; 1]>,
    cable_train64: std::sync::OnceLock<[ComputePipeline; 3]>,
    curvature: std::sync::OnceLock<[ComputePipeline; 1]>,
    cable_hvp: [std::sync::OnceLock<[ComputePipeline; 1]>; 3],
    cable_reduce: [std::sync::OnceLock<[ComputePipeline; 1]>; 3],
    cable_cast: std::sync::OnceLock<[ComputePipeline; 1]>,
    counters: Counters,
    name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    limit: u64,
    attention: [ComputePipeline; 2],
    kv: [ComputePipeline; 3],
    attention_grad: [[ComputePipeline; 2]; 5],
    attention_grad64: Option<[[ComputePipeline; 2]; 4]>,
    attention64: Option<ComputePipeline>,
    masked_attention: ComputePipeline,
    masked_attention64: Option<ComputePipeline>,
    masked_scores: ComputePipeline,
    attention_tangent: std::sync::OnceLock<[ComputePipeline; 2]>,
    attention_probabilities: std::sync::OnceLock<[ComputePipeline; 2]>,
    batched: ComputePipeline,
    reduced_product: ComputePipeline,
    gemm: [ComputePipeline; 4],
    vector_gemm: [[ComputePipeline; 4]; 2],
    wide_product: Option<ComputePipeline>,
    stream_edges: Option<[ComputePipeline; 4]>,
    narrow: [ComputePipeline; 4],
    small_linear: ComputePipeline,
    objective: ComputePipeline,
    mse: ComputePipeline,
    regression: [ComputePipeline; 3],
    reduce: ComputePipeline,
    epoch: ComputePipeline,
    gather: ComputePipeline,
    adam: ComputePipeline,
    bias: ComputePipeline,
    normalized_rows: [std::sync::OnceLock<[ComputePipeline; 1]>; 2],
    rows: ComputePipeline,
    ordered_rows: ComputePipeline,
    batch_norm: [ComputePipeline; 3],
    batch_norm_hvp: std::sync::OnceLock<[ComputePipeline; 4]>,
    frame_batch_norm: std::sync::OnceLock<[ComputePipeline; 4]>,
    argmax: ComputePipeline,
    wide_index: ComputePipeline,
    classify: ComputePipeline,
    layout: ComputePipeline,
    map: ComputePipeline,
    specialized_map: std::sync::OnceLock<[ComputePipeline; 2]>,
    pointwise: [ComputePipeline; 2],
    fptt: ComputePipeline,
    ema: ComputePipeline,
    half_gemm: Option<ComputePipeline>,
    unscale: std::sync::OnceLock<[ComputePipeline; 1]>,
    rounded_gemm: std::sync::OnceLock<[ComputePipeline; 1]>,
    cast_precision: std::sync::OnceLock<[ComputePipeline; 1]>,
    packed16: std::sync::OnceLock<packed16::Pipelines>,
    packed_pool16: std::sync::OnceLock<[ComputePipeline; 5]>,
    pad_axis: ComputePipeline,
    pad_plane: ComputePipeline,
    pad_plane_grad: ComputePipeline,
    pad_volume_grad: ComputePipeline,
    resample: ComputePipeline,
    resample_plane: ComputePipeline,
    resize_double: ComputePipeline,
    conv_resize: ComputePipeline,
    filters: Mutex<resample::Filters>,
    flows: Mutex<Vec<flow::Compiled>>,
    choose: [ComputePipeline; 2],
    nonlinear: [ComputePipeline; 6],
    rrelu: [ComputePipeline; 3],
    mamba: [ComputePipeline; 2],
    mamba_scan: [ComputePipeline; 5],
    binary_vjp: ComputePipeline,
    gates: [ComputePipeline; 2],
    vision: [ComputePipeline; 20],
    pooling: [ComputePipeline; 9],
    patches: [ComputePipeline; 2],
    dropout: [ComputePipeline; 2],
    events: [ComputePipeline; 7],
    scatter_spikes: std::sync::OnceLock<[ComputePipeline; 10]>,
    packed_conv: std::sync::OnceLock<[ComputePipeline; 5]>,
    plasticity: [ComputePipeline; 4],
    spike_weight: ComputePipeline,
    temporal: [ComputePipeline; 2],
    standardized: [ComputePipeline; 2],
    population: [ComputePipeline; 3],
    coding: [ComputePipeline; 5],
    few_spike: ComputePipeline,
    embedding: [ComputePipeline; 6],
    embedding64: std::sync::OnceLock<[ComputePipeline; 6]>,
    quantization: quantization::Programs,
    recurrent: [[ComputePipeline; 2]; 2],
    recurrent64: [std::sync::OnceLock<[ComputePipeline; 2]>; 2],
    spikes: [ComputePipeline; 3],
    precise_spikes: std::sync::OnceLock<[ComputePipeline; 8]>,
    native_spikes: std::sync::OnceLock<[ComputePipeline; 4]>,
    eager_spikes: std::sync::OnceLock<[ComputePipeline; 2]>,
    bptt: [ComputePipeline; 3],
    bptt32: [ComputePipeline; 2],
    packed: ComputePipeline,
    dummy: Buffer,
    unit_seed: Buffer,
    staging: Mutex<Option<Buffer>>,
    uniforms: Mutex<std::collections::HashMap<Vec<u32>, Buffer>>,
    products: storage::OpCache,
    projections: storage::OpCache,
    sdpa: storage::OpCache,
    padding: storage::OpCache,
    point_ops: storage::OpCache,
}

#[derive(Debug, Default)]
struct Counters {
    upload: AtomicU64,
    download: AtomicU64,
    submit: AtomicU64,
    completed: AtomicU64,
    wait: AtomicU64,
}

/// Context-wide logical payload bytes, command submissions, and explicit host waits.
/// Excludes uniforms, driver overhead and device-local copies.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TransferStats {
    pub uploaded_bytes: u64,
    pub downloaded_bytes: u64,
    pub submissions: u64,
    pub waits: u64,
}

impl TransferStats {
    pub fn since(self, start: Self) -> Self {
        Self {
            uploaded_bytes: self.uploaded_bytes.saturating_sub(start.uploaded_bytes),
            downloaded_bytes: self.downloaded_bytes.saturating_sub(start.downloaded_bytes),
            submissions: self.submissions.saturating_sub(start.submissions),
            waits: self.waits.saturating_sub(start.waits),
        }
    }
}

/// Clones share a device, command queue and compiled pipelines.
#[derive(Clone, Debug)]
pub struct Gpu(Arc<Context>, InplaceMode);

/// Dense row-major GPU storage. Only explicit downloads synchronize with the host.
#[derive(Clone, Debug)]
pub struct GpuTensor {
    tokens: Option<embedding::TokenInfo>,
    gpu: Gpu,
    buffer: storage::Storage,
    shape: Vec<usize>,
}

// Segments can contain only device commands. A readback would see stale data.
thread_local! {
    static SEGMENT: std::cell::RefCell<Option<(Gpu, CommandEncoder)>> = const {std::cell::RefCell::new(None)};
}

impl Gpu {
    pub fn transfer_stats(&self) -> TransferStats {
        let c = &self.0.counters;
        TransferStats {
            uploaded_bytes: c.upload.load(Ordering::Relaxed),
            downloaded_bytes: c.download.load(Ordering::Relaxed),
            submissions: c.submit.load(Ordering::Relaxed),
            waits: c.wait.load(Ordering::Relaxed),
        }
    }
    pub(crate) fn cached_program<'a, const N: usize>(
        &self,
        cache: &'a std::sync::OnceLock<[ComputePipeline; N]>,
        entries: [&str; N],
        constants: &[(&str, f64)],
        source: &str,
    ) -> Result<&'a [ComputePipeline; N]> {
        if let Some(kernels) = cache.get() {
            return Ok(kernels);
        }
        let device = &self.0.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(entries[0]),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let kernels = entries.map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants,
                    ..Default::default()
                },
                cache: None,
            })
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            // wgpu reports the source diagnostics separately from the error scope.
            let info = pollster::block_on(module.get_compilation_info());
            if let Some(msg) = info
                .messages
                .into_iter()
                .find(|m| m.message_type == wgpu::CompilationMessageType::Error)
            {
                let at = msg
                    .location
                    .map(|p| format!(" at {}:{}", p.line_number, p.line_position))
                    .unwrap_or_default();
                return Err(backend(format!("{}{}: {}", entries[0], at, msg.message)));
            }
            return Err(backend(error));
        }
        Ok(cache.get_or_init(|| kernels))
    }
    fn segment<T>(&self, run: impl FnOnce() -> Result<T>) -> Result<T> {
        if SEGMENT.with_borrow(|slot| {
            slot.as_ref()
                .is_some_and(|(g, _)| Arc::ptr_eq(&self.0, &g.0))
        }) {
            return run();
        }
        let (encoder, value) = self.capture_with(CommandEncoder::standalone(self), run)?;
        self.submit(encoder);
        Ok(value)
    }
    fn capture<T>(&self, run: impl FnOnce() -> Result<T>) -> Result<(CommandEncoder, T)> {
        self.capture_with(CommandEncoder::new(self), run)
    }
    fn capture_with<T>(
        &self,
        encoder: CommandEncoder,
        run: impl FnOnce() -> Result<T>,
    ) -> Result<(CommandEncoder, T)> {
        self.ensure_device()?;
        if SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid("cannot nest independent GPU captures"));
        }
        struct Guard;
        impl Drop for Guard {
            fn drop(&mut self) {
                SEGMENT.take();
            }
        }
        SEGMENT.set(Some((self.clone(), encoder)));
        let _guard = Guard;
        let value = run()?;
        let (_, encoder) = SEGMENT.take().unwrap();
        Ok((encoder, value))
    }

    fn open_with_features(adapter: wgpu::Adapter, optional: wgpu::Features) -> Result<Self> {
        let required_limits = adapter::compute_limits(&adapter.limits())?;
        let wide = required_limits.max_compute_workgroup_storage_size >= 24 * 1024;
        let descriptor = wgpu::DeviceDescriptor {
            required_features: adapter.features() & optional,
            required_limits,
            ..Default::default()
        };
        let (device, queue) =
            pollster::block_on(adapter.request_device(&descriptor)).map_err(backend)?;
        // The callback must not retain the device (even indirectly).
        let device_loss = Arc::new(std::sync::OnceLock::new());
        let notice = device_loss.clone();
        device.set_device_lost_callback(move |reason, message| {
            let _ = notice.set(format!("{reason:?}: {message}"));
        });
        let fp16 = device.features().contains(wgpu::Features::SHADER_F16);
        let limits = device.limits();
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let modules = std::cell::RefCell::new(std::collections::HashMap::new());
        let compile = |source: &'static str, entry: &'static str, constants: &[(&str, f64)]| {
            let mut modules = modules.borrow_mut();
            let module = modules.entry(source).or_insert_with(|| {
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(entry),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                })
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants,
                    ..Default::default()
                },
                cache: None,
            })
        };
        let attention = |source, entry| {
            let plain = compile(source, entry, &[]);
            let packed = if entry == "normalize" {
                plain.clone()
            } else {
                compile(source, entry, &[("interleaved", 1.)])
            };
            [plain, packed]
        };
        let scan = |entry| [0., 1., 2.].map(|mode| compile(SCAN, entry, &[("fixed_mode", mode)]));
        const STREAM: &str = concat!(
            "const depth = 32u;\n",
            include_str!("gemm_aligned.wgsl"),
            "\n",
            include_str!("gemm_stream.wgsl"),
            "\n",
            include_str!("gemm_wide.wgsl")
        );
        let vector_gemm = [0., 1.].map(|edges| {
            std::array::from_fn(|i| {
                let (source, entry) = if wide && edges == 0. {
                    (STREAM, "stream")
                } else if wide && i == 0 {
                    (STREAM, "gemm")
                } else {
                    (
                        concat!("const depth = 16u;\n", include_str!("gemm_aligned.wgsl")),
                        "gemm",
                    )
                };
                compile(source, entry, &[("mode", i as f64), ("edges", edges)])
            })
        });
        let context = Arc::new(Context {
            device_loss,
            pending: Some(Mutex::new(commands::SubmissionBatch::automatic())),
            losses64: Default::default(),
            losses: Default::default(),
            vision_ops: Default::default(),
            attention_ext: Default::default(),
            vector64: Default::default(),
            vector: Default::default(),
            scan_higher: Default::default(),
            counters: Counters::default(),
            ema: compile(include_str!("accelerate/ema.wgsl"), "update", &[]),
            half_gemm: fp16.then(|| compile(concat!(
                "enable f16;\nalias Tile = vec4h;\nfn operand(x:f32)->f16{return f16(x);}\n",
                include_str!("rounding.wgsl"),include_str!("accelerate/amp.wgsl")
            ), "half_gemm", &[])),
            unscale: Default::default(),
            rounded_gemm: Default::default(),
            cast_precision: Default::default(),
            packed16: Default::default(),
            packed_pool16: Default::default(),
            cable: Default::default(),
            cable_parallel: Default::default(),
            cable_geometry: Default::default(),
            cable_finite: Default::default(),
            optimizer: Default::default(),
            layout64: Default::default(),
            rows64: Default::default(),
            graph64: Default::default(),
            random64: Default::default(),
            norm64: Default::default(),
            conv64: Default::default(),
            pad64: Default::default(),
            pool64: Default::default(),
            patches64: Default::default(),
            affine64: Default::default(),
            unpool64: Default::default(),
            grid64: Default::default(),
            resample64: Default::default(),
            cable_adam64: Default::default(),
            cable_layout64: Default::default(),
            cable_train64: Default::default(),
            curvature: Default::default(),
            cable_hvp: Default::default(),
            cable_reduce: Default::default(),
            cable_cast: Default::default(),
            name: adapter.get_info().name,
            limit: limits
                .max_buffer_size
                .min(limits.max_storage_buffer_binding_size),
            attention: attention(include_str!("attention.wgsl"), "attention"),
            kv: ["append_kv", "decode_kv", "merge_kv"]
                .map(|entry| compile(include_str!("decode.wgsl"), entry, &[])),
            attention_grad: [
                "scores",
                "normalize",
                "query_grad",
                "key_grad",
                "value_grad",
            ]
            .map(|entry| attention(include_str!("attention_grad.wgsl"), entry)),
            attention_grad64: wide.then(|| {
                ["scores64", "query_grad64", "key_grad64", "value_grad64"].map(|entry| {
                    attention(
                        concat!(
                            include_str!("attention_grad.wgsl"),
                            "\n",
                            include_str!("attention_grad64.wgsl")
                        ),
                        entry,
                    )
                })
            }),
            attention64: wide.then(|| compile(include_str!("attention.wgsl"), "attention64", &[])),
            masked_attention: compile(
                include_str!("attention.wgsl"),
                "attention",
                &[("masked", 1.), ("interleaved", 1.)],
            ),
            masked_attention64: wide.then(|| {
                compile(
                    include_str!("attention.wgsl"),
                    "attention64",
                    &[("masked", 1.)],
                )
            }),
            attention_tangent: std::sync::OnceLock::new(),
            attention_probabilities: std::sync::OnceLock::new(),
            masked_scores: compile(
                include_str!("attention_grad.wgsl"),
                "scores",
                &[("masked", 1.), ("interleaved", 1.)],
            ),
            batched: compile(include_str!("batched.wgsl"), "batch_product", &[]),
            reduced_product: compile(include_str!("batched.wgsl"), "reduced_product", &[]),
            gemm: std::array::from_fn(|i| {
                compile(include_str!("gemm.wgsl"), "gemm", &[("mode", i as f64)])
            }),
            wide_product: wide.then(|| compile(STREAM, "wide_product", &[("mode", 0.)])),
            stream_edges: wide.then(|| {
                std::array::from_fn(|i| {
                    if i == 1 {
                        vector_gemm[1][i].clone()
                    } else {
                        compile(STREAM, "stream", &[("mode", i as f64), ("edges", 1.)])
                    }
                })
            }),
            vector_gemm,
            narrow: std::array::from_fn(|i| {
                compile(include_str!("gemm.wgsl"), "narrow", &[("mode", i as f64)])
            }),
            small_linear: compile(include_str!("gemm.wgsl"), "small_linear", &[("mode", 1.)]),
            objective: compile(include_str!("objective.wgsl"), "objective", &[]),
            mse: compile(include_str!("objective.wgsl"), "mse", &[]),
            regression: ["regression", "regression_vjp", "regression_mean"]
                .map(|entry| compile(include_str!("regression.wgsl"), entry, &[])),
            reduce: compile(include_str!("reduce.wgsl"), "reduce", &[]),
            epoch: compile(include_str!("epoch.wgsl"), "average", &[]),
            gather: compile(include_str!("gather.wgsl"), "gather", &[]),
            adam: compile(include_str!("adam.wgsl"), "adam", &[]),
            bias: compile(include_str!("bias.wgsl"), "bias_sgd", &[]),
            normalized_rows: Default::default(),
            rows: compile(include_str!("rows.wgsl"), "rows", &[]),
            ordered_rows: compile(include_str!("rows.wgsl"), "ordered_rows", &[]),
            batch_norm_hvp: std::sync::OnceLock::new(),
            frame_batch_norm: std::sync::OnceLock::new(),
            batch_norm: ["advance", "batch_forward", "batch_reverse"]
                .map(|entry| compile(include_str!("accelerate/batch_norm.wgsl"), entry, &[])),
            argmax: compile(include_str!("argmax.wgsl"), "argmax", &[]),
            wide_index: compile(include_str!("argmax.wgsl"), "wide_index", &[]),
            classify: compile(include_str!("argmax.wgsl"), "classify", &[]),
            layout: compile(
                concat!("alias Scalar=f32;\n", include_str!("layout.wgsl")),
                "layout_transform",
                &[],
            ),
            specialized_map: Default::default(),
            map: compile(include_str!("map.wgsl"), "map_values", &[]),
            pointwise: ["pointwise", "branches"]
                .map(|entry| compile(include_str!("map.wgsl"), entry, &[])),
            fptt: compile(include_str!("accelerate/fptt.wgsl"), "update", &[]),
            pad_axis: compile(
                concat!(
                    "alias PadReal=f32; alias PadFill=f32;\n",
                    include_str!("padding.wgsl")
                ),
                "pad_axis",
                &[],
            ),
            pad_plane: compile(include_str!("padding_plane.wgsl"), "pad_plane", &[]),
            pad_plane_grad: compile(include_str!("padding_plane.wgsl"), "pad_plane_grad", &[]),
            pad_volume_grad: compile(include_str!("padding_plane.wgsl"), "pad_volume_grad", &[]),
            resample: compile(include_str!("resample.wgsl"), "resample", &[]),
            resample_plane: compile(include_str!("resample_plane.wgsl"), "resample_plane", &[]),
            resize_double: compile(include_str!("resize_double.wgsl"), "resize_double", &[]),
            conv_resize: compile(include_str!("conv_resize.wgsl"), "conv_resize", &[]),
            filters: Mutex::default(),
            population: ["encode", "derive", "poisson"].map(|k| {
                compile(
                    concat!(include_str!("splitmix.wgsl"), "\n", include_str!("population.wgsl")),
                    k,
                    &[],
                )
            }),
            flows: Mutex::default(),
            choose: ["choose", "route"].map(|k| compile(include_str!("select.wgsl"), k, &[])),
            nonlinear: [
                "glu",
                "prelu",
                "prelu_grad",
                "local_norm",
                "local_grad",
                "channel_sum",
            ]
            .map(|entry| compile(include_str!("accelerate/nonlinear.wgsl"), entry, &[])),
            rrelu: ["count_slopes", "reserve_slopes", "apply_slopes"].map(|entry| {
                compile(
                    concat!(
                        include_str!("splitmix.wgsl"),
                        "\n",
                        include_str!("accelerate/rrelu.wgsl"),
                        "\n",
                        include_str!("accelerate/rrelu_scan.wgsl")
                    ),
                    entry,
                    &[],
                )
            }),
            mamba: ["mamba_forward", "mamba_vjp"]
                .map(|entry| compile(include_str!("mamba.wgsl"), entry, &[])),
            mamba_scan: ["scan", "read_state", "adjoint", "qk_grad", "parameter_grad"]
                .map(|entry| compile(include_str!("mamba/scan.wgsl"), entry, &[])),
            binary_vjp: compile(include_str!("map.wgsl"), "binary_vjp", &[]),
            gates: ["gated", "gated_vjp"]
                .map(|entry| compile(include_str!("map.wgsl"), entry, &[])),
            vision: [
                "conv",
                "conv_tiled",
                "conv_dx",
                "conv_dw",
                "conv_db",
                "pool",
                "pool_dx",
                "conv3",
                "conv3_dx",
                "conv3_dw",
                "pool2_dx",
                "conv_volume",
                "conv_volume_dx",
                "conv_volume_dw",
                "conv_point",
                "conv_point4",
                "conv_point4_dx",
                "conv_depth3",
                "conv_depth3_dx",
                "pool2",
            ]
            .map(|entry| {
                compile(
                    concat!(
                        "alias ConvReal=f32;\n",
                        include_str!("vision.wgsl"),
                        "\n",
                        include_str!("conv_direct.wgsl")
                    ),
                    entry,
                    &[],
                )
            }),
            patches: ["unfold", "fold"].map(|entry| {
                compile(
                    concat!("alias PatchReal=f32;\n", include_str!("patches.wgsl")),
                    entry,
                    &[],
                )
            }),
            pooling: [
                "forward",
                "backward",
                "max_partition_dx",
                "fractional_samples",
                "fractional_forward",
                "fractional_backward",
                "max_jvp",
                "lp_jvp",
                "lp_reverse",
            ]
            .map(|entry| {
                compile(
                    concat!(
                        include_str!("splitmix.wgsl"),
                        "\n",
                        include_str!("pool_geometry.wgsl"),
                        "\n",
                        include_str!("pooling/value.wgsl"),
                        include_str!("pooling/fractional.wgsl"),
                        include_str!("pooling.wgsl")
                    ),
                    entry,
                    &[],
                )
            }),
            dropout: ["reserve", "dropout"].map(|entry| {
                compile(
                    concat!(
                        include_str!("splitmix.wgsl"),
                        "\n",
                        include_str!("accelerate/dropout.wgsl")
                    ),
                    entry,
                    &[],
                )
            }),
            plasticity: ["spike_traces", "synapse_pairs", "conv_pairs", "pad_frames"]
                .map(|entry| compile(include_str!("plasticity.wgsl"), entry, &[])),
            scatter_spikes:Default::default(),
            packed_conv: Default::default(),
            events: [
                "accumulate",
                "as_float",
                "unpack_spikes",
                "spike_linear",
                "packed_weight_grad",
                "spike_linear_wide",
                "spike_linear_sparse",
            ]
            .map(|entry| compile(include_str!("events.wgsl"), entry, &[])),
            spike_weight: compile(include_str!("spikes_weight.wgsl"), "spike_weight", &[]),
            embedding64: Default::default(),
            quantization: Default::default(),
            embedding: embedding::ENTRIES.map(|entry| compile(embedding::F32_SOURCE, entry, &[])),
            recurrent64: Default::default(),
            recurrent: [0., 1.].map(|packed| {
                ["scan", "bptt"]
                    .map(|entry| compile(recurrent::F32_SOURCE, entry, &[("PACKED", packed)]))
            }),
            coding: ["quant", "tuning", "tuning_grad", "dsr", "dsr_grad"]
                .map(|entry| compile(include_str!("accelerate/coding.wgsl"), entry, &[])),
            few_spike: compile(
                concat!(
                    include_str!("few_spike.wgsl"),
                    "\n",
                    include_str!("surrogate.wgsl")
                ),
                "decode",
                &[],
            ),
            standardized: ["standardize", "standardize_vjp"]
                .map(|entry| compile(include_str!("accelerate/standardized.wgsl"), entry, &[])),
            temporal: ["temporal", "psn_grad"].map(|entry| {
                compile(
                    concat!(
                        include_str!("temporal.wgsl"),
                        "\n",
                        include_str!("surrogate.wgsl")
                    ),
                    entry,
                    &[],
                )
            }),
            spikes: scan("spikes"),
            precise_spikes: std::sync::OnceLock::new(),
            native_spikes: std::sync::OnceLock::new(),
            eager_spikes: Default::default(),
            bptt: scan("bptt"),
            bptt32: [0., 1.].map(|mode| compile(SCAN, "bptt32", &[("fixed_mode", mode)])),
            packed: compile(SCAN, "packed", &[]),
            staging: Mutex::new(None),
            uniforms: Mutex::default(),
            products: storage::OpCache::default(),
            projections: storage::OpCache::default(),
            sdpa: storage::OpCache::default(),
            padding: storage::OpCache::default(),
            point_ops: storage::OpCache::default(),
            dummy: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: &[0; 16],
                usage: Usage::STORAGE,
            }),
            unit_seed: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scalar objective seed"),
                contents: &1.0f32.to_ne_bytes(),
                usage: Usage::STORAGE | Usage::COPY_SRC,
            }),
            device,
            queue,
            inplace: Default::default(),
            branches: Default::default(),
            compact_rows: Default::default(),
            windows: Default::default(),
        });
        let gpu = Self(context, InplaceMode::default());
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(backend(error));
        }
        Ok(gpu)
    }

    pub fn name(&self) -> &str {
        &self.0.name
    }

    /// The first device-loss notification observed on this context. This does
    /// not poll the driver. Use [Gpu::synchronize] to check pending work.
    pub fn device_loss_reason(&self) -> Option<&str> {
        self.0.device_loss.get().map(String::as_str)
    }

    fn ensure_device(&self) -> Result<()> {
        if let Some(cause) = self.device_loss_reason() {
            return Err(backend(format_args!(
                "GPU device lost on {} ({cause}). Recreate the GPU and restore a verified checkpoint.",
                self.name()
            )));
        }
        Ok(())
    }

    // Only publish the submission count sampled *before* the poll. A producer
    // sharing this context may have submitted more work while we were waiting.
    fn poll_complete(&self, through: u64) -> Result<bool> {
        let status = self.0.device.poll(wgpu::PollType::Poll);
        self.ensure_device()?;
        if matches!(status.map_err(backend)?, wgpu::PollStatus::QueueEmpty) {
            self.0
                .counters
                .completed
                .fetch_max(through, Ordering::Release);
            return Ok(true);
        }
        Ok(false)
    }

    // Explicit fences must test their own submission even if another thread
    // is between queue.submit and publishing the new counter.
    fn submitted_ready(&self, index: Option<&wgpu::SubmissionIndex>, through: u64) -> Result<bool> {
        self.ensure_device()?;
        let counters = &self.0.counters;
        if counters.completed.load(Ordering::Acquire) >= through {
            return Ok(true);
        }
        let Some(index) = index else {
            return self.poll_complete(through);
        };
        let poll = self.0.device.poll(wgpu::PollType::Wait {
            submission_index: Some(index.clone()),
            timeout: Some(std::time::Duration::ZERO),
        });
        self.ensure_device()?;
        match poll {
            Ok(status) if status.wait_finished() => {
                counters.completed.fetch_max(through, Ordering::Release);
                Ok(true)
            }
            Ok(_) | Err(wgpu::PollError::Timeout) => Ok(false),
            Err(err) => Err(backend(err)),
        }
    }

    /// Flush completed resident calls and test for completion without blocking.
    /// A false result means the host can continue working and check again later.
    /// This does not close a batch or recording in progress.
    pub fn try_synchronize(&self) -> Result<bool> {
        self.ensure_device()?;
        let (index, through) = self.flush_point();
        self.submitted_ready(index.as_ref(), through)
    }

    /// Wait for completion, including previously submitted training updates.
    pub fn synchronize(&self) -> Result<()> {
        self.ensure_device()?;
        let (index, through) = self.flush_point();
        self.wait_submitted(index, through)
    }

    /// Submit pending calls and capture a completion point without waiting.
    /// Subsequent calls can be queued before [GpuFence::wait]. With the
    /// immediate submission policy a wait can include later queue work.
    pub fn fence(&self) -> GpuFence {
        let (index, through) = self.flush_point();
        GpuFence {
            gpu: self.clone(),
            index,
            through,
        }
    }

    fn wait_submitted(&self, index: Option<wgpu::SubmissionIndex>, through: u64) -> Result<()> {
        self.ensure_device()?;
        let counters = &self.0.counters;
        counters.wait.fetch_add(1, Ordering::Relaxed);
        // A short wait can finish before an OS wakeup. If another producer
        // queues work past this fence, switch to nonblocking probes of the
        // exact submission, even when the newer work arrived mid-poll.
        if !poll_briefly(|| {
            // Another waiter may already have drained this prefix.
            if counters.completed.load(Ordering::Acquire) >= through {
                return Ok(true);
            }
            if index.is_some() && counters.submit.load(Ordering::Acquire) > through {
                self.submitted_ready(index.as_ref(), through)
            } else {
                self.poll_complete(through)
            }
        })? {
            self.wait_point(index, through)?;
        }
        Ok(())
    }

    fn wait_point(&self, index: Option<wgpu::SubmissionIndex>, through: u64) -> Result<()> {
        let poll = self.0.device.poll(wgpu::PollType::Wait {
            submission_index: index,
            timeout: None,
        });
        self.ensure_device()?;
        poll.map_err(backend)?;
        self.0
            .counters
            .completed
            .fetch_max(through, Ordering::Release);
        Ok(())
    }

    fn check(&self, tensor: &GpuTensor) -> Result<()> {
        if !Arc::ptr_eq(&self.0, &tensor.gpu.0) {
            return Err(invalid("tensor is on a different GPU context"));
        }
        Ok(())
    }

    fn bytes(&self, shape: &[usize]) -> Result<u64> {
        self.ensure_device()?;
        shape
            .iter()
            .try_fold(4u64, |bytes, &n| bytes.checked_mul(n as u64))
            .filter(|&n| n > 0 && n <= self.0.limit && n / 4 <= u32::MAX as u64)
            .ok_or_else(|| Error::InvalidShape(format!("empty or oversized GPU tensor {shape:?}")))
    }

    fn allocate(&self, shape: &[usize]) -> Result<GpuTensor> {
        let size = self.bytes(shape)?;
        let buffer = self.0.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: readback::storage_usage(self, size),
            mapped_at_creation: false,
        });
        Ok(GpuTensor {
            gpu: self.clone(),
            buffer: buffer.into(),
            tokens: None,
            shape: shape.to_vec(),
        })
    }

    fn init(&self, words: &[u32], usage: Usage) -> Buffer {
        if !usage.contains(Usage::UNIFORM) {
            self.0
                .counters
                .upload
                .fetch_add(std::mem::size_of_val(words) as u64, Ordering::Relaxed);
        }
        self.0
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(words),
                usage,
            })
    }

    /// Copy a CPU F32 tensor in logical order, including strided views.
    pub fn upload(&self, tensor: &Tensor) -> Result<GpuTensor> {
        let shape = tensor.shape();
        self.bytes(&shape)?;
        let buffer = tensor.cpu_read(
            |values| {
                Ok(self.init(
                    bytemuck::cast_slice(values),
                    Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
                ))
            },
            |_| {
                Err(invalid(
                    "GPU upload requires F32, convert explicitly with to_dtype",
                ))
            },
        )??;
        Ok(GpuTensor {
            gpu: self.clone(),
            buffer: buffer.into(),
            tokens: None,
            shape,
        })
    }

    fn record<T>(&self, f: impl FnOnce(&mut CommandEncoder) -> Result<T>) -> Result<T> {
        self.ensure_device()?;
        let mut op = Some(f);
        if let Some(value) = SEGMENT.with_borrow_mut(|slot| {
            let (gpu, encoder) = slot.as_mut()?;
            if !Arc::ptr_eq(&gpu.0, &self.0) {
                return Some(Err(invalid("cannot record a different GPU context")));
            }
            Some(op.take().unwrap()(encoder))
        }) {
            return value;
        }
        let mut encoder = CommandEncoder::standalone(self);
        let value = op.unwrap()(&mut encoder)?;
        self.submit(encoder);
        Ok(value)
    }

    fn dispatch(
        &self,
        encoder: &mut CommandEncoder,
        pipeline: &ComputePipeline,
        params: &[u32],
        buffers: &[&Buffer],
        grid: [u32; 2],
    ) -> Result<()> {
        self.prepare(pipeline, params, buffers, grid)?
            .encode(encoder);
        Ok(())
    }

    fn prepare(
        &self,
        pipeline: &ComputePipeline,
        params: &[u32],
        buffers: &[&Buffer],
        grid: [u32; 2],
    ) -> Result<Dispatch> {
        let uniform = self.uniform(params);
        self.bind(pipeline, &uniform, buffers, grid)
    }

    fn uniform(&self, params: &[u32]) -> Buffer {
        if params.len() > 64 {
            return self.init(params, Usage::UNIFORM);
        }
        let mut cache = self.0.uniforms.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(value) = cache.get(params) {
            return value.clone();
        }
        let value = self.init(params, Usage::UNIFORM);
        if cache.len() >= 128 {
            cache.clear();
        }
        cache.insert(params.to_vec(), value.clone());
        value
    }

    fn bind(
        &self,
        pipeline: &ComputePipeline,
        uniform: &Buffer,
        buffers: &[&Buffer],
        grid: [u32; 2],
    ) -> Result<Dispatch> {
        if grid.iter().any(|&n| n == 0 || n > 65535) {
            return Err(Error::InvalidShape(format!(
                "unsupported workgroup grid {grid:?}"
            )));
        }
        let entries: Vec<_> = std::iter::once(uniform)
            .chain(buffers.iter().copied())
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let group = self.0.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Ok(Dispatch {
            pipeline: pipeline.clone(),
            group,
            grid,
        })
    }

    /// Vector, matrix or broadcasted batch product. The result stays on this GPU.
    pub fn matmul(&self, left: &GpuTensor, right: &GpuTensor) -> Result<GpuTensor> {
        self.check(left)?;
        self.check(right)?;
        let (a, b) = left.matrix_inputs(right)?;
        let y = self
            .0
            .products
            .run(self, &[&a, &b], &[0], || a.matrix_product(&b, false, false))?;
        if left.shape.len() != 1 && right.shape.len() != 1 {
            return Ok(y);
        }
        let mut shape = y.shape.clone();
        if left.shape.len() == 1 {
            shape.remove(shape.len() - 2);
        }
        if right.shape.len() == 1 {
            shape.pop();
        }
        y.reshape(&shape)
    }

    // Input rows and the output must each have a whole number of vec4 elements.
    fn vector_gemm(
        &self,
        m: u32,
        n: u32,
        k: u32,
        transpose_left: bool,
    ) -> Option<&[ComputePipeline; 4]> {
        let width = if transpose_left { m } else { k };
        if !width.is_multiple_of(4) || !n.is_multiple_of(4) {
            return None;
        }
        let full = m.is_multiple_of(64) && n.is_multiple_of(64) && k.is_multiple_of(16);
        if !full
            && m.min(n) <= 512
            && let Some(stream) = &self.0.stream_edges
        {
            return Some(stream);
        }
        Some(&self.0.vector_gemm[usize::from(!full)])
    }

    fn wide_product(&self, m: u32, n: u32, k: u32, batches: usize) -> Option<&ComputePipeline> {
        self.0.wide_product.as_ref().filter(|_| {
            m.min(n) >= 256
                && k >= 256
                && m.is_multiple_of(64)
                && n.is_multiple_of(128)
                && k.is_multiple_of(8)
                && (m as usize * n as usize * batches) >= 1_048_576
        })
    }

    fn product(
        &self,
        a: &GpuTensor,
        b: &GpuTensor,
        out: &GpuTensor,
        op: Product<'_>,
    ) -> Result<Dispatch> {
        let [m, n] = out.matrix()?.map(|x| x as u32);
        let (mode, extra, relu, lr) = match op {
            Product::Plain => (0, None, false, 0.),
            Product::Linear(bias, relu) => (1, bias, relu, 0.),
            Product::HiddenGradient(mask) => (2, Some(mask), false, 0.),
            Product::WeightStep(lr) => (3, None, false, lr),
        };
        let k = a.shape[usize::from(mode != 3)] as u32;
        if mode != 2
            && lr == 0.
            && let Some((pipeline, rounding)) = self.autocast_product()?
        {
            return self.prepare(
                pipeline,
                &[
                    m,
                    n,
                    k,
                    extra.is_some() as u32,
                    relu as u32,
                    mode as u32,
                    rounding,
                ],
                &[
                    &a.buffer,
                    &b.buffer,
                    extra.map_or(&self.0.dummy, |x| &x.buffer),
                    &out.buffer,
                ],
                [n.div_ceil(64), m.div_ceil(64)],
            );
        }
        let (pipeline, grid) =
            if mode == 1 && k.is_multiple_of(4) && m.min(n) <= 32 && m * n <= 16384 {
                (&self.0.small_linear, [n.div_ceil(4), m.div_ceil(8)])
            } else if m.min(n) <= 32 && m.max(n) <= 16 * 65535 {
                (&self.0.narrow[mode], [n.div_ceil(16), m.div_ceil(16)])
            } else if mode == 0
                && let Some(wide) = self.wide_product(m, n, k, 1)
            {
                (wide, [n / 128, m / 64])
            } else if let Some(vector) = self.vector_gemm(m, n, k, mode == 3) {
                (&vector[mode], [n.div_ceil(64), m.div_ceil(64)])
            } else {
                (&self.0.gemm[mode], [n.div_ceil(64), m.div_ceil(64)])
            };
        self.prepare(
            pipeline,
            &[
                m,
                n,
                k,
                extra.is_some() as u32,
                relu as u32,
                lr.to_bits(),
                0,
                0,
            ],
            &[
                &a.buffer,
                &b.buffer,
                extra.map_or(&self.0.dummy, |x| &x.buffer),
                &out.buffer,
            ],
            grid,
        )
    }
}

#[derive(Debug, Clone)]
struct Dispatch {
    pipeline: ComputePipeline,
    group: wgpu::BindGroup,
    grid: [u32; 2],
}

impl Dispatch {
    fn encode(&self, enc: &mut CommandEncoder) {
        enc.compute([self]);
    }
}

enum Product<'a> {
    Plain,
    Linear(Option<&'a GpuTensor>, bool),
    HiddenGradient(&'a GpuTensor),
    WeightStep(f32),
}

impl GpuTensor {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Reshape a dense tensor without copying or submitting work.
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        if self.gpu.bytes(shape)? != self.buffer.size() {
            return Err(Error::InvalidShape(
                "reshape changes GPU element count".into(),
            ));
        }
        Ok(Self {
            shape: shape.to_vec(),
            tokens: self.tokens,
            buffer: self.buffer.clone(),
            gpu: self.gpu.clone(),
        })
    }

    fn matrix(&self) -> Result<[usize; 2]> {
        self.shape
            .as_slice()
            .try_into()
            .map_err(|_| Error::InvalidShape("expected rank-2 GPU tensor".into()))
    }
}

/// Resident float64 GPU tensor. Uses the same storage as double-precision HH models.
pub type GpuTensor64 = GpuCableTensor64;

// Share a bounded fast path between readbacks and fences. The first phase
// probes for small jobs. Near the OS sleep threshold, space out the probes
// instead of changing the next call's budget based on unrelated long jobs.
fn poll_briefly(mut poll: impl FnMut() -> Result<bool>) -> Result<bool> {
    if poll()? {
        return Ok(true);
    }
    let start = std::time::Instant::now();
    let mut spins = 4;
    loop {
        for _ in 0..spins {
            std::hint::spin_loop();
        }
        if poll()? {
            return Ok(true);
        }
        match start.elapsed().as_micros() {
            0..64 => (),
            64..128 => spins = 16,
            _ => return Ok(false),
        }
    }
}

/// Queue completion point returned by [Gpu::fence]. Keeps the device alive
/// without holding its submission lock. This does not snapshot tensor values.
#[derive(Clone, Debug)]
pub struct GpuFence {
    gpu: Gpu,
    index: Option<wgpu::SubmissionIndex>,
    through: u64,
}

impl GpuFence {
    /// Test this completion point without flushing or waiting for work
    /// enqueued after it. Without a submission index, check the whole queue.
    pub fn is_ready(&self) -> Result<bool> {
        self.gpu.submitted_ready(self.index.as_ref(), self.through)
    }

    /// Wait for work captured by this fence. Repeated waits are allowed.
    pub fn wait(&self) -> Result<()> {
        self.gpu.wait_submitted(self.index.clone(), self.through)
    }
}
