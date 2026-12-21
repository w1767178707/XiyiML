//! Vulkan compute with F32 storage, opt-in F16 products, and F64 model execution on compatible GPUs.
//! Upload and download detach CPU autograd.
#![forbid(unsafe_code)]

mod accelerate;
pub use accelerate::GpuTrainingState;
pub use accelerate::{
    Accelerate, Accelerated, AcceleratedAdam, BilinearGrad, BoundInference, FusionReport,
};
pub use accelerate::{DataParallel, GpuEma, GpuFptt, GraphDirection, GraphFptt, GraphGradients};
pub use accelerate::{GpuOperator, GpuRegistry};
pub use accelerate::{GpuOttt, HhAdamSnapshot};
mod attention;
pub use attention::AttentionGrad;
mod decode;
pub use decode::GpuKvCache;
mod batched;
mod cable;
pub use cable::{
    GpuCableAdam64, GpuCableDirection, GpuCableGradients, GpuCablePass, GpuCableTensor64,
    GpuHhCable, GpuHhCable64, GpuHhLayer64, GpuHhTrainer,
};
mod commands;
mod regression;
mod storage;
pub use commands::BoundCompute;
use commands::{CommandEncoder, Program};
mod dynamics;
pub use dynamics::{GpuHhGradients, GpuHhPass, GpuStatefulNeuron, StatefulVjp};
const SCAN: &str = concat!(
    include_str!("spikes.wgsl"),
    "\n",
    include_str!("surrogate.wgsl")
);
mod embedding;
pub use embedding::GpuEmbedding;
mod events;
pub use events::{GpuPackedSpikes, GpuSpikeLinear, PackedLinearGrad};
mod few_spike;
pub use few_spike::GpuFewSpike;
mod mamba;
pub use mamba::{GpuMamba3, GpuMamba3PackedVjp, GpuMamba3State, GpuMamba3Vjp};
mod flow;
mod layout;
mod map;
mod matrix_layout;
mod padding;
mod patches;
mod pooling;
mod resample;
pub use pooling::GpuFractionalPool;
mod vision;
pub use map::Activation;
pub use vision::{Conv2dGrad, GpuConv2d};
pub use vision::{Conv2dGrad as ConvNdGrad, GpuConv2d as GpuConvNd};
mod mlp;
mod plasticity;
mod readback;
mod rows;
mod runner;
pub use plasticity::{GpuStdp, GpuStdpConfig, GpuStdpState};
pub use runner::{
    Device, GpuHhModelTrainer, InferenceStream, ModelAdam, ModelDirection, ModelHhAdamSnapshot,
    ModelRunner, PreparedBatch,
};
pub use xiyiml::autograd::ModelGradients;
mod recurrent;
mod slot_coding;
mod spikes;
mod srm;
mod temporal;
pub use mlp::{GpuAdam, GpuBatches, GpuLabels, GpuMlp, GpuSamples, Target};
pub use recurrent::{GpuPackedSequence, GpuRecurrent, RecurrentState, RecurrentVjp};
pub use spikes::{Dynamics, GpuNeuron, SpikeVjp};
pub use srm::{GpuSrm, GpuSrmGradState, GpuSrmState, SrmVjp};
pub use temporal::{GpuTemporal, TemporalVjp};

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
    mpsc,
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
    cable: [std::sync::OnceLock<[ComputePipeline; 2]>; 12],
    cable_parallel: [[std::sync::OnceLock<[ComputePipeline; 2]>; 24]; 3],
    cable_geometry: [std::sync::OnceLock<[ComputePipeline; 1]>; 3],
    cable_finite: [std::sync::OnceLock<[ComputePipeline; 1]>; 2],
    conv64: std::sync::OnceLock<[ComputePipeline; 7]>,
    pad64: std::sync::OnceLock<[ComputePipeline; 1]>,
    random64: std::sync::OnceLock<[ComputePipeline; 4]>,
    graph64: std::sync::OnceLock<[ComputePipeline; 6]>,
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
    rows: ComputePipeline,
    ordered_rows: ComputePipeline,
    batch_norm: [ComputePipeline; 3],
    batch_norm_hvp: std::sync::OnceLock<[ComputePipeline; 4]>,
    argmax: ComputePipeline,
    classify: ComputePipeline,
    layout: ComputePipeline,
    map: ComputePipeline,
    pointwise: [ComputePipeline; 2],
    fptt: ComputePipeline,
    ema: ComputePipeline,
    half_gemm: Option<ComputePipeline>,
    unscale: Option<ComputePipeline>,
    pad_axis: ComputePipeline,
    pad_plane: ComputePipeline,
    pad_plane_grad: ComputePipeline,
    resample: ComputePipeline,
    resample_plane: ComputePipeline,
    resize_double: ComputePipeline,
    conv_resize: ComputePipeline,
    filters: Mutex<resample::Filters>,
    flows: Mutex<Vec<flow::Compiled>>,
    choose: [ComputePipeline; 2],
    nonlinear: [ComputePipeline; 5],
    rrelu: [ComputePipeline; 3],
    mamba: [ComputePipeline; 2],
    mamba_scan: [ComputePipeline; 5],
    binary_vjp: ComputePipeline,
    gates: [ComputePipeline; 2],
    vision: [ComputePipeline; 19],
    pooling: [ComputePipeline; 7],
    patches: [ComputePipeline; 2],
    dropout: [ComputePipeline; 2],
    events: [ComputePipeline; 5],
    plasticity: [ComputePipeline; 4],
    spike_weight: ComputePipeline,
    temporal: [ComputePipeline; 2],
    standardized: [ComputePipeline; 2],
    population: [ComputePipeline; 2],
    coding: [ComputePipeline; 5],
    few_spike: ComputePipeline,
    embedding: [ComputePipeline; 5],
    recurrent: [[ComputePipeline; 2]; 2],
    spikes: [ComputePipeline; 3],
    bptt: [ComputePipeline; 3],
    bptt32: [ComputePipeline; 2],
    packed: ComputePipeline,
    dummy: Buffer,
    unit_seed: Buffer,
    staging: Mutex<Option<Buffer>>,
    uniforms: Mutex<std::collections::HashMap<Vec<u32>, Buffer>>,
    products: storage::OpCache,
    sdpa: storage::OpCache,
    padding: storage::OpCache,
}

#[derive(Debug, Default)]
struct Counters {
    upload: AtomicU64,
    download: AtomicU64,
    submit: AtomicU64,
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
pub struct Gpu(Arc<Context>);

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
    fn submit(&self, encoder: CommandEncoder) {
        self.0.queue.submit([encoder.finish()]);
        self.0.counters.submit.fetch_add(1, Ordering::Relaxed);
    }
    pub(crate) fn cached_program<'a, const N: usize>(
        &self,
        cache: &'a std::sync::OnceLock<[ComputePipeline; N]>,
        entries: [&str; N],
        constants: &[(&str, f64)],
        source: &'static str,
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
        let (encoder, value) = self.capture(run)?;
        self.submit(encoder);
        Ok(value)
    }
    fn capture<T>(&self, run: impl FnOnce() -> Result<T>) -> Result<(CommandEncoder, T)> {
        if SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid("cannot nest independent GPU captures"));
        }
        struct Guard;
        impl Drop for Guard {
            fn drop(&mut self) {
                SEGMENT.take();
            }
        }
        let encoder = CommandEncoder::new(self);
        SEGMENT.set(Some((self.clone(), encoder)));
        let _guard = Guard;
        let value = run()?;
        let (_, encoder) = SEGMENT.take().unwrap();
        Ok((encoder, value))
    }

    /// Prefer a discrete GPU. Software Vulkan adapters are never selected.
    pub fn new() -> Result<Self> {
        Self::matching("")
    }

    fn adapters() -> Result<Vec<wgpu::Adapter>> {
        use wgpu::DeviceType;
        if !wgpu::Instance::enabled_backend_features().contains(wgpu::Backends::VULKAN) {
            return Err(invalid("Vulkan unavailable on this platform"));
        }
        let instance = wgpu::Instance::default();
        let mut devices: Vec<_> =
            pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN))
                .into_iter()
                .filter(|a| {
                    matches!(
                        a.get_info().device_type,
                        DeviceType::DiscreteGpu | DeviceType::IntegratedGpu
                    )
                })
                .collect();
        devices.sort_by_key(|a| a.get_info().device_type != DeviceType::DiscreteGpu);
        Ok(devices)
    }

    /// List Vulkan hardware in selection order without compiling kernels.
    /// A listed driver can still fail device or pipeline initialization.
    pub fn available_devices() -> Result<Vec<String>> {
        Ok(Self::adapters()?
            .iter()
            .map(|a| a.get_info().name)
            .collect())
    }

    /// Initialize the first compatible Vulkan GPU matching a name substring.
    pub fn matching(name: &str) -> Result<Self> {
        let name = name.to_lowercase();
        let mut errors = Vec::new();
        for adapter in Self::adapters()? {
            let device = adapter.get_info().name;
            if !device.to_lowercase().contains(&name) {
                continue;
            }
            match Self::open(adapter) {
                Ok(gpu) => return Ok(gpu),
                Err(error) => errors.push(format!("{device} ({error})")),
            }
        }
        if errors.is_empty() {
            Err(invalid(format!("no matching Vulkan GPU ({name:?})")))
        } else {
            Err(backend(errors.join(", ")))
        }
    }

    fn open(adapter: wgpu::Adapter) -> Result<Self> {
        Self::open_with_features(
            adapter,
            wgpu::Features::SHADER_F16 | wgpu::Features::SHADER_F64,
        )
    }

    fn open_with_features(adapter: wgpu::Adapter, optional: wgpu::Features) -> Result<Self> {
        let mut descriptor = wgpu::DeviceDescriptor {
            required_features: adapter.features() & optional,
            ..Default::default()
        };
        let available = adapter.limits().max_compute_workgroup_storage_size;
        let wide = available >= 24 * 1024;
        if wide {
            descriptor
                .required_limits
                .max_compute_workgroup_storage_size = if available >= 32 * 1024 {
                32 * 1024
            } else {
                24 * 1024
            };
        }
        let (device, queue) =
            pollster::block_on(adapter.request_device(&descriptor)).map_err(backend)?;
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
        let gpu = Self(Arc::new(Context {
            counters: Counters::default(),
            ema: compile(include_str!("accelerate/ema.wgsl"), "update", &[]),
            half_gemm: fp16.then(|| compile(include_str!("accelerate/amp.wgsl"), "half_gemm", &[])),
            unscale: fp16.then(|| compile(include_str!("accelerate/unscale.wgsl"), "unscale", &[])),
            cable: Default::default(),
            cable_parallel: Default::default(),
            cable_geometry: Default::default(),
            cable_finite: Default::default(),
            graph64: Default::default(),
            random64: Default::default(),
            conv64: Default::default(),
            pad64: Default::default(),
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
            rows: compile(include_str!("rows.wgsl"), "rows", &[]),
            ordered_rows: compile(include_str!("rows.wgsl"), "ordered_rows", &[]),
            batch_norm_hvp: std::sync::OnceLock::new(),
            batch_norm: ["advance", "batch_forward", "batch_reverse"]
                .map(|entry| compile(include_str!("accelerate/batch_norm.wgsl"), entry, &[])),
            argmax: compile(include_str!("argmax.wgsl"), "argmax", &[]),
            classify: compile(include_str!("argmax.wgsl"), "classify", &[]),
            layout: compile(include_str!("layout.wgsl"), "layout_transform", &[]),
            map: compile(include_str!("map.wgsl"), "map_values", &[]),
            pointwise: ["pointwise", "branches"]
                .map(|entry| compile(include_str!("map.wgsl"), entry, &[])),
            fptt: compile(include_str!("accelerate/fptt.wgsl"), "update", &[]),
            pad_axis: compile(
                concat!("alias PadReal=f32;\n", include_str!("padding.wgsl")),
                "pad_axis",
                &[],
            ),
            pad_plane: compile(include_str!("padding_plane.wgsl"), "pad_plane", &[]),
            pad_plane_grad: compile(include_str!("padding_plane.wgsl"), "pad_plane_grad", &[]),
            resample: compile(include_str!("resample.wgsl"), "resample", &[]),
            resample_plane: compile(include_str!("resample_plane.wgsl"), "resample_plane", &[]),
            resize_double: compile(include_str!("resize_double.wgsl"), "resize_double", &[]),
            conv_resize: compile(include_str!("conv_resize.wgsl"), "conv_resize", &[]),
            filters: Mutex::default(),
            population: ["encode", "derive"]
                .map(|k| compile(include_str!("population.wgsl"), k, &[])),
            flows: Mutex::default(),
            choose: ["choose", "route"].map(|k| compile(include_str!("select.wgsl"), k, &[])),
            nonlinear: ["glu", "prelu", "prelu_grad", "local_norm", "local_grad"]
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
                "max_pool2_dx",
                "conv_volume",
                "conv_volume_dx",
                "conv_volume_dw",
                "conv_point",
                "conv_point4",
                "conv_point4_dx",
                "conv_depth3",
                "conv_depth3_dx",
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
            patches: ["unfold", "fold"]
                .map(|entry| compile(include_str!("patches.wgsl"), entry, &[])),
            pooling: [
                "forward",
                "backward",
                "max_partition_dx",
                "fractional_samples",
                "fractional_forward",
                "fractional_backward",
                "max_jvp",
            ]
            .map(|entry| {
                compile(
                    concat!(
                        include_str!("splitmix.wgsl"),
                        "\n",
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
            events: [
                "accumulate",
                "as_float",
                "unpack_spikes",
                "spike_linear",
                "packed_weight_grad",
            ]
            .map(|entry| compile(include_str!("events.wgsl"), entry, &[])),
            spike_weight: compile(include_str!("spikes_weight.wgsl"), "spike_weight", &[]),
            embedding: ["lookup", "build_index", "clip", "summary", "gradient"]
                .map(|entry| compile(include_str!("embedding.wgsl"), entry, &[])),
            recurrent: [0., 1.].map(|packed| {
                ["scan", "bptt"].map(|entry| {
                    compile(include_str!("recurrent.wgsl"), entry, &[("PACKED", packed)])
                })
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
            bptt: scan("bptt"),
            bptt32: [0., 1.].map(|mode| compile(SCAN, "bptt32", &[("fixed_mode", mode)])),
            packed: compile(SCAN, "packed", &[]),
            staging: Mutex::new(None),
            uniforms: Mutex::default(),
            products: storage::OpCache::default(),
            sdpa: storage::OpCache::default(),
            padding: storage::OpCache::default(),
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
        }));
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(backend(error));
        }
        Ok(gpu)
    }

    pub fn name(&self) -> &str {
        &self.0.name
    }

    /// Wait for completion, including previously submitted training updates.
    pub fn synchronize(&self) -> Result<()> {
        self.0.counters.wait.fetch_add(1, Ordering::Relaxed);
        // Short submissions may complete before the OS wakes a blocking waiter.
        let start = std::time::Instant::now();
        while start.elapsed().as_micros() < 50 {
            if matches!(
                self.0.device.poll(wgpu::PollType::Poll).map_err(backend)?,
                wgpu::PollStatus::QueueEmpty
            ) {
                return Ok(());
            }
            std::hint::spin_loop();
        }
        self.0
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(backend)?;
        Ok(())
    }

    fn check(&self, tensor: &GpuTensor) -> Result<()> {
        if !Arc::ptr_eq(&self.0, &tensor.gpu.0) {
            return Err(invalid("tensor is on a different GPU context"));
        }
        Ok(())
    }

    fn bytes(&self, shape: &[usize]) -> Result<u64> {
        shape
            .iter()
            .try_fold(4u64, |bytes, &n| bytes.checked_mul(n as u64))
            .filter(|&n| n > 0 && n <= self.0.limit && n / 4 <= u32::MAX as u64)
            .ok_or_else(|| Error::InvalidShape(format!("empty or oversized GPU tensor {shape:?}")))
    }

    fn allocate(&self, shape: &[usize]) -> Result<GpuTensor> {
        let buffer = self.0.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: self.bytes(shape)?,
            usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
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
        let mut encoder = CommandEncoder::new(self);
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
        if mode != 2 && lr == 0. && self.autocast_product() {
            let pipeline = self
                .0
                .half_gemm
                .as_ref()
                .ok_or_else(|| invalid("GPU lacks SHADER_F16"))?;
            return self.prepare(
                pipeline,
                &[m, n, k, extra.is_some() as u32, relu as u32, mode as u32],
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

    fn run(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(self.grid[0], self.grid[1], 1);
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
