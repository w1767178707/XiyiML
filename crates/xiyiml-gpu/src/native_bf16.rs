//! Opt-in BF16 network training in an explicitly supplied CUDA worker.
//! The worker owns its CUDA context. Its tensors do not alias Vulkan or CPU
//! storage. See `docs/native-bf16.md` for setup, synchronization and precision.
mod graph;
mod resume;
use crate::invalid;
use graph::{Binding, Program};
use std::{
    io::{self, Read, Write},
    path::Path,
    process::{Child, ChildStdout, Command, Stdio},
};
use xiyiml::{DType, Result, Tensor, nn};

/// A detached snapshot of a bias-free Linear and mean squared error pass.
/// The three tensors have BF16 storage, and the loss is accumulated in F32.
#[derive(Debug)]
pub struct NativeBf16Gradients {
    pub loss: f32,
    pub output: Tensor,
    pub input_gradient: Tensor,
    pub weight_gradient: Tensor,
}

/// Activation fused into a BF16 projection. The derivative is evaluated at
/// the stored (BF16) output. ReLU uses a zero derivative at zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum NativeBf16Activation {
    #[default]
    Identity = 0,
    Relu = 1,
    Tanh = 2,
    Sigmoid = 3,
}

/// Execution path selected at bind time for a native BF16 projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeBf16Kernel {
    /// BF16 matrix tiles on CUDA Tensor Cores with F32 accumulation.
    TensorCore,
    /// Group-local convolution with F32 accumulation, no column workspace.
    DirectConv2d,
}

/// A dense layer specification, or a parameter snapshot in graph order.
#[derive(Clone, Debug)]
pub struct NativeBf16Layer {
    /// Shape [outputs, inputs] or [out, in/groups, kh, kw] for a Conv2d snapshot.
    pub weight: Tensor,
    /// Optional shape `[outputs]`.
    pub bias: Option<Tensor>,
    pub activation: NativeBf16Activation,
    /// Optimizer update mask, independent of the detached snapshot tensor flags.
    pub train_weight: bool,
    pub train_bias: bool,
}

impl NativeBf16Layer {
    /// Explicit parameters are trainable by default, including detached inputs.
    pub fn new(weight: Tensor, bias: Option<Tensor>) -> Self {
        Self {
            train_weight: true,
            train_bias: bias.is_some(),
            weight,
            bias,
            activation: NativeBf16Activation::Identity,
        }
    }

    pub fn with_activation(mut self, activation: NativeBf16Activation) -> Self {
        self.activation = activation;
        self
    }
}

/// Detached snapshots of the current batch's MSE pass. Each entry in
/// `parameter_gradients` stores dWeight and optional dBias for that layer. Reused parameters share a single accumulated gradient.
#[derive(Debug)]
pub struct NativeBf16ModelGradients {
    pub loss: f32,
    pub output: Tensor,
    pub input_gradient: Tensor,
    pub parameter_gradients: Vec<NativeBf16Layer>,
}

#[derive(Debug)]
struct Layout {
    // Per weight/bias: zero for a new parameter, otherwise first layer + 1.
    owners: [u32; 2],
    weight: [usize; 2],
    original: Vec<usize>,
    bias: bool,
    activation: NativeBf16Activation,
    train_weight: bool,
    train_bias: bool,
}

impl Layout {
    fn checked(layer: &NativeBf16Layer, graph: bool) -> Result<Self> {
        let original = layer.weight.shape();
        let (n, k) = match original[..] {
            [n, k] => (n, k),
            [n, c, h, w] if graph => (
                n,
                c.checked_mul(h)
                    .and_then(|a| a.checked_mul(w))
                    .ok_or_else(|| invalid("oversized convolution kernel"))?,
            ),
            _ => return Err(invalid("expected weight [outputs, inputs]")),
        };
        check_size(n, k)?;
        if layer.bias.as_ref().is_some_and(|bias| bias.shape() != [n]) {
            return Err(invalid("native BF16 bias must have shape [outputs]"));
        }
        Ok(Self {
            owners: [0; 2],
            weight: [n, k],
            original,
            bias: layer.bias.is_some(),
            activation: layer.activation,
            train_weight: layer.train_weight,
            train_bias: layer.train_bias && layer.bias.is_some(),
        })
    }
}

/// Resident optimizers use F32 state and BF16 parameters. The step size is
/// supplied to `step` or `train_steps`, independently of optimizer history.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum NativeBf16Optimizer {
    #[default]
    Sgd,
    Momentum {
        momentum: f32,
    },
    Adam {
        beta1: f32,
        beta2: f32,
        epsilon: f32,
    },
    AdamW {
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        weight_decay: f32,
    },
}

impl NativeBf16Optimizer {
    pub fn adam() -> Self {
        Self::Adam {
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
        }
    }
    pub fn adamw(weight_decay: f32) -> Self {
        Self::AdamW {
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay,
        }
    }

    fn settings(self) -> Result<(u32, [f32; 4])> {
        let (kind, a, b, eps, decay) = match self {
            Self::Sgd => (0, 0., 0., 1., 0.),
            Self::Momentum { momentum } => (1, momentum, 0., 1., 0.),
            Self::Adam {
                beta1,
                beta2,
                epsilon,
            } => (2, beta1, beta2, epsilon, 0.),
            Self::AdamW {
                beta1,
                beta2,
                epsilon,
                weight_decay,
            } => (3, beta1, beta2, epsilon, weight_decay),
        };
        if !(0.0..1.).contains(&a)
            || !(0.0..1.).contains(&b)
            || !(eps > 0. && eps.is_finite() && decay >= 0. && decay.is_finite())
        {
            return Err(invalid(
                "native BF16 optimizer needs finite betas/momentum in [0,1), epsilon > 0, weight decay >= 0",
            ));
        }
        Ok((kind, [a, b, eps, decay]))
    }
}

/// Resident CUDA model with a replaceable batch and independent BF16
/// parameters. Module imports preserve requires_grad for each parameter at
/// construction time. No CPU weights are mutated.
#[derive(Debug)]
pub struct NativeBf16Model {
    worker: Worker,
    device_name: String,
    layout: Vec<Layout>,
    program: Program,
    batch: Option<Binding>,
    optimizer: NativeBf16Optimizer,
    steps: u64,
}

impl NativeBf16Model {
    /// Import a Sequential or a custom Module exposing a supported forward graph.
    pub fn new<M: nn::Module + 'static>(executable: impl AsRef<Path>, model: &M) -> Result<Self> {
        Self::on_device(executable, 0, model)
    }

    /// Select a device in the worker's CUDA_VISIBLE_DEVICES ordering.
    pub fn on_device<M: nn::Module + 'static>(
        executable: impl AsRef<Path>,
        ordinal: usize,
        model: &M,
    ) -> Result<Self> {
        let mut layers = Vec::new();
        let mut program = Program::default();
        let output = program.module(model, model, &mut layers, 0)?;
        Self::import(executable.as_ref(), ordinal, layers, program, output)
    }

    /// Compile a single-input graph directly, without a wrapper module.
    pub fn from_graph(executable: impl AsRef<Path>, graph: &nn::ForwardGraph<'_>) -> Result<Self> {
        let mut layers = Vec::new();
        let mut program = Program::default();
        let output = program.graph(graph, &mut layers, 0)?;
        Self::import(executable.as_ref(), 0, layers, program, output)
    }

    fn import(
        path: &Path,
        ordinal: usize,
        mut layers: Vec<NativeBf16Layer>,
        mut program: Program,
        output: usize,
    ) -> Result<Self> {
        program.finish(&mut layers, output)?;
        for layer in &mut layers {
            layer.train_weight = layer.weight.requires_grad();
            layer.train_bias = layer.bias.as_ref().is_some_and(Tensor::requires_grad);
        }
        Self::launch(path, ordinal, &layers, program)
    }

    /// Train an explicit dense chain or restore a previous snapshot.
    pub fn from_layers(executable: impl AsRef<Path>, layers: &[NativeBf16Layer]) -> Result<Self> {
        Self::from_layers_on_device(executable, 0, layers)
    }

    pub fn from_layers_on_device(
        executable: impl AsRef<Path>,
        ordinal: usize,
        layers: &[NativeBf16Layer],
    ) -> Result<Self> {
        Self::launch(executable.as_ref(), ordinal, layers, Program::default())
    }

    fn launch(
        executable: &Path,
        ordinal: usize,
        layers: &[NativeBf16Layer],
        program: Program,
    ) -> Result<Self> {
        if cfg!(target_endian = "big") || ordinal > i32::MAX as usize {
            return Err(invalid(
                "native BF16 requires a little-endian host and a valid CUDA ordinal",
            ));
        }
        if layers.is_empty() {
            return Err(invalid("native BF16 needs at least one Linear"));
        }
        let mut layout = layers
            .iter()
            .map(|l| Layout::checked(l, program.extended()))
            .collect::<Result<Vec<_>>>()?;
        if !program.extended() && layout.windows(2).any(|l| l[0].weight[0] != l[1].weight[1]) {
            return Err(invalid("incompatible native BF16 Linear feature counts"));
        }
        let mut seen = std::collections::HashMap::new();
        let mut needs_v5 = program.grouped();
        for (index, (layer, spec)) in layers.iter().zip(&mut layout).enumerate() {
            let owner =
                u32::try_from(index + 1).map_err(|_| invalid("too many native BF16 layers"))?;
            for (slot, tensor) in std::iter::once(&layer.weight)
                .chain(layer.bias.iter())
                .enumerate()
            {
                let train = [spec.train_weight, spec.train_bias][slot];
                let identity = (tensor.id(), slot, train);
                let (first, original) =
                    *seen.entry(tensor.storage_id()).or_insert((owner, identity));
                if original != identity {
                    return Err(invalid(
                        "shared BF16 parameters require the same tensor, role and training mask",
                    ));
                }
                if first != owner {
                    spec.owners[slot] = first;
                    needs_v5 = true;
                }
            }
        }
        // Keep at most one packed layer on the host while uploading a model.
        let mut session = None;
        for (layer, spec) in layers.iter().zip(&layout) {
            let [n, k] = spec.weight;
            let w = if spec.owners[0] == 0 {
                packed(&layer.weight)?
            } else {
                vec![]
            };
            let b = layer
                .bias
                .as_ref()
                .filter(|_| spec.owners[1] == 0)
                .map(packed)
                .transpose()?
                .unwrap_or_default();
            // Low bit indicates bias. Bits 1-2 encode the activation, and
            // bits 3 and 4 suppress updates to the weight and bias respectively.
            let flags = u32::from(spec.bias)
                | ((spec.activation as u32) << 1)
                | (u32::from(!spec.train_weight) << 3)
                | (u32::from(spec.bias && !spec.train_bias) << 4);
            if session.is_none() {
                session = Some(Worker::start(
                    executable,
                    ordinal,
                    if needs_v5 {
                        5
                    } else if program.extended() {
                        4
                    } else if layers.len() > 1 || flags != 0 {
                        3
                    } else {
                        1
                    },
                )?);
            }
            let (worker, _) = session.as_mut().expect("worker started");
            let tied = spec.owners != [0; 2];
            let refs = if tied {
                bytemuck::cast_slice(&spec.owners)
            } else {
                &[]
            };
            worker.request(
                [if tied { 10 } else { 1 } | (flags << 8), n as u32, k as u32],
                &[refs, &w, &b],
                |_| Ok(()),
            )?;
        }
        let (worker, device_name) = session.expect("nonempty model");
        Ok(Self {
            worker,
            device_name,
            layout,
            batch: None,
            program,
            optimizer: NativeBf16Optimizer::default(),
            steps: 0,
        })
    }

    /// Name of the worker's actual CUDA device.
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Select an optimizer and reset its moments and step counter. Changing
    /// the learning rate alone never requires this call.
    pub fn set_optimizer(&mut self, optimizer: NativeBf16Optimizer) -> Result<()> {
        let (kind, settings) = optimizer.settings()?;
        self.worker.require_version(4)?;
        self.worker
            .request([8, kind, 0], &[bytemuck::cast_slice(&settings)], |_| Ok(()))?;
        self.optimizer = optimizer;
        self.steps = 0;
        Ok(())
    }
    pub fn optimizer(&self) -> NativeBf16Optimizer {
        self.optimizer
    }
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Validate a proposed batch shape and infer the expected target shape.
    pub fn output_shape(&self, input: &[usize]) -> Result<Vec<usize>> {
        Ok(self.program.shape(input, &self.layout)?.output.dims)
    }

    /// Upload a batch without resetting weights or optimizer state. Conv2d
    /// uses NCHW externally. Linear applies to the final dimension.
    pub fn bind(&mut self, input: &Tensor, target: &Tensor) -> Result<()> {
        let binding = self.program.shape(&input.shape(), &self.layout)?;
        if target.shape() != binding.output.dims {
            return Err(invalid(format!(
                "native BF16 target must have shape {:?}",
                binding.output.dims
            )));
        }
        let x = binding.input.pack(input)?;
        let y = binding.output.pack(target)?;
        let header = if binding.metadata.is_empty() {
            [2, binding.input.rows as u32, 0]
        } else {
            [
                7,
                u32::try_from(binding.metadata.len())
                    .map_err(|_| invalid("native BF16 graph too large"))?,
                0,
            ]
        };
        self.worker.request(
            header,
            &[bytemuck::cast_slice(&binding.metadata), &x, &y],
            |_| Ok(()),
        )?;
        self.batch = Some(binding);
        Ok(())
    }

    /// Query the worker's actual kernel choices for the bound shape, in
    /// snapshot order. The query does not run the model or download weights.
    pub fn layer_kernels(&mut self) -> Result<Vec<NativeBf16Kernel>> {
        self.batch.as_ref().ok_or_else(unbound)?;
        self.worker.require_version(6)?;
        self.worker.request([13, 0, 0], &[], |r| {
            self.layout
                .iter()
                .map(|_| match word(r)? {
                    0 => Ok(NativeBf16Kernel::TensorCore),
                    1 => Ok(NativeBf16Kernel::DirectConv2d),
                    _ => Err(io::ErrorKind::InvalidData.into()),
                })
                .collect()
        })
    }

    /// Compute the current batch's predictions and download them.
    pub fn forward(&mut self) -> Result<Tensor> {
        let batch = self.batch.as_ref().ok_or_else(unbound)?;
        self.worker
            .request([6, 0, 0], &[], |r| batch.output.read(r))
    }

    /// Evaluate the current MSE and all derivatives, including sensitivities
    /// for frozen parameters. Only training applies the layer update masks.
    pub fn gradients(&mut self) -> Result<NativeBf16ModelGradients> {
        let batch = self.batch.as_ref().ok_or_else(unbound)?;
        self.worker.request([4, 0, 0], &[], |r| {
            Ok(NativeBf16ModelGradients {
                loss: read_loss(r)?,
                output: batch.output.read(r)?,
                input_gradient: batch.input.read(r)?,
                parameter_gradients: read_layers(r, &self.layout)?,
            })
        })
    }

    /// Download parameters in graph order. Use [Self::load_parameters] on the
    /// same architecture. Dense chains may also use [Self::from_layers].
    /// Optimizer history is not part of a parameter snapshot.
    pub fn snapshot(&mut self) -> Result<Vec<NativeBf16Layer>> {
        self.worker
            .request([5, 0, 0], &[], |r| read_layers(r, &self.layout))
    }

    /// Copy weights and biases into the current model and reset optimizer
    /// history. The graph, trainable flags and bound batch do not change.
    pub fn load_parameters(&mut self, layers: &[NativeBf16Layer]) -> Result<()> {
        self.worker.require_version(4)?;
        if layers.len() != self.layout.len() {
            return Err(invalid("native BF16 parameter count mismatch"));
        }
        let mut data = Vec::new();
        for (layer, spec) in layers.iter().zip(&self.layout) {
            if layer.weight.shape() != spec.original
                || layer.bias.is_some() != spec.bias
                || layer
                    .bias
                    .as_ref()
                    .is_some_and(|b| b.shape() != [spec.weight[0]])
            {
                return Err(invalid("native BF16 parameter shape mismatch"));
            }
            for (slot, tensor) in std::iter::once(&layer.weight)
                .chain(layer.bias.iter())
                .enumerate()
            {
                let owner = spec.owners[slot];
                if owner == 0 {
                    data.push(packed(tensor)?);
                } else {
                    let first = &layers[owner as usize - 1];
                    let other = if slot == 0 {
                        &first.weight
                    } else {
                        first.bias.as_ref().expect("checked owner bias")
                    };
                    if tensor.id() != other.id() && packed(tensor)? != packed(other)? {
                        return Err(invalid("conflicting values for shared BF16 parameter"));
                    }
                }
            }
        }
        let refs = data.iter().map(Vec::as_slice).collect::<Vec<_>>();
        self.worker.request([9, 0, 0], &refs, |_| Ok(()))?;
        self.steps = 0;
        Ok(())
    }

    /// Bind a new batch and run one MSE update. Invalid arguments
    /// leave the previous batch bound. For repeated steps use [Self::train_steps].
    pub fn train_batch(
        &mut self,
        input: &Tensor,
        target: &Tensor,
        learning_rate: f32,
    ) -> Result<f32> {
        validate_step(1, learning_rate)?;
        self.bind(input, target)?;
        self.step(learning_rate)
    }

    /// Run one mean squared error step on the current batch.
    pub fn step(&mut self, learning_rate: f32) -> Result<f32> {
        self.train_steps(1, learning_rate)
    }

    /// Repeat training on the resident batch with one worker round trip. Returns
    /// the loss just before the last update. A non-finite result rolls back
    /// the whole call. An I/O or CUDA failure instead invalidates the session.
    pub fn train_steps(&mut self, steps: u32, learning_rate: f32) -> Result<f32> {
        self.batch.as_ref().ok_or_else(unbound)?;
        validate_step(steps, learning_rate)?;
        let next = self
            .steps
            .checked_add(u64::from(steps))
            .ok_or_else(|| invalid("native BF16 step count overflow"))?;
        let loss = self
            .worker
            .request([3, steps, learning_rate.to_bits()], &[], read_loss)?;
        self.steps = next;
        Ok(loss)
    }
}

fn validate_step(steps: u32, learning_rate: f32) -> Result<()> {
    if steps == 0 || !learning_rate.is_finite() || learning_rate <= 0. {
        return Err(invalid(
            "expected positive steps and a finite positive learning rate",
        ));
    }
    Ok(())
}

/// Compatibility API for one bias-free matrix and mean squared error.
#[derive(Debug)]
pub struct NativeBf16Linear(NativeBf16Model);

impl NativeBf16Linear {
    pub fn new(executable: impl AsRef<Path>, weight: &Tensor) -> Result<Self> {
        Self::on_device(executable, 0, weight)
    }

    pub fn on_device(
        executable: impl AsRef<Path>,
        ordinal: usize,
        weight: &Tensor,
    ) -> Result<Self> {
        NativeBf16Model::from_layers_on_device(
            executable,
            ordinal,
            &[NativeBf16Layer::new(weight.clone(), None)],
        )
        .map(Self)
    }

    pub fn device_name(&self) -> &str {
        self.0.device_name()
    }
    pub fn bind(&mut self, input: &Tensor, target: &Tensor) -> Result<()> {
        self.0.bind(input, target)
    }
    pub fn forward(&mut self) -> Result<Tensor> {
        self.0.forward()
    }
    pub fn step(&mut self, learning_rate: f32) -> Result<f32> {
        self.0.step(learning_rate)
    }
    /// Returns the loss before the final update, as in [NativeBf16Model::train_steps].
    pub fn train_steps(&mut self, steps: u32, learning_rate: f32) -> Result<f32> {
        self.0.train_steps(steps, learning_rate)
    }

    pub fn gradients(&mut self) -> Result<NativeBf16Gradients> {
        let mut pass = self.0.gradients()?;
        Ok(NativeBf16Gradients {
            loss: pass.loss,
            output: pass.output,
            input_gradient: pass.input_gradient,
            weight_gradient: pass.parameter_gradients.remove(0).weight,
        })
    }

    pub fn weight(&mut self) -> Result<Tensor> {
        Ok(self.0.snapshot()?.remove(0).weight)
    }
}

fn read_layers(r: &mut ChildStdout, layout: &[Layout]) -> io::Result<Vec<NativeBf16Layer>> {
    let mut layers: Vec<NativeBf16Layer> = Vec::with_capacity(layout.len());
    for l in layout {
        let weight = match l.owners[0] {
            0 => read_tensor(r, &l.original)?,
            i => layers[i as usize - 1].weight.clone(),
        };
        let bias = match l.owners[1] {
            0 => l.bias.then(|| read_tensor(r, &[l.weight[0]])).transpose()?,
            i => layers[i as usize - 1].bias.clone(),
        };
        layers.push(NativeBf16Layer {
            weight,
            bias,
            activation: l.activation,
            train_weight: l.train_weight,
            train_bias: l.train_bias,
        });
    }
    Ok(layers)
}

fn read_tensor(r: &mut ChildStdout, shape: &[usize]) -> io::Result<Tensor> {
    Tensor::from_bf16_bits(read_values(r, shape)?, shape.to_vec())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
}

fn unbound() -> xiyiml::Error {
    invalid("call bind(input, target) before native BF16 evaluation or training")
}

fn check_size(a: usize, b: usize) -> Result<()> {
    let padded = |n: usize| n.checked_next_multiple_of(16);
    if a == 0
        || b == 0
        || padded(a)
            .and_then(|m| m.checked_mul(padded(b)?))
            .is_none_or(|n| n > i32::MAX as usize || n > isize::MAX as usize / 2)
    {
        return Err(invalid("empty or oversized native BF16 matrix"));
    }
    Ok(())
}

fn packed(x: &Tensor) -> Result<Vec<u16>> {
    let bits = match x.dtype() {
        DType::F32 => x.to_dtype(DType::BF16)?.data_bf16_bits()?,
        DType::BF16 => x.data_bf16_bits()?,
        _ => return Err(invalid("native BF16 accepts only F32 or BF16 tensors")),
    };
    if bits.iter().any(|&v| v & 0x7f80 == 0x7f80) {
        return Err(invalid("native BF16 requires finite values after rounding"));
    }
    Ok(bits)
}

#[derive(Debug)]
struct Worker(Child, u8);

fn transport(e: io::Error) -> xiyiml::Error {
    invalid(format!("native BF16 worker: {e}"))
}

impl Worker {
    fn start(path: &Path, ordinal: usize, minimum: u8) -> Result<(Self, String)> {
        let program = path.canonicalize().map_err(transport)?;
        if !program.is_file() {
            return Err(invalid("provide the native BF16 worker executable"));
        }
        let mut worker = Self(
            Command::new(program)
                .arg(ordinal.to_string())
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .map_err(transport)?,
            0,
        );
        let out = worker.0.stdout.as_mut().expect("piped stdout");
        let mut magic = [0; 4];
        out.read_exact(&mut magic).map_err(transport)?;
        worker.1 = match &magic {
            b"XBF1" => 1,
            b"XBF3" => 3,
            b"XBF4" => 4,
            b"XBF5" => 5,
            b"XBF6" => 6,
            _ => 0,
        };
        if worker.1 < minimum {
            return Err(invalid(
                "incompatible native BF16 worker, rebuild it with tools/build_native_bf16.py",
            ));
        }
        let name = response(out, read_string).map_err(transport)??;
        Ok((worker, name))
    }

    fn require_version(&self, version: u8) -> Result<()> {
        if self.1 < version {
            return Err(invalid(
                "rebuild native BF16 worker with tools/build_native_bf16.py for this operation",
            ));
        }
        Ok(())
    }

    fn request<T>(
        &mut self,
        header: [u32; 3],
        data: &[&[u16]],
        read: impl FnOnce(&mut ChildStdout) -> io::Result<T>,
    ) -> Result<T> {
        let transfer = || {
            let stream = self.0.stdin.as_mut().ok_or(io::ErrorKind::BrokenPipe)?;
            stream.write_all(bytemuck::cast_slice(&header))?;
            for block in data {
                stream.write_all(bytemuck::cast_slice(block))?;
            }
            stream.flush()?;
            response(self.0.stdout.as_mut().expect("piped stdout"), read)
        };
        match transfer() {
            Ok(result) => result,
            Err(e) => {
                self.0.stdin.take();
                let _ = self.0.kill();
                Err(transport(e))
            }
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.0.stdin.take();
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn response<T>(
    s: &mut ChildStdout,
    read: impl FnOnce(&mut ChildStdout) -> io::Result<T>,
) -> io::Result<Result<T>> {
    match word(s)? {
        0 => Ok(Ok(read(s)?)),
        1 => Ok(Err(invalid(format!("native BF16: {}", read_string(s)?)))),
        2 => Err(io::Error::other(read_string(s)?)),
        _ => Err(io::ErrorKind::InvalidData.into()),
    }
}

fn word(s: &mut ChildStdout) -> io::Result<u32> {
    let mut b = [0; 4];
    s.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_loss(s: &mut ChildStdout) -> io::Result<f32> {
    let loss = f32::from_bits(word(s)?);
    if !loss.is_finite() || loss < 0. {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(loss)
}

fn read_string(s: &mut ChildStdout) -> io::Result<String> {
    let n = word(s)?;
    if n > 1024 {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut text = vec![0; n as usize];
    s.read_exact(&mut text)?;
    String::from_utf8(text).map_err(|_| io::ErrorKind::InvalidData.into())
}

fn read_values(s: &mut ChildStdout, shape: &[usize]) -> io::Result<Vec<u16>> {
    let mut data = vec![0; shape.iter().product()];
    s.read_exact(bytemuck::cast_slice_mut(&mut data))?;
    if data.iter().any(|&v| v & 0x7f80 == 0x7f80) {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(data)
}
