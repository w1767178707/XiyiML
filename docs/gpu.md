# 可选 GPU 加速 · Optional GPU acceleration

本版本的多输入输出、自定义损失、循环状态、EMA、混合精度和多卡用法见[训练能力与边界](framework-readiness.md)。脉冲模型见[整图验证清单](snn-gpu-graphs.md)。

按任务查阅[同一套代码切换 CPU 与 GPU](portable-training.md)、[混合精度图训练](gpu-precision.md)、[分组优化器与调度](gpu-optimizers.md)、[保存和恢复训练](gpu-resume.md)、[分布式训练与内存管理](distributed-training.md)、[模型交换](graph-exchange.md)和[增量解码](gpu-decode.md)。

## 从源码运行 · Run from source

v0.1.7-alpha 完整源码中的 `crates/xiyiml-gpu` 是一个可选扩展，使用 Rust、wgpu 和 WGSL 计算着色器。需要带 Vulkan 计算支持的硬件和驱动。CPU 工程仍可独立编译。首次构建扩展时 Cargo 会下载依赖，无需 CUDA Toolkit 或 Python。当前 crates.io 的 CPU 包不含此扩展。

The v0.1.7-alpha source archive contains a separate `crates/xiyiml-gpu` extension using Rust, wgpu and WGSL compute shaders. It needs a hardware Vulkan device and driver. Cargo downloads dependencies on the first GPU build. CPU builds stay independent. The CPU crate on crates.io omits this extension. Neither CUDA Toolkit nor Python is required.

在仓库根目录执行以下命令。第二条命令训练随包的 SEMEION 数据，保存权重后用 CPU 重载并核对预测。输出路径必须尚不存在。

Run from the repository root. The second command trains on the bundled SEMEION digits and checks predictions after a CPU reload. Choose an unused output path.

```sh
cargo test --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --tests -- --include-ignored --nocapture --test-threads=1
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example digits -- digits-gpu.safetensors
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example attention
```

## 同一模型选择 CPU 或 GPU · Choose a device for the same model

[运行示例](../crates/xiyiml-gpu/examples/placement.rs)默认使用 CPU。第二条命令切到 Vulkan。两次运行用相同初始权重、输入和训练循环。

[Run the example](../crates/xiyiml-gpu/examples/placement.rs) on CPU by default or select Vulkan with the second command. Both runs use identical initial weights, inputs and training loops.

```sh
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example placement
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example placement -- --gpu
```

```rust
use xiyiml_gpu::{Accelerate, Device};

let mut runner = model.on(device)?; // Device::Cpu or Device::Gpu(&gpu)
let loss = runner.train_batch(&x, &labels, 0.01)?;
let classes = runner.predict_classes(&x)?;
runner.save_weights("classifier.safetensors")?;
```

普通模块使用 `model.on(device)?`，借用层的自定义图使用 `device.bind_graph(&graph)?`。两端接受 CPU 张量，分类训练使用平均交叉熵和 SGD。GPU 需要 F32，遇到不支持的层会报错。保存前会同步参数，继续用原 CPU 模型前请调用 `runner.sync_to_cpu()?`。大批量循环可通过 `runner.accelerated()` 访问常驻显存的训练和重放接口。仅使用 CPU 时，原有的 `xiyiml` 库无需引入 GPU 依赖。

Use `model.on(device)?` for modules and `device.bind_graph(&graph)?` for graphs borrowing layers. Both accept host tensors. Classification uses mean cross entropy and SGD. The GPU requires F32 and rejects unsupported layers. Saving synchronizes the parameters. Call `runner.sync_to_cpu()?` before reusing the source CPU model. For frequent batches, use `runner.accelerated()` to access resident training and replay. The CPU-only crate remains independent.

### 多步训练和连续推理 · Repeated training and inference

```rust
let batch = runner.prepare_classes(&x, &labels)?;
let losses = runner.train_prepared(&batch, 0.01, 8)?;
let mut stream = runner.bind_inference(&x)?;
let outputs = stream.predict_many(&[x.clone(), next_x])?;
let last_classes = stream.predict_classes()?;
```

`prepare_classes` 和 `prepare_mse(&x, &targets)` 在选定设备上保存输入与目标的独立副本。`train_prepared` 在同一批数据上更新指定次数，按顺序返回各步更新前的损失。新样本要重新准备。单步回归用 `train_mse_batch`。直接训练接口的 MSE 目标须与输出形状相同。分类目标按类别轴之外的维度展开。

`prepare_classes` and `prepare_mse(&x, &targets)` snapshot inputs and targets on the selected device. `train_prepared` repeats SGD on that batch and returns the pre-update losses in order. Prepare a new batch for new samples. Use `train_mse_batch` for one regression step. In the direct GPU training API, MSE targets must match the output. Class labels flatten the axes other than the class axis.

### ScalarFlow

用 `ScalarFlow` 在每个位置运行同一个方程。下面的例子从输入生成驱动，执行六步四阶 Runge–Kutta。换设备时只改 `device`。示例中的输入和驱动都是 F32，运算过程中无需逐步读取状态。

Use `ScalarFlow` to solve an independent equation at each element. The graph below derives a drive from the input and runs six fourth-order Runge–Kutta steps. Only `device` changes between runs. Both inputs are F32, and intermediate states stay on the selected device.

```rust
use xiyiml::nn::{FlowMethod, ForwardGraph, ScalarFlow};

let ode = ScalarFlow::new(FlowMethod::Rk4, 0.125, 6, |state, drive, time| {
    drive - state.sin() * 0.5 + time * 0.125
})?;
let mut graph = ForwardGraph::new();
let initial = graph.input();
let drive = graph.silu(initial)?;
graph.flow(initial, drive, &ode)?;
let runner = device.bind_graph(&graph)?;
let output = runner.predict(&x)?;
```

离散更新直接返回下一步的值。下例根据驱动符号选择分支，每个位置在状态达到 0.5 后停止，最多更新 12 步。

A discrete update returns the next value. Here the sign of the drive selects a branch. Each element stops once its state reaches 0.5, with a limit of 12 updates.

```rust
let update = ScalarFlow::new(FlowMethod::Update, 1., 12, |y, u, _| {
    u.clone().if_positive(y.clone() + u.clone(), y - u * 0.5)
})?.while_positive(|y, _, _| -y + 0.5)?;
let result = update.forward(&initial_tensor, &drive_tensor)?;
```

- `Update` 使用离散更新。`Euler`、`Midpoint`、`Heun` 和 `Rk4` 接受导数表达式。局部时间从零开始，固定步长须有限且非零，步数范围为 1 至 4096。每个表达式最多 128 个节点，常量和步长为 F32。
- `Update` takes a discrete update. `Euler`, `Midpoint`, `Heun` and `Rk4` take a derivative. Time starts at zero. Use a finite nonzero fixed step and 1–4096 iterations. Each expression supports up to 128 nodes. Constants and step size use F32.
- 初态决定输出形状，驱动可以广播到该形状。CPU 支持相同类型的 F32 或 F64。GPU 限 F32。复用同一方程对象可复用编译结果。GPU 梯度接口为 `state.flow_vjp(&drive, &ode, &seed)?`，返回初态与驱动的梯度。训练图可从投影层等可训练节点生成这两个输入。
- The initial state determines output shape. A fixed drive can broadcast to that shape. The CPU accepts matching F32 or F64 inputs. The GPU uses F32. Reuse the same equation object to reuse its compiled kernels. `state.flow_vjp(&drive, &ode, &seed)?` returns both gradients. A training graph can generate both inputs with trainable projections.
- 对于已经建好的两个分支，用 `graph.where_positive(mask, yes, no)?` 按正值选择。两侧都会求值，梯度只回到被选中的值，条件没有梯度。连续状态也可以在方程内部使用 `if_positive` 和 `while_positive`。不要依赖分支来屏蔽未定义的数学运算。
- Use `graph.where_positive(mask, yes, no)?` for existing branches. Both are evaluated. Gradients flow through selected values, excluding the predicate. Use `if_positive` and `while_positive` within a scalar equation. Keep both branches within their mathematical domains.

[跨设备训练与梯度测试 / Cross-device training and gradients](../crates/xiyiml-gpu/tests/flow.rs) · [CPU 求解与误差测试 / CPU accuracy checks](../tests/flow.rs)

### AdamW

[可运行示例](../crates/xiyiml-gpu/examples/portable_adam.rs)在四条合成序列上训练带门控分支的自定义分类器。默认沿时间维求均值，`--spikes` 改用可训练的 PLIF 发放率。省略 `--gpu` 即可使用 CPU。可选的权重路径必须尚未使用，示例会保存后在 CPU 上重新加载并核对输出。

The [runnable example](../crates/xiyiml-gpu/examples/portable_adam.rs) trains a gated classifier on four synthetic sequences. It averages over time by default. Select a learnable PLIF firing rate with `--spikes` and omit `--gpu` for the CPU. Supply an unused weights path to save, reload on the CPU and check the outputs.

```sh
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example portable_adam
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example portable_adam -- --gpu
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example portable_adam -- --spikes
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example portable_adam -- --gpu --spikes plif.safetensors
```

先准备批次，再创建优化器。保留同一优化器即可跨步保留动量。使用 `prepare_mse` 可切换到回归。将 `amsgrad` 设为 `true` 可启用 AMSGrad。请在绑定模型前选定可训练参数。

Prepare batches before borrowing the runner for AdamW. Keep the optimizer alive to retain moments. Use `prepare_mse` for regression or set `amsgrad` to `true` for AMSGrad. Choose trainable parameters before binding.

```rust
let mut runner = device.bind_graph(&graph)?;
let batch = runner.prepare_classes(&x, &labels)?;
{
    let mut opt = runner.adam(xiyiml::optim::AdamConfig {
        learning_rate: 0.001,
        weight_decay: 0.01,
        decoupled_weight_decay: true,
        ..Default::default()
    })?;
    let losses = opt.train_prepared(&batch, 8)?;
    opt.set_learning_rate(0.0005)?;
    let next = opt.train_batch(&next_x, &next_labels)?;
}
runner.save_weights("classifier.safetensors")?;
```

在[跨设备测试](../crates/xiyiml-gpu/tests/scientific_graph.rs)中，GPU 保留预备批次与优化器状态，每步上传 48 字节更新参数、回读 4 字节损失。17 步分成两次提交。保存权重不包含优化器状态。

In the [device test](../crates/xiyiml-gpu/tests/scientific_graph.rs) the GPU retains the batch and optimizer state. Each step transfers 48 bytes of update settings to the GPU and returns one 4-byte loss. Seventeen steps use two submissions. The weights file excludes optimizer state.

`ForwardGraph` 可直接调用 `relu`、`sigmoid`、`tanh`、`silu`、`gelu`、`gelu_tanh`、`mish` 和 `relu6`。下面的两条分支共享输入 `h`，训练时梯度相加。底层 `GpuTensor` 也提供这些二元运算与幂运算的前向和显式 `_vjp` 接口。

`ForwardGraph` provides the eight activation helpers listed above. Both branches below share `h`, so their gradients add during training. The binary functions and scalar power also expose direct forward and explicit `_vjp` methods on `GpuTensor`.

```rust
let graph = ForwardGraph::build(|graph, h| {
    let a = graph.relu(h)?;
    let b = graph.silu(h)?;
    let c = graph.logaddexp(a, b)?;
    let d = graph.logaddexp2(b, a)?;
    let r = graph.hypot(c, d)?;
    graph.powf(r, 1.5)
})?;
```

用 `ForwardGraph::build` 可显式返回同一张图中的任意节点。借用模型层时用 `graph.apply_named(h, "projection", &self.projection)?`，便于定位不支持的层。相同形状、单一输入的逐元素分支在符合条件时可融合前向和反向计算。用 `fast.fusion_report()` 检查实际融合情况。完整训练和权重同步见[门控残差示例](../crates/xiyiml-gpu/examples/custom.rs)。

Return any node from the same graph with `ForwardGraph::build`. Use `apply_named` for layer diagnostics. Eligible same-shape pointwise branches sharing a single input can fuse in both directions. Inspect `fast.fusion_report()` to see which operations were combined.

`predict_many` 对非空、同形状的多批请求逐批执行，沿新增的首轴堆叠结果，并保留最后一批输入。GPU 使用一个可写 F32 插槽，合并上传与回读。已在显存的请求可用 `fast.bind_host(&x)?.forward_batches(&stack)?`。设备内仍会复制每批的输入和输出，长请求列表请分段以控制显存占用。逐条等待结果时用 `write_input` 和 `predict`。

`predict_many` keeps each request's batch dimension intact, stacks outputs on a new leading axis and retains the final input. Supply a nonempty list of equal-shaped batches. The GPU path stages F32 requests together for one upload and readback. For resident stacks use `fast.bind_host(&x)?.forward_batches(&stack)?`. Each request still requires device copies. Chunk long lists to limit memory use. Use `write_input` and `predict` when each response must return immediately.

## 加速现有模型 · Accelerate an existing model

在项目中引入下文的两个本地路径依赖。保留原有 `Sequential` 的模型定义，先将参数和输入转成 F32。加速模块会读取层的真实类型、配置和当前权重，支持嵌套容器与自定义层名。以下命令运行[完整示例](../crates/xiyiml-gpu/examples/accelerate.rs)，训练含 PLIF 的分类器，再用同一个 SafeTensors 文件在 CPU 和 GPU 上重载。请指定尚不存在的文件。

Use the two local path dependencies below. Keep your existing `Sequential`, with F32 parameters and inputs. The accelerator reads the registered layer types, configurations and current weights, including nested containers and custom names. Run the [complete example](../crates/xiyiml-gpu/examples/accelerate.rs) to train a PLIF classifier and reload the same SafeTensors file on CPU and GPU. Choose an unused file path.

```sh
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example accelerate -- classifier.safetensors
```

```rust
use xiyiml::{DType, Result, Tensor, nn::{Module, Sequential}};
use xiyiml_gpu::{Accelerate, Gpu, Target};

fn train(model: &Sequential, x: &Tensor, labels: &[usize]) -> Result<Tensor> {
    model.to_dtype(DType::F32)?;
    let gpu = Gpu::new()?;
    let mut fast = model.accelerate(&gpu)?;
    let batch = gpu.upload(&x.to_dtype(DType::F32)?)?;
    let classes = gpu.class_labels(labels)?;
    for _ in 0..20 {
        fast.step(&batch, Target::Resident(&classes), 0.01)?;
    }
    fast.save_weights("classifier.safetensors")?;
    fast.forward(&batch)?.to_cpu()
}
```

- `accelerate` 是严格模式。无法识别的层会报出注册路径。需要混合推理时使用 `gpu.hybrid(&model)?`，通过 `cpu_layers()` 检查回退层。相邻的 GPU 操作一起提交，连续的 CPU 层共享一次读回。CPU 回退不支持训练。
- 模型使用创建时的参数快照。修改或加载 CPU 参数后，重新调用 `accelerate`。`sync_to_cpu()` 把已训练参数写回原模型，`save_weights` 会先同步再沿用希夷的权重存储接口。上传、下载不延续 CPU 自动求导图。
- `predict(&x)` 接受 CPU 输入并返回 CPU 输出。`forward(&gx)` 保留设备结果。`train_batch` 接受 CPU 输入和类别，返回更新前的平均损失。`step` 让数据和损失留在设备上。可通过 `supports_training()` 检查模型是否有完整的设备训练路径。

- Strict `accelerate` reports the registration path for an unknown layer. Use `gpu.hybrid(&model)?` for mixed inference and inspect `cpu_layers()`. Each adjacent group of GPU operations shares a submission. Consecutive CPU layers share a readback. CPU fallback is inference-only.
- The device model snapshots the current parameters. Call `accelerate` again after changing or loading CPU parameters. Use `sync_to_cpu()` to update the original model or `save_weights` to synchronize and invoke the XiyiML weight writer. Uploads and downloads detach CPU autograd.
- `predict(&x)` takes and returns CPU tensors. `forward(&gx)` keeps the result on the device. `train_batch` takes CPU features and labels and returns the pre-update mean loss. `step` keeps data and loss resident. Check `supports_training()` for a complete device training path.

## 自定义模型与显存常驻批次 · Custom models and resident batches

在仓库根目录运行[门控残差分类器](../crates/xiyiml-gpu/examples/custom.rs)。示例把四类合成样本上传一次，按 32 个样本分批训练，最后一批只有一个样本。它将模型保存到新的 SafeTensors 文件，再分别在 CPU 和 GPU 上重载并核对类别。

Run the [gated residual classifier](../crates/xiyiml-gpu/examples/custom.rs) from the repository root with a fresh output path. It uploads a synthetic four-class dataset once, trains with batches of 32 including a one-sample tail, saves SafeTensors and checks class predictions after reloading on both devices.

```sh
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example custom -- gated.safetensors
```

1. 在 `Module::forward_graph` 中构建 `ForwardGraph`，从 `graph.input()` 开始，通过 `graph.apply(x, &self.layer)?` 连接现有层。可多次使用同一中间结果。最后一个节点是输出。实现 `parameters()` 注册全部参数，持久化自定义名称时同时实现 `named_parameters()`。默认 CPU `forward` 执行这张图。若已有手写 `forward`，请确保两条路径语义一致。
2. 使用 `model.accelerate(&gpu)?` 编译图。支持逐元素加减乘除、广播、向量、矩阵和批量矩阵乘法、拼接、转置、变形、仿射、求和和平均。GPU 反向会累加多个分支的梯度。多次调用同一个借用的线性层或卷积层时，先累加各处梯度再更新一次。复用同一 IF 或 PLIF 层可共享可训练标量，不同层之间仍需使用独立的叶参数。严格模式要求每层都有 GPU 实现。任意 Rust 控制流不会自动翻译成 GPU 代码。
3. 使用 `gpu.samples(&x, &labels)?` 保留批次在第一维的输入。用 `samples.batches(&order, batch_size)?` 选择顺序，支持子集、重复和尾批。每次更换顺序只重新上传索引。用 `batches.train_epoch(&mut fast, lr)?` 训练并取得按样本加权的平均损失，每轮一起读回各批次的损失。用 `batches.predict_classes(&fast)?` 仅读回类别。对单批输入也可以调用 `fast.predict_classes(&x)?` 或 `fast.classify(&gx)?`。
4. 记录 `let start = gpu.transfer_stats();`，调用后查看 `gpu.transfer_stats().since(start)`。计数覆盖共享设备上下文的逻辑上传和读回字节数、提交次数、显式等待次数，不含着色器常量、驱动内部流量和设备内复制。

1. Build a `ForwardGraph` in `Module::forward_graph`. Start at `graph.input()`, connect modules with `graph.apply(x, &self.layer)?`, and reuse values for branches. The final node is the output. Register all parameters in `parameters()` and supply `named_parameters()` for custom names. The default CPU `forward` evaluates the graph. If you override it, keep both paths equivalent.
2. Compile with `model.accelerate(&gpu)?`. Graph operations include broadcast arithmetic, vector, matrix and batched products, concatenation, transpose, reshape, affine maps, sums and means. GPU backward accumulates branch gradients. Reusing the same borrowed linear or convolution layer accumulates its gradients before one update. Reusing the same IF or PLIF layer shares its trainable scalar. Distinct layers need independent leaf storage. Strict mode requires device kernels for every layer. Arbitrary Rust control flow is outside the graph.
3. Keep batch-first inputs on the GPU with `gpu.samples(&x, &labels)?`. Use `samples.batches(&order, batch_size)?` for subsets, repeated indices and partial final batches. Changing the order uploads only indices. `batches.train_epoch(&mut fast, lr)?` reads all batch losses together and returns the sample-weighted mean. `batches.predict_classes(&fast)?` downloads class indices only. For single batches use `fast.predict_classes(&x)?` or `fast.classify(&gx)?`.
4. Take a snapshot with `let start = gpu.transfer_stats();` and inspect `gpu.transfer_stats().since(start)` after the workload. These context-wide counters measure logical payload bytes, submissions and explicit waits. They exclude uniforms, driver traffic and device-local copies.

## 直接构建命名图 · Build a named graph directly

运行[因果注意力分类器](../crates/xiyiml-gpu/examples/graph_attention.rs)时，请指定尚不存在的输出文件。示例在显存中训练 12 轮，保存 SafeTensors，再分别在 CPU 和 GPU 上加载并核对类别。

Run the [causal attention classifier](../crates/xiyiml-gpu/examples/graph_attention.rs) with an unused output path. It trains for 12 epochs on the GPU, saves SafeTensors and checks the class predictions after reloading on CPU and GPU.

```sh
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example graph_attention -- attention.safetensors
```

- 直接创建 `ForwardGraph::new()`，从 `graph.input()` 开始，用 `graph.apply_named(x, "qkv", &projection)?` 注册借用层和参数名。最后一个节点就是输出。图本身实现 `Module`，可调用 `graph.to_dtype(DType::F32)?` 和 `let mut model = gpu.accelerate_graph(&graph)?;`。层的生命周期需覆盖整张图。
- 可用 `narrow` 拆分 Q、K、V，再用 `scaled_dot_product_attention` 接入注意力。图还支持 `permute`、`expand`、`square`、`exp`、`log`、`sqrt`、`rsqrt`、`abs`、`sin`、`cos` 及对应反向传播。
- `batches.train_epochs(&mut model, 12, 0.05)?` 按同一顺序训练，将每轮按样本数加权的平均损失保存在显存。需要主机结果时，改用 `batches.fit(&mut model, 12, 0.05)?`，最后一次读回 12 个 F32。若每轮要重新打乱或希望在 CPU 上用 F64 汇总各批损失，逐轮创建新顺序并调用 `train_epoch`。
- 适用的图在训练和推理时各缓存最近两种执行配置，复用中间缓冲区和绑定。更新输入、标签时会使用新值。`model.clear_cache()` 可释放缓存并保留权重。

Start a `ForwardGraph::new()` at `graph.input()`. Register borrowed layers and parameter names with `graph.apply_named(x, "qkv", &projection)?`. Keep the layers alive for the lifetime of the graph. The last node is the output. The graph implements `Module` directly. Call `graph.to_dtype(DType::F32)?`, then `let mut model = gpu.accelerate_graph(&graph)?;`.

Split Q, K and V with `narrow` and pass them to `scaled_dot_product_attention`. Graphs also support `permute`, `expand`, `square`, `exp`, `log`, `sqrt`, `rsqrt`, `abs`, `sin` and `cos` with gradients.

Use `batches.train_epochs(&mut model, 12, 0.05)?` to repeat the same order and keep sample-weighted epoch means on the GPU. Alternatively, `batches.fit(&mut model, 12, 0.05)?` reads all 12 FP32 means in one transfer. Use `train_epoch` with a fresh order each epoch for reshuffling or host-side FP64 aggregation of batch losses. Eligible graphs reuse intermediate buffers and bindings for two recent configurations each for inference and training. Replays use fresh inputs and labels. Call `model.clear_cache()` to release the cached resources while retaining weights.

### 在自定义模型中重排时间轴和编码脉冲 · Time shifts and spike coding

对于形状为 `[时间, 批次, 特征]` 的输入，下面的模型沿时间轴循环移动一帧，投影为五个通道，再把计数展开为二进制发放序列。每四帧求和，保留不足四帧的最后一组。相同的图可在 CPU 上训练，也可用 `accelerate_graph` 编译为 GPU 训练计划。

Given `[time, batch, features]` inputs, the graph shifts the sequence by one frame, projects to five channels, expands counts into binary spikes and sums bins of four frames. The last bin may be shorter. Train the graph on the CPU or compile it for GPU training with `accelerate_graph`.

```rust
use xiyiml::{DType, nn::{ForwardGraph, Linear, Module}, random::Rng,
    snn::functional::SpikeCoding};

let projection = Linear::new(4, 5, true, &mut Rng::new(52))?;
let levels = SpikeCoding::MultiLevel { maximum: 3, window: None };
let spikes = SpikeCoding::ToBinary { slots: 3 };
let bins = SpikeCoding::BinSum { slots: 4 };
let mut graph = ForwardGraph::new();
let h = graph.roll(graph.input(), &[1], &[0])?;
let h = graph.apply(h, &projection)?;
let h = graph.apply(h, &levels)?;
let h = graph.apply(h, &spikes)?;
graph.apply(h, &bins)?;
graph.to_dtype(DType::F32)?;
let expected = graph.forward(&x)?;
let mut model = gpu.accelerate_graph(&graph)?;
let result = model.forward(&gpu.upload(&x)?)?;
```

GPU 输入需为非空 F32。请在上传前确保计数输入有限，设备执行期间不会回读数据检查非有限值。多级计数取最近偶数，反传使用闭区间直通梯度。二进制展开的反向对同一计数的槽位梯度取平均。[训练及传输检查](../crates/xiyiml-gpu/tests/layout_coding.rs)

Use nonempty F32 tensors on the GPU. Supply finite counts, since the device path skips a host readback to check them. Multi-level counts round ties to even with an inclusive straight-through gradient window. Binary expansion averages slot gradients for each input count. [Training and transfer checks](../crates/xiyiml-gpu/tests/layout_coding.rs)

### 在训练图中加入多维脉冲注意力 · Multidimensional spiking attention

输入是非空 F32 张量 `x`，形状为 `[B,3,4,H,W]`，时间维在批次维之后。以下三道门控分别处理时间、通道和空间，最后保留批次维，将其余维度展平。用 `with_axes` 可独立开关各道门控。只需要这一层时可直接调用 `gpu.accelerate(&gate)?`。

Use a nonempty F32 tensor `x` of shape `[B,3,4,H,W]`. The gates act on time, channels and space. The final reshape keeps the batch axis. Select any nonempty subset of gates with `with_axes` or run the layer alone with `gpu.accelerate(&gate)?`.

```rust
use xiyiml::{DType, nn::{ForwardGraph, Module}, random::Rng,
    snn::layer::MultiDimensionalAttention};

let gate = MultiDimensionalAttention::new(3, 4, 1, 2, 3, &mut Rng::new(23))?;
let mut graph = ForwardGraph::new();
let h = graph.apply_named(graph.input(), "gate", &gate)?;
graph.flatten_range(h, 1, -1)?;
graph.to_dtype(DType::F32)?;
let expected = graph.forward(&x)?;
let mut model = gpu.accelerate_graph(&graph)?;
let result = model.forward(&gpu.upload(&x)?)?;
```

图中可串联 `cumprod`、`logcumsumexp`、`triu`、`tril`、`diagonal` 和 `diag_embed`。前缀运算沿指定轴按序计算，GPU 并行处理独立序列。累积乘积的梯度计算避免除以输入，支持零值。`max_first` 和 `min_first` 把全部梯度交给首个并列极值，需均分时使用 `amax` 和 `amin`。[CPU 边界检查](../tests/graph_scans.rs) · [GPU 多步训练](../crates/xiyiml-gpu/tests/layout_coding.rs)

The graph also accepts the scan, triangular and diagonal operations above. GPU scans parallelize independent lanes and preserve the order within each lane. Product gradients handle zeros without dividing by the input. Use `max_first` or `min_first` to send the gradient to the first tied entry, or `amax` and `amin` to split it across ties. [CPU edge cases](../tests/graph_scans.rs) · [GPU training steps](../crates/xiyiml-gpu/tests/layout_coding.rs)

### 复用矩阵和注意力的设备缓冲区 · Reusing device buffers

同一 GPU 上反复调用矩阵乘法、注意力前向或二维填充及其反向时，框架可以复用最近一次匹配的绑定。输入缓冲区、形状和运算参数必须匹配。每次调用仍然执行计算，保留上次输出或其视图不会改变旧值。录制程序使用独立的绑定。矩阵、注意力和二维填充各保留至多一组，输入和输出合计超过 64 MiB 时跳过缓存。需要释放这些绑定及只读配置缓冲区时调用 `gpu.clear_operation_cache()`。模型缓存用 `model.clear_cache()` 单独释放。

Repeated matrix products, forward attention calls and two-dimensional padding operations (including input gradients) can reuse bindings on the same GPU when input buffers, shapes and operation parameters match. Each call still computes a fresh result. Retained outputs and reshaped views keep their values. Recorded programs own independent bindings. Each operation family retains at most one binding and skips caching when its inputs and output exceed 64 MiB in total. Call `gpu.clear_operation_cache()` to release these bindings and immutable uniform buffers. Use `model.clear_cache()` separately for model plans.

[输出生命周期测试 · Output lifetime tests](../crates/xiyiml-gpu/tests/output_lease.rs)

### 查看自动融合 · Inspect automatic fusion

把门控、残差或脉冲读出按计算顺序写入 `ForwardGraph`。在[自定义分类器](../crates/xiyiml-gpu/examples/custom.rs)中，`Sigmoid → Mul → Add` 会合并为一个门控残差算子。编译后可查看匹配数，无需上传样本。

Write the gate, residual or spike readout in execution order in a `ForwardGraph`. The [custom classifier](../crates/xiyiml-gpu/examples/custom.rs) combines `Sigmoid → Mul → Add` into one gated residual operation. Inspect the plan before uploading a batch.

```rust
let fast = net.accelerate(&gpu)?;
let plan = fast.fusion_report();
assert_eq!(plan.gated_residuals, 1);
```

| 相邻节点 / Adjacent nodes | CPU | GPU |
|---|---|---|
| `Linear` / `Conv2d → ReLU` | 无梯度推理 / Inference under `no_grad` | 前向与训练 / Forward and training |
| `activation → Mul`，可接 / optional `Add` | F32、F64 的 Sigmoid 和 Tanh / Sigmoid and Tanh on F32 or F64 | [已注册的激活函数](../crates/xiyiml-gpu/src/map.rs) / Registered activations |
| `SpikingLayer::sequence → mean_dim` | 沿时间轴取发放率 / Temporal rate readout | `BatchFirst` 轴 1、`TimeMajor` 轴 0、`TimeLast` 轴 -1，`keepdim=false` / Use the matching time axis and drop it |

`nn::SwiGlu` 可直接传入 `gpu.accelerate(&block)?`。编译器可跨越独立分支，把单独供乘法使用的激活结果与乘法融合。其他分支还要读取的中间结果会保留。门控的输入形状在运行时不一致时会按广播规则分步计算。手写 GPU 计算时可用 `gate.gated_mul(Activation::Sigmoid, &value, Some(&skip))?`。可用 [GPU 对照测试](../crates/xiyiml-gpu/tests/fusion.rs)核对发放率、梯度和传输次数。

Pass an `nn::SwiGlu` block directly to `gpu.accelerate(&block)?`. An activation used only by one product can fuse with that product even when the graph computes an independent branch between them. Shared intermediates remain available to other branches. A gate with different input shapes runs separate broadcast operations at runtime. Manual GPU code can call `gate.gated_mul(Activation::Sigmoid, &value, Some(&skip))?`. The [GPU tests](../crates/xiyiml-gpu/tests/fusion.rs) check temporal readout, training and transfers.

连续的一元运算可自动融合，每段最多 8 个节点。比如 `affine → SiLU → square → log1p → tanh → affine` 可用一次前向调度，并在一次反向调度中重算所需的标量。用 `fast.fusion_report().pointwise_eliminated` 查看省去的中间张量数，这条链为 5。多处引用的结果会保留。[分支与梯度测试](../crates/xiyiml-gpu/tests/pointwise_plan.rs)

The compiler fuses eligible unary chains in groups of up to eight. The six operations above run in one forward dispatch. One reverse dispatch recomputes the needed scalars. The report counts five eliminated intermediate tensors. Shared values remain available to other branches.

### 数学运算与多分支训练 · Math and multi-branch training

`ForwardGraph` 的数学节点在 CPU 和 GPU 上共用一段定义。下面从一个投影创建两条分支，沿时间累加后归一化。设输入为 `[batch, time, width]`，最后沿时间轴平均，得到二维分类输出。完整的运算列表见[支持矩阵](gpu-coverage.md)。

Use one `ForwardGraph` definition on CPU and GPU. This example shares a projection across two branches, accumulates over time, normalizes each feature and averages over time to produce a matrix of class scores. The input is `[batch, time, width]`. See the [operator list](gpu-coverage.md).

```rust
let mut graph = ForwardGraph::new();
let z = graph.apply_named(graph.input(), "projection", &projection)?;
let z = graph.clamp(z, -6.0, 6.0)?;
let path = graph.cumsum(z, 1)?;
let offset = graph.logsumexp(path, 1, true)?;
let scores = graph.sub(path, offset)?;
graph.mean_dim(scores, 1, false)?;
graph.to_dtype(DType::F32)?;
let fast = gpu.accelerate_graph(&graph)?;
```

`minimum` 和 `maximum` 支持广播。相等时梯度各分一半，`amin` 和 `amax` 会将梯度均分给所有并列极值。`var_dim`、`std_dim` 的参数顺序为输入、轴、校正值、是否保留轴。校正值须小于该轴长度。参见[多步训练测试](../crates/xiyiml-gpu/tests/graph_ops.rs)。

`minimum` and `maximum` broadcast and split ties evenly. `amin` and `amax` share the gradient among tied extrema. For `var_dim` and `std_dim`, pass the input, axis, correction and keep-dimension flag. The correction must be smaller than the axis length. See the [multi-step training tests](../crates/xiyiml-gpu/tests/graph_ops.rs).

仅含函数节点的 `ForwardGraph` 可以和普通层一样传给 `gpu.accelerate(&graph)?`。若图中借用了局部变量中的层，请使用 `gpu.accelerate_graph(&graph)?`，该接口接受非静态借用。部署前用 `cpu_layers()` 和 `supports_training()` 核对执行位置和可训练性。

A function-only `ForwardGraph` can use the same `gpu.accelerate(&graph)?` entry point as a layer. Use `gpu.accelerate_graph(&graph)?` when borrowing local layers. Check `cpu_layers()` and `supports_training()` before deployment.

### 在自定义模型中缩放特征图 · Resize features in a custom model

下例把四维输入映射到两张 3×5 特征图，放大后再抗锯齿降采样。准备好形状为 `[N,4]` 的 `x` 和 N 个类别索引 `labels`（取值 0 到 3）。在训练循环外构建模型并上传数据，只在记录损失时调用 `loss.to_cpu()?`。

The graph maps four features to two 3×5 maps, upsamples them and downsamples with antialiasing. Supply `x` of shape `[N,4]` and N class indices in 0–3. Upload once before training. Read `loss.to_cpu()?` only when logging.

```rust
use xiyiml::{DType, nn::{ForwardGraph, InterpolationMode::{Bilinear, Bicubic}, Linear, Module}, random::Rng};
use xiyiml_gpu::{Gpu, Target};

let gpu = Gpu::new()?;
let mut rng = Rng::new(231);
let projection = Linear::new(4, 30, true, &mut rng)?;
let readout = Linear::new(12, 4, true, &mut rng)?;
let mut g = ForwardGraph::new();
let y = g.apply(g.input(), &projection)?;
let y = g.reshape(y, &[-1, 2, 3, 5])?;
let y = g.interpolate(y, &[7, 9], Bilinear, false)?;
let y = g.interpolate_antialias(y, [2, 3], Bicubic, false)?;
let y = g.reshape(y, &[-1, 12])?;
g.apply(y, &readout)?;
g.to_dtype(DType::F32)?;
let mut net = gpu.accelerate_graph(&g)?;
assert!(net.cpu_layers().is_empty() && net.supports_training());
let gx = gpu.upload(&x)?;
let target = gpu.class_labels(&labels)?;
for _ in 0..3 {
    let _loss = net.step(&gx, Target::Resident(&target), 0.01)?;
}
```

[可运行测试](../crates/xiyiml-gpu/tests/resample.rs)对比 CPU 和 GPU 的损失及权重更新。独立张量可调用 `interpolate_vjp` 和 `interpolate_antialias_vjp` 计算输入梯度。每个 GPU 上下文最多缓存 16 张采样表，总计不超过 8 MiB。相同空间尺寸和采样设置可跨批量与通道复用。Area 模式直接使用自适应平均池化。

The [runnable test](../crates/xiyiml-gpu/tests/resample.rs) compares losses and weight updates against the CPU. For standalone tensor gradients use `interpolate_vjp` or `interpolate_antialias_vjp`. Each GPU context caches up to 16 filter tables within 8 MiB. Matching spatial sizes and sampling settings reuse filters across batches and channels. Area mode uses adaptive average pooling.

### 门控与随机激活 · Gates and randomized activations

`ForwardGraph::glu` 沿偶数长度的轴平分输入，前半部分乘以后半部分的 Sigmoid，前向和反向各用一次设备调度。也可直接调用 `graph.softmin(x, -1)?` 和 `graph.tanhshrink(x)?`。在图中用 `apply` 添加 `PRelu` 或 `RRelu`。前者支持一个共享斜率或按第 1 维分通道学习，后者在训练时只为非正元素抽取斜率。调用 `sync_to_cpu()` 可取回随机状态。

`ForwardGraph::glu` splits an even axis and multiplies the first half by the sigmoid of the second. Forward and backward each use one device dispatch. The graph also exposes `softmin` and `tanhshrink`. Use `apply` for `PRelu` with a shared slope or separate slopes along dimension 1, and for `RRelu`, which draws one slope per nonpositive value in training. Use `sync_to_cpu()` to retrieve the RNG state.

```rust
use xiyiml::nn::{ForwardGraph, Linear, Module, PRelu};
use xiyiml::random::Rng;

let mut rng = Rng::new(7);
let projection = Linear::new(64, 128, true, &mut rng)?;
let slopes = PRelu::new(64, 0.25)?;
let head = Linear::new(64, 10, true, &mut rng)?;
let mut graph = ForwardGraph::new();
let x = graph.apply(graph.input(), &projection)?;
let h = graph.glu(x, -1)?;
let h = graph.apply(h, &slopes)?;
graph.apply(h, &head)?;
graph.to_dtype(xiyiml::DType::F32)?;
let mut fast = gpu.accelerate_graph(&graph)?;
```

### 共享权重与混合推理 · Shared weights and mixed inference

对同一层多次调用 `graph.apply` 即可共享权重。指定名称时，每次调用使用独立名称。可参考[共享投影分类器](../crates/xiyiml-gpu/examples/device_bench.rs)和[多分支梯度测试](../crates/xiyiml-gpu/tests/batched.rs)。借用图中有仅支持 CPU 的用户层时，可显式调用 `gpu.hybrid_graph(&graph)?` 并查看 `cpu_layers()`。推理时同一中间结果在设备间按需复制，多个分支可以复用。含 CPU 回退的图无法执行 GPU 训练。

Call `graph.apply` multiple times with the same borrowed layer to share weights. Give each call a distinct name when using `apply_named`. See the [shared projection classifier](../crates/xiyiml-gpu/examples/device_bench.rs) and [gradient tests](../crates/xiyiml-gpu/tests/batched.rs). If the graph includes CPU-only user layers, opt into `gpu.hybrid_graph(&graph)?` and inspect `cpu_layers()`. Branches reuse transferred values. Graphs with CPU fallback support inference only.

### 显存中的训练与评估 · Resident training and evaluation

顺序遍历全部样本可用 `samples.sequential_batches(64)?`。每批只上传一个起始行号。评估时整批和尾批各自复用取样、推理和分类的执行计划。只需准确率时调用 `accuracy`，整次评估读回 4 字节。需要比较预测、分类和训练成本时，运行[分批评估示例](../crates/xiyiml-gpu/examples/resident_eval.rs)。

Use `samples.sequential_batches(64)?` to visit all rows in order. It uploads one starting index per batch. Evaluation reuses separate plans for full and partial batches, including sample gathering, inference and classification. For top-1 accuracy, `accuracy` downloads just four bytes in total. Run the [batched evaluation example](../crates/xiyiml-gpu/examples/resident_eval.rs) to inspect predictions, classifications and training costs.

```sh
cargo run --manifest-path crates/xiyiml-gpu/Cargo.toml --release --example resident_eval
```

分类输入用 `gpu.samples(&x, &labels)?`。回归输入用 `gpu.regression(&x, &targets)?`，目标为形状 `[样本数, 输出宽度]` 的 F32 张量，损失为全元素平均 MSE。输入和目标已在显存中时，可直接用 `GpuSamples::regression(&gx, &gy)?`。两者都可以通过 `samples.batches(&order, batch_size)?` 创建批次，然后用 `fit` 连续训练。使用固定参数缓冲区的模型会把样本直接写入执行计划的输入和目标缓冲区，整批和尾批分别复用。

分类评估使用 `batches.accuracy(&model)?` 返回 0 至 1 的正确率，仅读回一个 4 字节计数。需要每个样本的类别时，使用 `batches.predict_classes(&model)?`，按给定顺序每个样本读回 4 字节。两种方式都无需存储整套数据的 logits。需要完整输出时使用 `batches.predict(&model)?`。

Use `gpu.samples(&x, &labels)?` for classification. Use `gpu.regression(&x, &targets)?` for mean squared error against FP32 targets of shape `[samples, outputs]`, or `GpuSamples::regression(&gx, &gy)?` for existing GPU tensors. Call `samples.batches(&order, batch_size)?` and then `fit` for either task. Models with stable parameter buffers gather samples directly into the plan's input and target buffers for each batch shape.

For classification, `batches.accuracy(&model)?` returns a fraction in [0, 1] and downloads one four-byte count. Use `batches.predict_classes(&model)?` for ordered predictions at four bytes per sample. Neither path stores the entire dataset's logits. Use `batches.predict(&model)?` for full outputs.

### 同一批重复更新 · Repeated updates on one batch

[可运行示例](../crates/xiyiml-gpu/examples/graph_replay.rs)使用自定义分类器，输出实际融合计数、四步训练的传输统计与损失，最后用 CPU 检查绑定推理结果。无需下载数据。

The [runnable example](../crates/xiyiml-gpu/examples/graph_replay.rs) builds a custom classifier, prints fusion counts, transfer statistics and four training losses, then checks bound inference against the CPU. It generates the input locally.

```sh
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example graph_replay
```

已编译的可训练模型可直接绑定驻留显存的输入和标签。更换同形状批次时，执行计划会改用私有缓冲区，保护原始输入。用 `step_many` 重复训练同一批，返回显存中的更新前损失向量。步数须为正，每次提交最多包含 16 步。轮换不同批次时请使用下文的 `train_epochs`。

Compiled models can bind resident inputs and labels directly. Switching batches of the same shape selects private buffers to protect the original tensors. `step_many` repeats updates on one batch and returns pre-update losses on the device. Use a positive count. Each submission groups up to 16 steps. Use `train_epochs` for different minibatches.

```rust
use xiyiml_gpu::Target;

let inputs = gpu.upload(&x)?;
let classes = gpu.class_labels(&labels)?;
let losses = fast.step_many(&inputs, Target::Resident(&classes), 0.01, 4)?;
let history = losses.to_cpu()?;
```

Adam、AdamW 和 AMSGrad 使用 `opt.step_many(&inputs, Target::Resident(&classes), 4)?`。[查看测试](../crates/xiyiml-gpu/tests/pointwise_plan.rs)

Adam, AdamW and AMSGrad use the optimizer call above.

### 自定义模型的 AdamW 训练 · AdamW on a custom model

先设置训练模式和冻结参数，再创建优化器。下例对已定义的 `graph` 使用固定顺序训练。每轮复用批次和优化器状态，`fit` 最后一次性读回各轮平均损失。调用 `train_epochs` 可以把损失保留在设备上。权重文件默认采用 SafeTensors，不包含优化器状态。

Choose training mode and freeze parameters before creating the optimizer. Given a graph, inputs and labels, this example reuses one order and persistent optimizer state. `fit` downloads the epoch means once. Use `train_epochs` to keep them on the GPU. The SafeTensors file contains model weights and excludes optimizer state.

```rust
use xiyiml::optim::AdamConfig;

let mut model = gpu.accelerate_graph(&graph)?;
let batches = gpu.samples(&x, &labels)?.sequential_batches(64)?;
let mut opt = model.adam(AdamConfig {
    learning_rate: 0.001,
    weight_decay: 0.01,
    decoupled_weight_decay: true,
    ..Default::default()
})?;
let history = opt.fit(&batches, 5)?;
opt.model().save_weights("classifier.safetensors")?;
```

`AdamConfig` 可设置 `amsgrad: true`。训练期间如需冻结或解冻参数，先释放优化器，修改参数后重建，动量随之重置。独立的 [Dropout 层](../crates/xiyiml-gpu/tests/dropout.rs)在设备上推进随机序列，反传时用同一随机状态还原掩码。SNN 每个样本跨时间步使用相同掩码。可训练 IF 和 PLIF 在图中原地更新，共享层先累加梯度再更新。运行[常驻 PLIF 示例](../crates/xiyiml-gpu/examples/resident_plif.rs)比较逐步提交与多轮提交。

Set `amsgrad: true` to enable AMSGrad. To change frozen parameters, drop the optimizer and create a new one after changing the flags. This resets the moments. Standalone dropout layers advance a device RNG and replay each mask for backward. SNN masks are shared across time. Graph training updates IF and PLIF scalars in place, accumulating gradients for reused layers. Compare per-step and batched submissions with the resident PLIF example.

```sh
cargo run --release --manifest-path crates/xiyiml-gpu/Cargo.toml --example resident_plif
```

图中的可训练 IF 和 PLIF 直接读取设备上的参数。SGD 在参数仅使用一次时，将梯度归约和更新合并。复用同一层时会先累加全部梯度。独立 VJP 显式提供初始状态时仍可能发生设备内复制。

Trainable IF and PLIF graph nodes read device parameters directly. SGD fuses reduction and update for a single use. Reused layers accumulate all gradients first. Standalone VJPs with an explicit initial state may still copy data within the device.

## 单次提交与设备选择 · One submission and device selection

`Gpu::available_devices()?` 按独显优先列出 Vulkan 硬件，不编译算子。`Gpu::new()?` 选择首个初始化成功的设备。可用 `Gpu::matching("Radeon")?` 按名称子串筛选，匹配不区分大小写，找不到可用设备会报错。计算前可用 `gpu.name()` 确认实际选择。

`Gpu::available_devices()?` lists Vulkan hardware with discrete GPUs first, without compiling kernels. `Gpu::new()?` selects the first device that initializes successfully. `Gpu::matching("Radeon")?` restricts selection to a case-insensitive name match and returns an error if none can run. Check `gpu.name()` for the selected device.

对于同一份 F32 模型，可在 NVIDIA、AMD、Intel 和 Arm Mali / Immortalis 等 Vulkan 硬件上使用相同的 Rust 接口。能否运行取决于操作系统、驱动和计算资源。Arm CPU 的指令集无法说明 GPU 的能力。移动平台还需要为目标系统编译并部署。当前只枚举 Vulkan 独显和集显，所选设备必须能运行框架的工作组配置。

~~~rust
use xiyiml::Result;
use xiyiml_gpu::Gpu;

fn main() -> Result<()> {
    for p in Gpu::adapter_profiles()? {
        println!("{p:?}");
    }
    // 需要双精度时按能力选卡。普通 F32 任务使用 Gpu::new() 即可。
    let gpu = Gpu::select_adapter(|p| p.shader_f64)?;
    println!("{} F64={}", gpu.name(), gpu.supports_f64());
    Ok(())
}
~~~

`compute_limit_error` 会指出首个不满足的计算上限。当前需要每工作组至少 256 个线程，X 和 Y 上限分别至少为 256 和 16，共享内存至少 16 KiB，每维至少 65,535 个工作组，每个着色阶段至少 8 个存储缓冲区绑定。`max_storage_binding_bytes` 是驱动对单次绑定的上限，实际设备请求可能更小。`shader_f16` 和 `shader_f64` 仅描述着色器算术。能存储 BF16 或 FP8 不代表支持原生矩阵指令。建议在目标机上先执行以下冒烟测试，它逐卡核对 F32 MLP 训练和 LIF 前向及梯度。此测试要求所有枚举到的 GPU 均通过。

~~~sh
cargo test --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --test device all_adapters_run_the_same_ann_and_spike_gradients -- --ignored --nocapture
~~~

Use `adapter_profiles` to inspect the driver before opening a device. `select_adapter` tries matching Vulkan hardware in order and returns an error if none can initialize. The F32 API is common across vendors. Workgroup limits, storage capacity, optional arithmetic and shader support vary by device. Run the smoke test on the deployment target before relying on a model or precision mode.

~~~rust
use xiyiml::{Result, Tensor};
use xiyiml_gpu::Gpu;

fn infer(gpu: &Gpu, x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    let x = gpu.upload(x)?;
    let w = gpu.upload(w)?;
    let b = gpu.upload(b)?;
    gpu.compute_host(|| gpu.matmul(&x, &w)?.add(&b)?.relu())
}
~~~

输入为同一上下文中的 F32 张量。上例把矩阵乘法、加法、激活和结果下载合成一次提交。将 `compute_host` 换为 `compute` 并使用 `GpuTensor` 返回类型可让结果留在显存。闭包只做设备计算，避免嵌套捕获、读取主机数据或修改外部状态。反复运行同一张图可使用下节的固定绑定。

Use F32 inputs on one context. This example submits matrix multiplication, addition, activation and readback together. Use `compute` with a `GpuTensor` return type to keep the result resident. Keep nested capture, host reads and external side effects outside the closure. For a repeated graph, use the bindings below.

<a id="bound-compute"></a>
## 自定义计算重放 · Replay custom device operations

模型通过 `device.bind_graph(&graph)?` 使用自动微分和优化器。需要组合多个设备输入、输出或自定义反向时，可让 `gpu.bind_compute` 记录已有设备张量上的运算，或者用 `gpu.bind_compute_host` 上传初值并保留可更新的输入槽。[示例](../crates/xiyiml-gpu/examples/compute_replay.rs)同时返回发放率、输入梯度和终态。

Use `device.bind_graph(&graph)?` for model gradients and optimizers. Use `gpu.bind_compute` to record operations on resident tensors, or `gpu.bind_compute_host` to initialize replaceable input slots. The [example](../crates/xiyiml-gpu/examples/compute_replay.rs) returns firing rates, input gradients and terminal voltage together.

~~~rust
use xiyiml::{Result, Tensor};
use xiyiml_gpu::Gpu;

fn coupled(gpu: &Gpu, x: &Tensor, y: &Tensor) -> Result<Vec<xiyiml_gpu::GpuTensor>> {
    let mut plan = gpu.bind_compute_host(&[x, y], |state| {
        let a = state[0].add(&state[1])?;
        let b = state[0].sub(&state[1])?;
        Ok(vec![a, b])
    })?;
    plan.replay_steps(3, &[(0, 0), (1, 1)])?;
    plan.into_outputs()
}
~~~

上例在一次提交中计算三步。每步结束把输出 0 和 1 分别写回输入槽 0 和 1，状态会保留到下一次调用。槽位和输出须同形状，目标槽不能重复或与输出共用缓冲区。`write_input(i, &x)?` 更换单个输入后需要再次重放。用 `snapshot(i)?` 在设备上保留一次结果，或用 `into_outputs()?` 结束重放并直接取得结果。

The example runs three steps in one submission. Each pair maps an output to an input slot after every step, including the final one. Shapes must match. Destination slots must be distinct and cannot alias any output. Replay after changing a slot with `write_input(i, &x)?`. Use `snapshot(i)?` for an independent device copy or `into_outputs()?` to take the last results.

Rust 闭包只在绑定时运行一次。运行时分支可用 `where_positive` 或 `ScalarFlow`。重放不会自动创建跨步梯度。单帧反传可用 `GpuNeuron::single_step_vjp` 和 `GpuStatefulNeuron::single_step_vjp`，把后一步的 `grad_initial` 作为前一步的终态梯度。整段输入可直接使用 `spikes_vjp`。记录期间不能读回数据或嵌套绑定。

The Rust closure runs once at bind time. Express data-dependent choices with `where_positive` or `ScalarFlow`. Replay does not construct gradients across steps. Use `GpuNeuron::single_step_vjp` or `GpuStatefulNeuron::single_step_vjp` for individual frames and pass the next frame’s `grad_initial` as the current terminal seed. For full sequences use `spikes_vjp`. Avoid readbacks and nested bindings while recording.

~~~sh
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example compute_replay
~~~

## 支持范围 · Device coverage

[按算子族查看可用接口与限制 · Operator families and limitations](gpu-coverage.md)

| 能力 / Capability | GPU 支持 / GPU coverage |
|---|---|
| 模型训练 / Model training | 全设备可训练图和顺序网络支持 SGD、Adam、AdamW 和 AMSGrad。支持类别向量、分类矩阵和空间分类输出，MSE 要求同形状目标 / Device-only trainable graphs and sequential models support SGD, Adam, AdamW and AMSGrad with mean cross entropy for vectors, matrices or spatial logits, or MSE for equal shapes. |
| 全连接 / Dense | `Linear`、`LinearRelu`、`Bilinear`、ReLU 融合。独立的 `GpuMlp` 也可使用 `GpuAdam` / Linear, LinearRelu, Bilinear and fused ReLU. Standalone GpuMlp models can also use GpuAdam. |
| 特征图缩放 / Resizing | `Upsample`、`UpsamplingNearest2d`、`UpsamplingBilinear2d`、`interpolate`、`interpolate_antialias`，支持反向 / Forward and backward |
| 卷积与池化 / Convolution and pooling | 1D、2D、3D 卷积和转置卷积，分组、深度、空洞卷积，1D 至 3D 最大、平均、自适应和 Lp 池化，支持反向 / 1D to 3D convolution and transposed convolution, grouped, depthwise and dilated kernels, 1D to 3D max, average, adaptive and Lp pooling with backward |
| 激活 / Activations | Relu, Relu6, Sigmoid, Tanh, Silu, Gelu, GeluTanh, Selu, Elu, LeakyRelu, Hardtanh, Mish, Hardsigmoid, Hardswish, LogSigmoid, Softsign, Softplus, Celu, Threshold, Softshrink, Hardshrink |
| 归一化 / Normalization | LayerNorm、RmsNorm、GroupNorm、InstanceNorm1d/2d/3d、BatchNorm1d/2d/3d、BatchNormThroughTime、TemporalEffectiveBatchNorm、Softmax、Softmax2d、LogSoftmax，支持反向 / Forward and backward |
| 循环层 / Recurrent layers | Rnn、Gru、Lstm 及对应的单元，支持序列反传、双向和 LSTM 投影 / RNN, GRU, LSTM and their cells with backpropagation through time, bidirectional layers and LSTM projections |
| Transformer | 多头注意力、编码器层、编码器和带记忆分支的解码器图 / Multihead attention, encoder layers, encoders and decoder graphs with explicit memory |
| 脉冲 / Spiking | IF、LIF、QIF、EIF、可学习增益 IF、PLIF、SRM，18 种替代梯度，支持发放率和序列 / IF, LIF, QIF, EIF, learned-gain IF, PLIF, SRM, 18 surrogates, rate and sequence outputs |
| 时序层 / Temporal layers | Delay、VotingLayer、SynapseFilter、NeuNorm、PSN（稠密、掩码、滑窗）。整段输入及反向，单步状态模式除外 / Sequence forward and backward, including dense, masked and sliding PSN. Single-step state is excluded |
| 事件与局部学习 / Events and local learning | 事件分帧、压缩脉冲线性推理、稠密及卷积 STDP 系列学习规则，均使用专用接口 / Dedicated APIs for event framing, packed spike projection, dense and convolutional STDP learning rules |
| 连续动力学 / Stateful neurons | AdEx、Izhikevich、IFB、Conductance、PIF、HH、Wang–Buzsáki、Hindmarsh–Rose、Morris–Lecar (2/3 states) · Euler / Midpoint / RK4 · BPTT |
| 重排 / Rearrangement | PixelShuffle、PixelUnshuffle、ChannelShuffle、Unflatten、Fold、Unfold，支持反向 / Forward and backward |
| 张量 / Tensors | F32 逐元素运算、转置、排列、切片、拼接、归约、索引极值和广播。排列与异形广播最多八维 / F32 maps, transposes, permutations, slices, concatenation, reductions, argmin/argmax and broadcasting. Up to eight axes for permutations and mixed-shape broadcasting |
| 注意力 / Attention | `scaled_dot_product_attention` 支持分组查询、因果偏移及 Q、K、V 梯度 / Grouped queries, causal offsets and Q, K, V gradients |

使用 `GpuStatefulNeuron::from_cpu(&gpu, &cell)?` 复用求解器、子步和替代梯度。状态按 `[状态数, ...]` 排列，轨迹按 `[状态数, 时间, ...]` 排列。可用 `spikes_vjp`、`spike_rate_vjp` 和 `trajectory_vjp` 对序列、发放率或状态轨迹反传。GPU 使用 F32 存储状态和反传梯度，长序列、发放阈值附近和 PIF 不应期可能出现舍入差异。设备端无效状态或负电导以 NaN 标记。可学习增益 IF 与带不应期的 PIF 是两种模型。可用 [ScalarFlow](#scalarflow) 定义逐元素方程。通用自动求导与用户提供的耦合方程仍需 CPU。

Use `GpuStatefulNeuron::from_cpu(&gpu, &cell)?` to retain the solver, substeps and surrogate gradient. State layout is `[states, ...]` and trajectories are `[states, time, ...]`. Use `spikes_vjp`, `spike_rate_vjp` and `trajectory_vjp` for explicit sequence, rate and trajectory gradients. GPU FP32 rounding can affect long sequences, near-threshold spikes and PIF refractory timing. Invalid device states and negative conductances produce NaNs. The refractory PIF differs from learned-gain IF. Use [ScalarFlow](#scalarflow) for custom elementwise dynamics. General autograd and user-defined coupled equations still require the CPU path.

当 `gpu.supports_f64()` 为真时，连续时间 Izhikevich 模型在每个子步中用 F64 计算积分、阈值判断、重置和反向传播的状态梯度，以减少多次发放后的漂移。ATan 代理斜率也使用 F64，其他代理斜率沿用 F32。子步之间的状态、反传历史和输出张量仍为 F32。双精度吞吐量较低的设备可能需要更多时间。只支持 F32 的设备继续使用 F32 运算。长序列还可能出现梯度爆炸，训练前建议按实际序列长度和子步数核对末态、输入梯度和梯度范数。

When `gpu.supports_f64()` is true, the continuous Izhikevich model integrates, tests the threshold, resets and propagates adjoints in FP64 to reduce drift after repeated spikes. The ATan slope uses FP64. Other surrogate slopes, states between substeps, stored history and output tensors remain FP32. Devices with limited double-precision throughput may take longer. Devices without FP64 retain FP32 arithmetic. Long traces can still produce exploding gradients. Check terminal states, input gradients and gradient norms at your sequence length and substep count before training.

## HH training

在完整源码根目录运行下面的示例。它用同一份合成电压记录拟合一组共享的钠、钾和漏电导。需要已安装 Rust 工具链和 GPU 工作区依赖。选择 `gpu` 时需要支持 Vulkan 计算的驱动。

```sh
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example fit_hh -- gpu
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example fit_hh -- cpu
```

模型用 `SpikingLayer::sequence(TrainableHh::new(cell, HhReadout::Voltage, DType::F32)?)` 构造。也可选择 `HhReadout::Spikes`，或用 `SpikingLayer::rate` 做时间平均。默认层输入为 `[batch, time, ...]`。SGD、Adam、参数同步和训练检查点沿用普通加速模型接口。示例用 `step_many` 在设备上反复更新同一批数据，最后用 `sync_to_cpu` 取回训练参数。重建模型并加载权重时应沿用相同的基础电导、积分配置及读出模式。

### 自定义损失和显式状态

直接使用 `GpuStatefulNeuron` 时，输入电流为时间优先的 `[time, ...]`，状态沿首轴堆叠为 `[4, ...]`，顺序是 `v, m, h, n`。下面的输入、目标和三个对数增益均为同一设备上的 F32 张量。初始化时把 `log_gains` 设成三个零。目标和读出形状应相同。

```rust
use xiyiml::{Result, snn::HhReadout};
use xiyiml_gpu::{GpuHhGradients, GpuStatefulNeuron, GpuTensor};

fn voltage_grad(
    cell: &GpuStatefulNeuron, current: &GpuTensor, target: &GpuTensor,
    log_gains: &GpuTensor,
) -> Result<GpuHhGradients> {
    let pass = cell.hh_training(current, None, log_gains, HhReadout::Voltage)?;
    let error = pass.output().sub(target)?;
    let seed = error.scale(2.0 / error.numel() as f32)?;
    pass.backward(&seed, None)
}
```

`hh_training` 的 `state()` 是末态。若需要约束门控变量的完整轨迹，使用 `hh_trace_training`，此时 `state()` 为 `[4, time, ...]`。`backward` 的第二个参数可以传入与该状态同形状的梯度。返回 `grad_input`、`grad_initial` 和按 Na、K、leak 排列的 `grad_log_gains`。将后段的 `grad_initial` 作为前段的末态梯度，再把各段的 `grad_log_gains` 相加，即可跨段反传。分段前后保持增益一致，完成所有片段的反传后再更新参数。

### 时间步、显存与复现

GPU 以每条独立轨迹为并行单位，时间维顺序积分。Euler、Midpoint、RK4 都对实际积分阶段求导。电压读出使用每帧最后一个子步的电压，脉冲读出使用帧内向上越阈次数。CPU 内部用 F64 计算并按帧保存，GPU 全程使用 F32。长轨迹和临界发放时刻对舍入敏感。请检查时间步收敛性、输入与增益范围，必要时增加子步。GPU 上无效数值通过 NaN 传播。

设 `S = time × substeps`，`W` 为每帧相互独立的轨迹数。HH 反向历史默认占用 `16 × S × W` 字节。显式调用 `GpuStatefulNeuron::from_cpu(&gpu, &cell)?.with_hh_checkpointing()?` 后，每八个子步存一次状态，反向时重算中间步骤，历史占用为 `16 × ceil(S / 8) × W` 字节。跨段梯度保持连续。完整历史超过单个存储绑定上限时也会自动启用此模式。用 `pass.history_bytes()` 查看实际历史缓冲大小，输入、输出、显式轨迹和临时空间另计。若压缩后仍超过设备上限，应分段计算。

使用以下命令复测固定电导下的脉冲前向与输入梯度。参数依次为帧数、并行轨迹数、采样次数、求解器和每帧子步数。基准预热后计时，包含 GPU 同步，不含主机传输与优化器更新。小批次建议同时测量 CPU。

```sh
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example hh_bench -- 128 1024 9 rk4 1
cargo test --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --test hh_gradients -- --include-ignored --test-threads=1
```

The example fits a single-compartment HH model with three shared trainable log gains. The [Jaxley training tutorial](https://jaxley.readthedocs.io/en/latest/tutorials/07_gradient_descent.html) illustrates voltage fitting and gradient checkpointing. XiyiML uses native Rust and WGSL, with its own integration rules and units. XiyiML uses mS/cm² for conductance densities, while [Jaxley's HH implementation](https://jaxley.readthedocs.io/en/stable/_modules/jaxley/channels/hh.html) uses S/cm². Multiply conductance densities in S/cm² by 1,000 before passing them to `HhConfig`. Matching units alone does not guarantee identical trajectories.

## HH cable training

完整源码中的 `crates/xiyiml-gpu/examples/fit_cable.rs` 用同一份合成电压训练一个带分叉树突的细胞和一个突触后细胞。数据和目标形状均为 `[128, 64, 5]`。在源码根目录执行，使用 GPU 时需要 Vulkan 计算驱动。

```sh
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example fit_cable -- cpu
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example fit_cable -- gpu
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example fit_cable -- gpu --f64 --implicit --geometry
```

示例的 `--f64` 同时设置权重、电流、目标、求解和更新的精度，CPU 与 GPU 都可使用。`--gpu-f64` 只提高 GPU 求解和归约的计算精度，权重、输入和输出保持 F32。两个选项互斥。`--implicit` 选择全隐式求解，`--geometry` 让形态参数参与训练。

在 CPU 上完成[形态、膜参数和突触设置](snn.md#hh-cable)，用 `SpikingLayer::sequence(cell)` 包装模型，再通过 [Device::bind](portable-training.md) 选择设备。`prepare_mse` 可直接接收逐帧目标。在同一批次上调用 `train_prepared` 复用输入和训练缓存。若要读取训练后的主机参数，先调用 `runner.sync_to_cpu()?`。续训时使用相同的区室与突触顺序、形态、基础参数、读出和积分配置，再加载检查点。训练检查点与每段序列的膜状态分别管理。

### 自定义损失与分段反传

在线推理可用 `GpuHhCable::single_step_with_state` 逐帧传递状态，输入为 `[..., N]`。自动加速的 `SpikingLayer<HhCable>` 接受批次优先、时间优先或时间末轴的序列。单帧训练时保留长度为 1 的时间轴。

直接调用 `GpuHhCable` 时，电流和输出按时间优先排列，形状为 `[T, ..., N]`，状态为 `[..., 4*N+S]`。所有张量须在同一设备上。默认接口使用 F32，完整双精度接口见下文。以下函数把下一段的初态梯度传回前一段。多个窗口的参数梯度需按损失的权重累加后统一更新。

```rust
use xiyiml::Result;
use xiyiml_gpu::{GpuCableGradients, GpuHhCable, GpuTensor};

fn two_windows(
    cell: &GpuHhCable, x0: &GpuTensor, x1: &GpuTensor,
    dy0: &GpuTensor, dy1: &GpuTensor,
) -> Result<(GpuCableGradients, GpuCableGradients)> {
    let first = cell.training(x0, None)?;
    let second = cell.training(x1, Some(first.state()))?;
    let g1 = second.backward(dy1, None)?;
    let g0 = first.backward(dy0, Some(&g1.grad_initial))?;
    Ok((g0, g1))
}
```

用 `GpuHhCable::from_cpu(&gpu, &cell)?` 上传配置和权重。`training` 返回的 `output()` 可用于计算自定义损失。上例的 `dy0` 和 `dy1` 是损失对各窗口输出的梯度。反向结果包含 `grad_input`、`grad_initial`、`grad_channels`，以及按配置启用的 `grad_synapse_log_gains` 和 `grad_geometry_log_gains`。

### 全隐式求解、形态学习与精度

可以按需组合训练示例的选项。下例同时学习形态与突触时间常数，在同一个子步终点联立求解电压、门控和突触。最后一行还启用设备端双精度计算。

```sh
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example fit_cable -- cpu --geometry --implicit
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example fit_cable -- gpu --geometry --implicit
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example fit_cable -- gpu --geometry --implicit --gpu-f64
```

- `with_trainable_geometry()?` 让模型在每次前向时重新计算当前的膜面积、轴向电导和突触松弛系数。物理参数与其他权重一起更新、同步和保存。见 [CPU 端的单位与布局](snn.md#hh-cable)。
- `with_solver(HhSolver::Implicit, 2)?` 配合 `with_iterations(32, 1e-5)?` 设置每帧子步数、每子步的迭代上限及容差。设备内核在不收敛时把对应轨迹或伴随标为 NaN。调试时可显式调用 `pass.check_convergence()?` 和 `gradients.check_convergence()?`，每次同步读回一个标量。常规异步执行不会逐步回读。若发生非有限值，请先核对输入和参数，再增加子步数或迭代上限。
- 若 `gpu.supports_cable_f64()` 为真，可在绑定前调用 `cell.with_gpu_f64(true)`。该混合模式使用 F64 计算拓扑系数、电压、门控、历史、反向伴随和跨样本参数梯度归约。输入、输出、权重和窗口边界为 F32，参数梯度在归约结束后转回 F32。设备缺少双精度能力时，显式请求会返回错误。
- 对长序列初态反演，可在固定输入、初态和外部梯度下用 CPU F64 复核。F32 下，逐帧、分窗与整段计算可能有舍入差异，阈值附近的发放时间也可能不同。跨窗口保留双精度时请使用下面的专用接口。

### 双精度训练和二阶求导

从 `DType::F64` 模型调用 `GpuHhCable64::from_cpu_f64`，用 `gpu.upload_cable_f64` 上传电流、初态和目标。数据保存在专用的 `GpuCableTensor64` 中，包含跨窗口状态、外部梯度和归约后的权重梯度。将 `pass.state()` 原样传入下一窗口即可。普通 `GpuTensor` 继续使用 F32。两种接口的 `backward` 均可传入外部梯度和可选的终态梯度。

```rust
fn train_double(gpu: &xiyiml_gpu::Gpu, cell: &mut xiyiml_gpu::GpuHhCable64,
                x: &xiyiml::Tensor, target: &xiyiml::Tensor) -> xiyiml::Result<f64> {
    let x = gpu.upload_cable_f64(x)?;
    let target = gpu.upload_cable_f64(target)?;
    let pass = cell.training(&x, None)?;
    pass.check_convergence()?;
    let (loss, gradients) = pass.mse_backward(&target)?;
    gradients.check_convergence()?;
    cell.sgd_step(&gradients, 1e-4)?;
    loss.to_cpu()?.item()
}
```

`sgd_step` 在 GPU 上产生新权重，旧的前向记录仍可用于反向和二阶计算。显式检查会同步设备，若已确认模型收敛，可按需安排检查频率。完整双精度路径支持 MSE、SGD、Adam、AdamW 和 AMSGrad。直接使用设备张量时，用 `let mut opt = cell.adam(config)?;` 创建优化器，在上述梯度检查后调用 `opt.step(cell, &gradients)?;`。同一训练过程要复用优化器以保留矩估计。

直接调用 `opt.step_checked(cell, &gradients)?` 或 `cell.sgd_step_checked(&gradients, lr)?` 会同步一个状态字，并检查梯度、新权重和优化器状态。检查失败时保留旧权重、矩估计和步数。例如，有限的大梯度在 Adam 内部平方时也可能溢出。自动绑定的双精度层默认进行此检查，MSE 与检查结果一起读回。

当权重为 F64 时，`Device::Gpu(&gpu).bind(&model)?` 和 `bind_graph(&graph)?` 自动选择双精度模型。用 `runner.is_gpu_f64()` 确认。单个 `SpikingLayer<HhCable>` 也可用 `runner.hh_f64()` 访问专用接口。下面在 HH 时间平均读出后训练线性分类头，输入形状为 `[B,T,3]`。

```rust
use xiyiml::{DType, Result, Tensor, nn::{Linear, Module, Sequential},
    random::Rng, snn::{HhCable, HhConfig, SpikingLayer}};
use xiyiml_gpu::{Device, Gpu};

fn fit_double(gpu: &Gpu, input: &Tensor, labels: &[usize]) -> Result<Vec<f64>> {
    let cell = HhCable::population(3, HhConfig::default(), DType::F64)?;
    let head = Linear::new(3, 2, true, &mut Rng::new(42))?;
    head.to_dtype(DType::F64)?;
    let model = Sequential::new().add(SpikingLayer::rate(cell)).add(head);
    let mut runner = Device::Gpu(gpu).bind(&model)?;
    let batch = runner.prepare_classes(input, labels)?;
    let losses = runner.adam(Default::default())?.train_prepared(&batch, 10)?;
    runner.sync_to_cpu()?;
    Ok(losses)
}
```

- F64 组合模型支持固定拓扑 HH、线性层、激活函数、归一化、池化、插值、网格采样、嵌入、RNN、GRU、LSTM、注意力和 Transformer 子图。计算图支持广播、批量矩阵乘、切片、拼接、归约、累积运算和回归损失。共享参数的梯度按使用次数累加。无参数的层和图可分别用 `bind_f64`、`bind_graph_f64` 显式选择精度。
- 稠密循环层默认使用零初态。`gpu.bind_recurrent_f64(&layer, &x.shape())?` 支持传入非零初态，详情见[显式状态循环](#带显式状态的-f64-循环)。延迟层需先调用 `materialize`。`SyncBatchNorm` 的 F64 计算图训练限单成员进程组。跨进程训练使用 `GpuTensor64::sync_batch_norm` 显式同步统计量和输入梯度，仿射参数梯度须随模型参数梯度另行归约。参见[双进程实测](../crates/xiyiml-gpu/tests/sync_batch64.rs)。离散下标使用 `gpu.tokens_f64`，下标本身不求导。
- 卷积包括 1D 到 3D 的普通、分组和转置卷积。`ConfiguredConv` 可用非对称零填充、反射、复制和循环填充。随机层支持 Dropout、ChannelDropout、AlphaDropout、FeatureAlphaDropout、多步 SNN Dropout 和 RReLU。反传复用前向抽样。训练步因非有限更新被拒绝时保留上一步的随机流。训练结束时调用 `sync_to_cpu()` 同步参数和随机状态。
- 浮点输入、权重、回归目标和外部梯度均须为 F64。支持 `step_objective`、`step_gradients`、`prepare_mse` 和 Adam 系列优化器。`train_batch` 分类快捷接口使用二维 logits，形状为 `[batch, classes]`。空间分类、软标签和带权损失可用 `losses::double`。预备训练每步一次同步，同时读回损失和更新检查标志。大尺寸 VJP 结果按设备缓冲区上限分组读回。
- 设备须支持 `shaderFloat64`。混合 F32/F64 权重、未支持的节点会返回错误。候选树与门控树使用 F32 GPU 路径。F64 组合图可使用 `vjp`、`jvp`、`hessian_vector_product` 和 `mse_hessian_vector_product`。还支持形状断言、按参考张量恢复形状、展平维度区间、恢复帧、拆分和合并注意力头、轴重排和广播扩展。通用广播与重排内核最多处理八个轴。矩阵乘对最后两维进行运算，前导批次轴支持广播，向量输入自动升维和还原。比如 `[B,H,T,D]` 与 `[H,D,K]` 相乘得到 `[B,H,T,K]`。权重梯度会沿广播的批次轴求和。参见[实机组合测试](../crates/xiyiml-gpu/tests/graph64.rs)。

#### 双输入与数据并行

`let runner = gpu.bind_bilinear_f64(&layer)?;` 创建可训练的双输入双线性层。调用 `runner.forward_multi(&[&left, &right])?`，两个输入的末维可以不同，其余批次维必须匹配。常驻显存的输入也可以使用 `GpuTensor64::bilinear` 和 `bilinear_vjp`。参见[双输入测试](../crates/xiyiml-gpu/tests/bilinear64.rs)。

`DataParallel64::new(&model, &devices)` 为每个不同的 Vulkan 上下文创建副本。`from_graph` 可接受多输入多输出图。数据按首维切分，各卡的前向、反向和 SGD 在 GPU 执行。主机按样本数加权归约 F64 梯度，跨进程可连接 `CpuProcessGroup`。当前要求样本之间独立，不允许使用会更改随机流或运行统计的层。该接口尚不支持 Adam 和分片优化器。参见[进程组示例和错误恢复](../crates/xiyiml-gpu/tests/parallel64.rs)。

#### 自定义双精度损失

先将浮点批次用 `gpu.upload_f64` 上传到模型所在的 GPU。`GpuTensor64` 与 `GpuCableTensor64` 共用存储。`step_with_loss_f64` 的闭包接收按模型输出顺序排列的设备张量，返回一个标量和每个输出对应的梯度。SGD 传入学习率，Adam 使用优化器配置。只有最终损失和更新状态需要读回。下面的模块输出与标签形状相同，数值为未经过 Sigmoid 的 logits。

```rust
use xiyiml::{DType, Result, Tensor, nn::{Linear, Module}, optim::AdamConfig};
use xiyiml_gpu::{Device, Gpu, losses::double::{Reduction, binary_cross_entropy_with_logits}};

fn train(gpu: &Gpu, model: &Linear, x: &Tensor, targets: &Tensor) -> Result<f64> {
    model.to_dtype(DType::F64)?;
    let mut runner = Device::Gpu(gpu).bind_f64(model)?;
    let x = gpu.upload_f64(x)?;
    let targets = gpu.upload_f64(targets)?;
    let mut adam = runner.adam(AdamConfig::default())?;
    let mut loss = 0.;
    for _ in 0..4 {
        loss = adam.step_with_loss_f64(&[&x], |out| {
            binary_cross_entropy_with_logits(&out[0], &targets, None, None, Reduction::Mean)
        })?;
    }
    drop(adam);
    runner.sync_to_cpu()?;
    Ok(loss)
}
```

`losses::double` 还提供交叉熵、NLL、CTC、KL 散度、回归和距离损失。`Reduction::None` 产生的梯度对应未归约损失的和。自定义训练前可对损失调用 `sum()`，若要取均值，也要按元素数缩放梯度。损失函数返回的是显式梯度，通用高阶求导需要将目标建成支持的 `ForwardGraph` 节点。参见[损失与优化器测试](../crates/xiyiml-gpu/tests/losses.rs)。

#### 带显式状态的 F64 循环

对于已有的 RNN、GRU、LSTM 及其 Cell，用 `let runner = gpu.bind_recurrent_f64(&layer, &x.shape())?;` 按输入形状绑定。例如，LSTM 调用 `runner.forward_multi(&[&x, &h0, &c0])?` 返回序列输出、最终隐藏状态和最终细胞状态。RNN 和 GRU 省去细胞状态。Cell 只返回对应的终态。带批次的序列状态形状为 `[层数 × 方向数, 批量, 宽度]`，投影 LSTM 的隐藏状态宽度与细胞状态宽度可以不同。改变输入形状后需要重新绑定，当前接口使用稠密输入。参见[初态和终态梯度测试](../crates/xiyiml-gpu/tests/recurrent64.rs)。

将单步图的输入按各路当前帧、各路旧状态排序，输出按读出、新状态排序。下面的共享线性层将 `[batch, 6]` 映射为 `[batch, 3]`。输入序列和读出种子为 `[time, batch, 3]`，初始状态和终态种子为 `[batch, 3]`。

```rust
fn recurrent_step(gpu: &Gpu, x: &Tensor, h0: &Tensor,
                  dy: &Tensor, dh: &Tensor) -> Result<()> {
    use xiyiml::nn::{ForwardGraph, Linear, Module};
    let layer = Linear::new(6, 3, true, &mut Rng::new(21))?;
    layer.to_dtype(DType::F64)?;
    let cell = ForwardGraph::build_multi(2, |g, v| {
        let pair = g.concat(v[0], v[1], 1)?;
        let pre = g.apply(pair, &layer)?;
        let h = g.tanh(pre)?;
        Ok(vec![h, h])
    })?;
    let mut runner = gpu.bind_sequence_f64(&cell, 1, Some(8))?;
    runner.adam(Default::default())?.step_gradients(&[x, h0], &[dy, dh])?;
    runner.sync_to_cpu()
}
```

`Some(8)` 每 8 帧截断一次状态梯度，换成 `None` 即可贯穿整段反传。只需梯度时使用 `runner.vjp(&[x, h0], &[dy, dh])`。每次调用从输入流的第一维读取时间长度，所有流必须等长且非空，状态形状须保持一致。同一个绑定和 Adam 会话可连续处理不同长度。循环按时间步在主机展开调度，张量计算和状态传递均在设备端执行，内存需求随时间长度增长。带本地算子定义的单步图使用 `gpu.bind_sequence_f64_with(&cell, 1, Some(8), &registry)?`。固定长度也可以继续使用 `cell.unrolled(steps, 1, Some(8))?`。批次内长度不同的序列可用 `g.where_positive(mask, next, previous)?` 选择状态，例如用 `[batch, 1]` 掩码广播到特征轴。掩码本身不参与求导。循环体由已支持的图节点组成。数据依赖的 Rust 循环和分支仍留在主机端。

#### HH 的高阶导数

GPU 的电压与脉冲读出都支持三种积分器下的 Jacobian 向量积和 Hessian 向量积。调用 `pass.jvp(&v)?` 可直接求输出沿给定方向的变化。下面计算 MSE 对所有可微变量的二阶方向导数向量，方向仅在电流坐标上非零。

```rust
fn input_curvature(pass: &xiyiml_gpu::GpuCablePass, direction: &GpuTensor,
                   target: &GpuTensor) -> Result<GpuCableGradients> {
    let v = xiyiml_gpu::GpuCableDirection {
        input: Some(direction),
        ..Default::default()
    };
    pass.mse_hessian_vector_product(&v, target)
}
```

- `GpuCableDirection` 也可指定 `initial`、`channels`、`synapse_log_gains` 和 `geometry_log_gains`，各张量与原变量同形，省略的分量视为零。双精度时方向和返回值同样使用 `GpuCableTensor64`。
- `hessian_vector_product(&v, dy, ds)` 对固定线性目标 `sum(y*dy) + sum(state*ds)` 求导，`ds` 可省略为 `None`。MSE 需使用 `mse_hessian_vector_product` 才包含损失自身的曲率。
- GPU 使用[超双数前向自动微分](https://isa-afp.org/entries/Hyperdual.html)，同时计算原值、方向导数、坐标偏导和混合导数。按坐标分块求解，复用前向端点，不构造完整 Hessian。计算量随可微坐标数增加，建议用于短窗口、小模型及数值校验。全隐式的二阶迭代也需要检查收敛。脉冲读出在每个子步的两个越阈端点使用 ATan 替代函数的一阶和二阶导数。硬发放计数的有限差分无法检验这种替代梯度。

### 组合图的二阶方向导数

`Accelerated` 支持对声明的输入和参数联合计算 Hessian 向量积。以下示例计算单输出 MSE 沿输入方向的二阶作用，返回对输入的结果和与参数之间的混合导数。

```rust
use xiyiml_gpu::{Accelerated, GpuTensor, GraphDirection, GraphGradients};

fn curvature(model: &Accelerated<'_>, x: &GpuTensor, dx: &GpuTensor,
             target: &GpuTensor) -> xiyiml::Result<GraphGradients> {
    let direction = GraphDirection { inputs: &[Some(dx)], parameters: &[] };
    model.mse_hessian_vector_product(&[x], &direction, target)
}
```

- `GraphDirection` 使用声明的输入顺序和 `model.parameter_ids()` 的参数顺序。空切片将整组方向置零，非空切片须提供全部槽位，`None` 表示该分量为零。冻结参数只接受 `None`。方向向量必须同设备、同形状。
- 多输出模型使用 `model.hessian_vector_product(&inputs, &direction, &seeds)?`，每个输出传入一个固定种子。返回的 `outputs` 为前向值，`inputs` 与 `parameters` 为二阶乘积。共享层与重复输出按使用次数累加。展开的循环图保留 `detach` 的截断边界。
- F32 图支持线性层、逐点激活与融合表达式、广播四则、矩阵乘、Softmax、LogSoftmax、Softmin、LayerNorm、RMSNorm、GLU、PReLU、常用布局操作、MSE 和固定拓扑 HH。还支持 1D～3D 普通、分组、转置卷积，以及普通与自适应最大和均值池化、分数最大池化、填充、插值与部分重排。
- Dropout 系列与 RReLU 在同一次 HVP 中复用一次前向抽样。求导时固定掩码、随机斜率和池化选择，求分段导数。成功调用会消耗一次前向的随机数，校验失败不会推进随机流。两次独立调用可能使用不同的掩码。
- 归一化还支持 BatchNorm1d/2d/3d、GroupNorm 和 InstanceNorm。BatchNorm 训练时对本批次统计量求导，评估时使用冻结的运行统计量。缩放点积注意力支持分组查询、打包头、因果偏移以及布尔或加性常量掩码。注意力二阶求导会保留概率矩阵及其方向导数，长序列需为两张完整注意力矩阵和中间量预留显存。
- 对能用已有算子表达的自定义层，用 `GpuRegistry::register_graph` 声明一次计算。支持的节点会自动传播方向导数和二阶乘积。[可移植用例](portable-training.md#自定义模型和二阶导数)展示了 CPU、F32 和 F64 的共用接口。F32 设备张量还可用 `model.forward_jvp(&inputs, &direction)?` 在同次抽样中取得前向输出和方向导数。
- 自定义 `GpuOperator` 可在已有 `forward` 与 `backward` 基础上实现 [`jvp` 和 `hessian_vector_product`](../crates/xiyiml-gpu/src/accelerate/registry.rs)。前者返回输出方向导数。后者固定上游梯度，按输入和参数顺序返回局部 Hessian 向量积，包含交叉项。框架会另行调用 `backward` 处理上游梯度自身的变化，插件无需重复计算。未实现这些方法的算子仍可做一阶训练，请求二阶导数时会报错。
- Lp 池化、拓扑搜索等节点仍未覆盖。参见[组合图测试](../crates/xiyiml-gpu/tests/graph_higher.rs)及[卷积与随机层测试](../crates/xiyiml-gpu/tests/graph_higher/spatial.rs)。

### 编辑后延续 Adam

单个 `SpikingLayer<HhCable>` 可在训练步骤之间调整区室与突触。用 `gpu.editable_hh` 创建持续会话，支持 F32、F32 存储配合 F64 积分和完整 F64。下面的示例在编号为 0 的区室上加一条树突。

```rust
fn continue_training(
    gpu: &Gpu, layer: &mut SpikingLayer<HhCable>, x: &Tensor, target: &Tensor,
) -> Result<f64> {
    let mut trainer = gpu.editable_hh(layer, Default::default())?;
    trainer.train_mse_batch(x, target)?;
    let (_, x, target) = trainer.edit_batch(x, target, |tree| {
        tree.dendrite(0, 25., 1.4, 100.)?;
        Ok(())
    })?;
    let loss = trainer.train_mse_batch(&x, &target)?;
    trainer.sync_to_cpu()?;
    Ok(loss)
}
```

- `edit_batch` 按该层的序列或时间平均布局迁移输入和目标，新区室默认填零。拟合实测电压时请补上新目标，或通过 `step_gradients` 屏蔽没有观测的区室。处理时间优先的显式状态窗口时可用 `edit_window`。只编辑结构时用 `edit_topology` 获取映射。
- 会话在 GPU 上迁移保留坐标的权重与 Adam、AdamW 或 AMSGrad 的历史。新坐标的矩初值为零，全局偏差校正步数延续。形状变化时会话负责更新所需的布局与缓冲区。退出前调用 `sync_to_cpu()`，直接丢弃会话不会自动把设备上的权重写回主机。
- 需要在两次绑定之间自行编辑时，仍可选择 `snapshot_hh_adam` 与 `resume_hh_adam`。快照只适用于本进程内同一 GPU 上的一次匹配编辑。保存权重不会把此快照写入磁盘。CPU 训练参见[编辑区室与迁移历史](snn.md#调整区室数量)。

#### 多层 HH 和相邻投影

用 `gpu.editable_hh_model(&mut model, config)?` 打开分阶段训练会话。自定义层可通过 `gpu.editable_hh_model_with(&mut model, config, &registry)?` 传入定义。下面的 `Circuit::grow` 对两棵树分别增删区室，并调整三个相邻线性层。参见[完整模型与 CPU 对照](../crates/xiyiml-gpu/tests/cable_model_edit.rs)。

```rust
let mut training = gpu.editable_hh_model_with(&mut model, config, &registry)?;
training.train(|adam| {
    for _ in 0..3 {
        adam.train_mse_batch(&x, &target)?;
    }
    Ok(())
})?;
training.edit(&[&x], Circuit::grow)?;
let loss = training.train(|adam| adam.train_mse_batch(&x, &target))?;
```

每个训练闭包只绑定一次，退出时同步权重与随机状态。Adam、AdamW、AMSGrad 的矩留在原设备。编辑时传入符合候选模型形状的示例输入。框架检查候选前向形状并迁移优化器历史，成功后替换模型。该检查无法验证数据相关的数值收敛。编辑构造函数应保持旧张量只读。手动分阶段时可使用 `snapshot_hh_adam` 和 `resume_hh_model`。编辑前后不连接自动求导图。

### 树形并行与工作区

独立细胞按批次和神经元并行。耦合网络支持 F32、混合精度和完整 F64 的分支并行求解。5～32 个区室采用 32 线程工作组，较大树采用 128 线程工作组。超出共享内存容量时，行数据存放到设备存储缓冲区。三种积分器都支持可训练形态、反馈突触和自连接。

区室数至少为 64 且调度层数不超过区室数的八分之一时，分支并行批量上限为 512，其余适用树为 256。小于 5 个区室、超出批量上限或调度数据超过绑定限制时使用按样本并行的路径。实际选择可调用 `cell.uses_parallel_tree(batch)` 查询。

记批量为 B、时间步为 T、子步数为 K。训练历史需要 `B × (T × K + 1) × (4N + S)` 个计算标量。按样本求解的耦合模型和使用外部行缓冲区的并行模型每样本另需 `2N` 个标量。独立群体的工作区随区室数量线性增长，全隐式标量求解使用寄存器。耦合网络的全隐式训练还需要每样本 `5N + S` 个标量的迭代空间，分支并行时为 `6N + S`，与迭代次数无关。每个 F32 标量为 4 字节，F64 为 8 字节。用 `workspace_bytes()` 查看历史和求解暂存区的实际字节数，另计拓扑、输入、输出、梯度、转换临时缓冲及优化器状态。全隐式一阶反传检查有向反馈分量的秩时，每样本最多额外使用 4,096 个计算标量，详见[奇异性预检](snn.md#检查隐式方程的奇异性)。推理使用 `multi_step_with_state`，不分配整段历史。长序列分窗训练时，释放旧窗口的记录才能降低历史占用。

## 真实数据对照 · Real-data comparison

将[完整 Fashion-MNIST IDX](https://github.com/w1767178707/XiyiML/releases/download/v0.1.7-alpha/xiyiml-fashion-mnist-idx.zip) 解压到 `data/fashion`。每条命令分别用 CPU、逐批上传的 GPU 和数据常驻显存的 GPU 训练 784 → 512 → 10 网络。三者使用相同的初值和打乱顺序，训练 60,000 张图像，批量为 512，训练 3 轮，再评估全部 10,000 张测试图像。默认 SGD 学习率为 0.1，AdamW 使用学习率 0.001 和权重衰减 0.01。

Extract the [full Fashion-MNIST IDX archive](https://github.com/w1767178707/XiyiML/releases/download/v0.1.7-alpha/xiyiml-fashion-mnist-idx.zip) into `data/fashion`. Each command compares CPU, per-batch GPU uploads and a GPU-resident dataset. All three train a 784 → 512 → 10 network with identical initialization and shuffling over 60,000 training images for three epochs at batch size 512. Evaluation uses all 10,000 test images. The default is SGD at 0.1. AdamW uses a learning rate of 0.001 and weight decay of 0.01.

```sh
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example fashion -- data/fashion
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example fashion -- data/fashion adamw
```

`GPU` 每批上传、读回。`resident` 在训练和评估开始时分别上传一次对应的原始图像，每轮读回各批损失，评估时一次读回全部预测。程序核对两条 GPU 路径最后一轮的平均损失和全部测试集输出。

`GPU` transfers each batch separately. `resident` uploads each split once, downloads losses once per epoch and returns test logits in one transfer. The example checks the final epoch mean loss and every test logit across the two GPU paths.

## 在项目中接入 · Integrate in an application

在应用的 `Cargo.toml` 中，让两个路径指向同一份源码。路径相对于应用的清单。

Point both dependencies at the same checkout. Adjust paths relative to the application's manifest.

```toml
[dependencies]
xiyiml = { path = "../XiyiML" }
xiyiml-gpu = { path = "../XiyiML/crates/xiyiml-gpu" }
```

```rust
use xiyiml::{DType, Result, Tensor, nn::{Linear, Module}, random::Rng};
use xiyiml_gpu::{Gpu, GpuMlp, Target};

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    println!("{}", gpu.name());
    let mut rng = Rng::new(42);
    let layers = [Linear::new(2, 32, true, &mut rng)?, Linear::new(32, 2, true, &mut rng)?];
    for layer in &layers {
        layer.to_dtype(DType::F32)?;
    }
    let x = Tensor::from_f32_values(vec![0., 0., 0., 1., 1., 0., 1., 1.], vec![4, 2])?;
    let batch = gpu.upload(&x)?;
    let mut model = GpuMlp::from_cpu(&gpu, &layers.each_ref())?;
    let labels = gpu.class_labels(&[0, 1, 1, 0])?;
    for _ in 0..500 {
        model.step(&batch, Target::Resident(&labels), 0.1)?;
    }
    println!("{:?}", model.forward(&batch)?.to_cpu()?.argmax(1)?);
    model.copy_to(&layers.each_ref())?;
    Ok(())
}
```

## 选择数据传输方式 · Choosing a transfer strategy

| 输入与用途 / Use case | 调用 / Call | 返回值 / Result |
|---|---|---|
| CPU 上一批 F32 特征 / CPU feature batch | `model.predict(&x)?` | CPU 上的原始输出 / CPU logits |
| 逐批分类训练 / Streamed classification | `model.train_batch(&x, &labels, 0.1)?` 或 / or `opt.train_batch(&x, &labels)?` | 更新前的平均交叉熵 / Pre-update mean cross entropy |
| 上一层的 GPU 输出 / GPU layer output | `model.forward(&gx)?` | 保留在 GPU 的结果 / GPU tensor |
| 只需要预测类别 / Predicted classes only | `fast.predict_classes(&x)?` 或 / or `fast.classify(&gx)?` | 每个样本一个索引 / One index per sample |
| 同时读回多个张量 / Download several tensors | `gpu.download(&[&gx, &gy])?` | 按输入顺序返回 / Ordered CPU tensors |
| 分类数据可放入显存 / Dataset fits in GPU memory | `train_epoch` 和 / and `predict_batches` | 每轮读回损失或批量返回预测 / Per-epoch loss or batched logits |

`predict` 和 `train_batch` 在一次 GPU 提交中完成计算及结果复制，返回时已同步。专用 `GpuMlp` 分别缓存最近两种推理和训练配置，以便复用整批及末批的中间存储。`clear_cache()` 释放缓存并保留权重。合并读回要求所有张量属于同一 GPU 上下文，超出单缓冲区上限时自动分组。

`predict` and `train_batch` compute and copy back results in one submission and synchronize before returning. The specialized `GpuMlp` caches the two most recent inference and training configurations separately to reuse storage for full and partial batches. `clear_cache()` releases the cache and retains weights. Grouped downloads require tensors from one GPU context. Large transfers are split at the device buffer limit.

### 固定形状的重复推理 · Repeated inference at a fixed shape

用 [`bound_inference`](../crates/xiyiml-gpu/examples/bound_inference.rs) 比较自定义残差图和脉冲读出图。它会逐次同步，核对输出，并列出上传、下载字节数和提交次数。

Run [`bound_inference`](../crates/xiyiml-gpu/examples/bound_inference.rs) to compare a custom residual graph with a spike readout graph. It synchronizes each iteration, checks the outputs and reports transfer bytes and submissions.

```sh
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example bound_inference
```

| 用法 / Usage | 数据流 / Data flow |
|---|---|
| `fast.bind_inference(&gx)?` | 绑定已有显存输入，输入只读。 / Bind a read-only input that already resides on the device. |
| `fast.bind_host(&first)?` | 创建可写的 F32 输入缓冲。后续批次用 `write_input` 更新。 / Allocate an F32 input slot. Use `write_input` for later batches. |
| `replay()?` | 在设备执行一次。后续调用可重用中间结果与输出缓冲。 / Run once on the device, reusing intermediate and output buffers. |
| `predict()?` / `classify()?` | 各自执行一次。前者读回全部输出，后者只读回每行一个类别编号。 / Each runs once and reads back either all outputs or one class ID per row. |
| `snapshot()?` / `into_output()?` | 保留当前结果的设备副本，或结束绑定取走最后一个输出。 / Copy the latest result on the GPU or consume the binding to take its output. |

```rust
let mut stream = fast.bind_host(&first)?;
let first_ids = stream.classify()?;
stream.write_input(&next)?;
let next_ids = stream.classify()?;

let mut resident = fast.bind_inference(&gx)?;
resident.replay()?;
let y = resident.into_output()?;
```

绑定要求所有节点在 GPU 上执行，输入形状必须固定。写入新输入后需再次计算才能取出结果。需要保存每一步的独立输出时可用 `fast.forward(&gx)?`。切换到训练前结束绑定。

Bindings require a device-only model and a fixed input shape. After writing a batch, run the model before taking the result. Use `fast.forward(&gx)?` for independently retained outputs. Drop the binding before training.

### 重放矩阵乘法 · Replaying matrix products

对固定的显存输入，绑定一次后可多次重放。输出空间会复用，`snapshot()?` 保留当前结果，`into_output()?` 取走最后的结果。左矩阵来自主机且每次变化时，用 `gpu.bind_matmul_host(&x, &right)?`。[矩阵测试](../crates/xiyiml-gpu/tests/gemm_stream.rs)

Bind fixed resident matrices once and reuse the output across replays. Use `snapshot()?` to preserve a result or `into_output()?` to take the final one. For a changing host-side left matrix, use `gpu.bind_matmul_host(&x, &right)?`.

```rust
let mut product = left.bind_matmul(&right)?;
product.replay()?;
let y = product.into_output()?;
```

## 整轮训练 · Training by epoch

以下示例使用随包的 SEMEION 数据。先划分训练和测试索引，每轮只打乱训练集。图像以每像素一字节存放，按索引组批时在设备上归一化。使用自定义数据时，可用 `gpu.samples(&features, &labels)?`。此处的 MLP 使用二维 F32 特征，`labels` 为每行一个类别索引。

This example splits the bundled SEMEION dataset and shuffles only the training indices. Images stay at one byte per pixel until the GPU gathers and normalizes a batch. For custom data use `GpuSamples::new(&gpu.upload(&features)?, &labels)?` with a rank-two F32 feature tensor and one class index per row.

```rust
use xiyiml::{DType, Result, datasets::semeion, nn::{Linear, Module}, optim::AdamConfig, random::Rng};
use xiyiml_gpu::{Gpu, GpuAdam, GpuMlp, GpuSamples};

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    let images = semeion()?;
    let data = GpuSamples::from_images(&gpu, &images)?;
    let mut order = Rng::new(429);
    let mut ids = (0..images.len()).collect::<Vec<_>>();
    order.shuffle(&mut ids);
    let test = ids.split_off(1274);
    let mut rng = Rng::new(731);
    let layers = [
        Linear::new(256, 256, true, &mut rng)?,
        Linear::new(256, 10, true, &mut rng)?,
    ];
    for layer in &layers {
        layer.to_dtype(DType::F32)?;
    }
    let model = GpuMlp::from_cpu(&gpu, &layers.each_ref())?;
    let mut opt = GpuAdam::new(model, AdamConfig {
        decoupled_weight_decay: true,
        weight_decay: 0.01,
        ..Default::default()
    })?;
    for _ in 0..10 {
        order.shuffle(&mut ids);
        let loss = opt.train_epoch(&data, &ids, 128)?;
        println!("steps={} loss={loss:.5}", opt.steps());
    }
    let preds = opt.model().predict_batches(&data, &test, 128)?.to_cpu()?.argmax(1)?;
    let labels = images.as_bytes().1;
    let correct = preds.iter().zip(&test).filter(|(p, i)| **p == usize::from(labels[**i])).count();
    println!("{correct}/{}", test.len());
    opt.model().copy_to(&layers.each_ref())
}
```

`train_epoch` 保留重复索引和最后一个不足整批的分组，返回按样本数加权的平均交叉熵。普通 SGD 调用 `model.train_epoch(&data, &ids, 128, 0.1)?`。`GpuAdam` 通过 `AdamConfig` 选择权重衰减模式和 AMSGrad，可用 `set_learning_rate` 调整学习率。矩估计保留在显存中，`into_model()` 丢弃优化器状态。`copy_to` 仅复制模型权重。

`train_epoch` preserves duplicate indices and the final partial batch. It returns sample-weighted mean cross entropy. For plain SGD use `model.train_epoch(&data, &ids, 128, 0.1)?`. Configure weight decay and AMSGrad through `AdamConfig`. Use `set_learning_rate` to change the rate without resetting moments. `into_model()` discards optimizer state. `copy_to` transfers only model parameters.

## GPU F32 自定义训练 · Custom GPU F32 training

`losses` 中的目标函数返回损失张量和各模型输出的梯度。以带忽略标签和标签平滑的交叉熵为例，先上传标签，再将已绑定的模型和设备输入交给 `step_with_loss`。类别索引使用整数，切勿先转为概率。默认采用标量归约。

Objectives in `losses` return the loss and gradients with respect to the model outputs. Upload integer labels once, then call `step_with_loss` on the bound model. This example uses the default scalar reduction.

```rust,ignore
use xiyiml_gpu::losses::{ClassOptions, ClassTargets, cross_entropy};

let labels = ClassTargets::new(&gpu, &[4, -100, 1], 5, Some(-100))?;
let options = ClassOptions { label_smoothing: 0.1, ..Default::default() };
let loss = model.step_with_loss(&[&input], 0.01, |outputs| {
    cross_entropy(&outputs[0], &labels, &options)
})?;
```

`Reduction::None` 返回逐项损失，并按这些项的和给出梯度。若要使用不同的目标权重，请在反传前同步调整梯度。直接用 `Target::Mse` 时要求目标与预测同形状，旧路径会尝试恢复有限的均值。需要广播与 PyTorch 极值行为时可用 `losses::mse_with_reduction`。

`Reduction::None` returns elementwise losses and the gradient of their sum. Adjust gradients consistently when changing objective weights. `Target::Mse` requires equal shapes and can recover a finite mean after intermediate overflow. Use `losses::mse_with_reduction` for broadcasting and PyTorch overflow behavior.

延迟层先调用 `materialize(&sample)?` 再绑定 GPU。单进程同步批归一化可以直接绑定。多进程训练时，各进程按相同顺序调用 `input.sync_batch_norm(&layer)?`，再调用返回对象的 `vjp(&grad)?`。主机集合通信只交换通道统计量，仿射参数梯度由训练器和其他参数一起同步。详见[设备接口与复现步骤](gpu-coverage.md)。

Materialize lazy layers before binding. Single-rank SyncBatchNorm binds directly. For multiple training ranks, call `input.sync_batch_norm(&layer)?` and the resulting sample’s `vjp(&grad)?` in the same order on all ranks. The host exchanges channel statistics. Synchronize the local affine gradients with the rest of the model. See [GPU APIs and reproduction](gpu-coverage.md).

## 词嵌入与序列分类 · Embeddings and sequence classification

[词元分类示例](../crates/xiyiml-gpu/examples/token_classifier.rs)把 `Embedding`、Transformer 编码层、时间平均和线性分类头组成一张图。它用固定种子的合成数据验证训练、短尾批次和 SafeTensors 重载。指定一个尚不存在的文件。

The [token classifier](../crates/xiyiml-gpu/examples/token_classifier.rs) combines an embedding, a Transformer encoder layer, temporal averaging and a linear head. The seeded synthetic task checks training, a partial last batch and SafeTensors reloads. Choose an unused path.

```powershell
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example token_classifier -- tokens.safetensors
```

- 单批推理可直接传 `model.predict(&ids)?`。复用显存时，调用 `let x = gpu.tokens(&ids)?` 后用 `model.forward(&x)?`。每个索引须为 0 至 16,777,216 之间的整数，且小于词表大小。上传按每项 4 字节存储，保留索引上界以便检查词表。
- 多轮训练使用二维 I64 输入和 `gpu.samples(&ids, &labels)?.batches(&order, batch_size)?`。普通嵌入保留原始轴并追加特征轴。`EmbeddingBag` 将每行归约为一个向量，忽略填充项，全填充行返回零。变长输入用 `GpuEmbedding::bag_offsets` 预传边界，再调用 `forward_bags` 和 `bag_grad`。求和模式支持逐样本权重。
- For a single batch use `model.predict(&ids)?`. To reuse resident IDs, call `let x = gpu.tokens(&ids)?`, then `model.forward(&x)?`. IDs must be integers in 0 through 16,777,216 and below the vocabulary size. Upload uses four bytes per ID and retains the upper bound for table checks.
- For multiple epochs use rank-two I64 inputs and `gpu.samples(&ids, &labels)?.batches(&order, batch_size)?`. Embedding appends a feature axis. EmbeddingBag reduces each row, excludes padding and returns zeros for all-padding rows. For packed input, prepare boundaries once with `GpuEmbedding::bag_offsets`, then call `forward_bags` and `bag_grad`. Sum bags accept per-sample weights.

## 批归一化与循环网络 · Batch normalization and recurrent networks

- F32 `Accelerated` 初次绑定时沿用各层的 CPU 模式。调用 `fast.eval()?` 进行验证，再用 `fast.train()?` 继续训练。切换保留设备权重、运行统计和随机流。Adam 借用模型期间请使用 `opt.eval()?` 和 `opt.train()?`。参见[模式切换与自定义算子约定](snn-gpu-graphs.md#切换训练与评估)。
- [批归一化](../crates/xiyiml-gpu/tests/batch_norm.rs)跟踪统计量时，训练模式下每次前向都会更新均值、方差和批次计数，包括 `predict`。评估时使用已保存的统计量。关闭跟踪后，两种模式均使用当前批次统计量，每通道至少需要两个值。
- [循环网络](../crates/xiyiml-gpu/tests/recurrent.rs)支持 `Rnn`、`Gru`、`Lstm` 及对应的 `Cell`。序列可用 `[T,I]`、`[B,T,I]` 或 `[T,B,I]`，批次轴由 `batch_first` 决定。多层训练支持层间 dropout。显式状态和打包序列提供一阶反传，稠密零初态图还支持 JVP 和 HVP。图中每次调用从零状态开始。对于批次在前的序列分类，可用 `graph.mean_dim(h, 1, false)?` 将输出归约为二维，再接分类层。
- 需要跨段传递状态时，用 `GpuRecurrent::from_cpu(&gpu, &layer)?` 加载参数。单向网络可将 `forward_with_state` 返回的状态作为下一段初态。反传时，将后一段的 `grad_initial` 传给前一段的 `vjp_with_state`。LSTM 的 `RecurrentState` 同时包含隐藏状态和记忆状态。

- An F32 `Accelerated` model inherits each layer’s CPU mode at binding. Call `fast.eval()?` for validation and `fast.train()?` to resume training. Device weights, running statistics and RNG streams survive the switch. While `AcceleratedAdam` borrows the model, use `opt.eval()?` and `opt.train()?`. See the [mode switch tests](../crates/xiyiml-gpu/tests/snn_modes_live.rs).
- With tracking enabled, [batch normalization](../crates/xiyiml-gpu/tests/batch_norm.rs) updates the running mean, variance and batch count on every training-mode forward, including calls to `predict`. Evaluation uses the saved statistics. With tracking disabled, both modes use batch statistics and need at least two values per channel.
- [Recurrent networks](../crates/xiyiml-gpu/tests/recurrent.rs) support `Rnn`, `Gru`, `Lstm` and their cell variants. Sequence inputs are `[T,I]`, `[B,T,I]` or `[T,B,I]`, depending on batching and `batch_first`. Stacked layers support interlayer dropout. Explicit and packed states support VJPs. Dense zero-state graphs also support JVPs and HVPs. Graph calls start from zero state. For batch-first classification, reduce the output to rank two with `graph.mean_dim(h, 1, false)?` before the classifier.
- For explicit state, load the layer with `GpuRecurrent::from_cpu(&gpu, &layer)?`. In a unidirectional network, pass the state returned by `forward_with_state` to the next chunk. For backward, pass the next chunk’s `grad_initial` to the previous chunk’s `vjp_with_state`. LSTM uses both hidden and cell tensors in `RecurrentState`.

## 注意力与反向传播 · Attention and backpropagation

[`MultiheadAttention`、`TransformerEncoderLayer` 和 `TransformerEncoder`](../crates/xiyiml-gpu/tests/transformer.rs) 可直接调用 `accelerate`。训练时可启用 dropout，并需为注意力概率预留显存。仅用于推理时，可在绑定前调用 CPU 模型的 `eval()`。自定义图可用 `graph.multihead_attention(q, k, v, &layer, causal)?` 接入交叉注意力或分组查询。用 `graph.decoder(target, memory, &decoder, true)?` 构建因果解码器，目标与编码器输出来自同一图的两个分支，序列长度可以不同。

Call `accelerate` directly on [`MultiheadAttention`, `TransformerEncoderLayer` or `TransformerEncoder`](../crates/xiyiml-gpu/tests/transformer.rs). Training supports dropout and retains attention probabilities. For an inference-only model, you can call `eval()` on the CPU model before binding. In custom graphs, use `graph.multihead_attention(q, k, v, &layer, causal)?` for cross-attention or grouped queries. Build a causal decoder with `graph.decoder(target, memory, &decoder, true)?`. Target and encoder memory are branches of the same graph and can have different sequence lengths.

`gpu.scaled_dot_product_attention(&q, &k, &v, true)?` 使用因果遮罩。输入形状依次为 `[..., M, D]`、`[..., N, D]`、`[..., N, V]`，输出形状为 `[..., M, V]`。前导维度可广播。使用 `scaled_dot_product_attention_with_options` 和 `xiyiml::nn::AttentionOptions` 设置缩放、因果偏移或分组查询。分块计算在线更新 softmax，无需分配完整注意力矩阵。使用 `gpu.scaled_dot_product_attention_backward(&q, &k, &v, &dy, options)?` 在设备上计算 `grad_query`、`grad_key` 和 `grad_value`。请沿用前向的 `options`，并传入形状与输出相同的上游梯度 `dy`。在训练图内用 `ForwardGraph::scaled_dot_product_attention_with_dropout` 传入显式随机层。

`gpu.scaled_dot_product_attention(&q, &k, &v, true)?` applies a causal mask to inputs of shapes `[..., M, D]`, `[..., N, D]` and `[..., N, V]`. Leading dimensions broadcast and the result has shape `[..., M, V]`. Use `scaled_dot_product_attention_with_options` with `xiyiml::nn::AttentionOptions` for scaling, causal offsets or grouped queries. Tiled online softmax avoids a full score matrix. Use `gpu.scaled_dot_product_attention_backward(&q, &k, &v, &dy, options)?` to compute `grad_query`, `grad_key` and `grad_value` on the device. Reuse the forward options and pass an upstream gradient `dy` with the output shape. For training with dropout, pass a dropout layer to `ForwardGraph::scaled_dot_product_attention_with_dropout`.

[外部掩码](../crates/xiyiml-gpu/tests/attention_mask.rs)可使用 Bool（true 保留）或 F32 加性偏置（负无穷屏蔽）。在自定义图调用 `graph.scaled_dot_product_attention_masked(q, k, v, &mask, options)?` 时复制常量掩码，编译时上传。掩码需能广播到注意力分数形状，完全屏蔽的行输出为零。独立设备接口可复用同一份掩码。

A [constant mask](../crates/xiyiml-gpu/tests/attention_mask.rs) can be boolean (true keeps a key) or an additive FP32 bias (negative infinity blocks a key). The graph method snapshots it and uploads it at compilation. It must broadcast to the score shape. Fully masked rows produce zeros. Both paths differentiate only Q, K and V. Reuse a standalone device mask as follows.

```rust
let bias = gpu.upload_attention_mask(&mask)?;
let y = gpu.scaled_dot_product_attention_masked(&q, &k, &v, &bias, options)?;
let grads = gpu.scaled_dot_product_attention_masked_backward(
    &q, &k, &v, &bias, &dy, options,
)?;
```

当三个拆头结果只用于同一次注意力计算，且头数、批次布局一致时，图编译器可直接访问投影结果并写出合并后的布局。前向和反向各省去四次转置。分支共享中间结果时保留原布局。

When three head splits feed only one attention operation with matching head counts and batch layouts, the graph can read projected tensors and write merged results directly. This avoids four transposes in each direction. Shared intermediate results keep their original layout.

### Mamba3 基础算子 · Mamba3 primitives

[设备算子和反向测试](../crates/xiyiml-gpu/tests/mamba.rs)覆盖 `heavy_tail_activation`、`mamba3_angles`、`mamba3_coefficients` 和 `mamba3_rotary`。可用同名图方法训练，也可在 `GpuTensor` 上调用对应的 `_vjp` 方法。角度计算接受可选初态，旋转支持交错配对与 MIMO 半区配对。

[Device and gradient tests](../crates/xiyiml-gpu/tests/mamba.rs) cover `heavy_tail_activation`, `mamba3_angles`, `mamba3_coefficients` and `mamba3_rotary`. Use the same names in a graph or call each `GpuTensor` operation's `_vjp` method. Angles accept an optional prior. Rotary pairs can be interleaved or split across halves for MIMO.

### Mamba3、变长序列与在线训练 · Mamba3, variable lengths and online training

- [完整层](../crates/xiyiml-gpu/tests/mamba_layer.rs)可用 `GpuMamba3::from_cpu(&gpu, &layer)?`，也可以直接加入训练图。支持 SISO、MIMO、分组、旋转编码和可选输出归一化。`step` 和 `forward_sequence` 传递显式状态。`vjp` 以检查点重算稠密序列的输入、参数和初态梯度。连续分段用 `forward_packed` 加偏移，时间优先的压缩批次用 `forward_packed_sequence`。分别用 `vjp_packed` 和 `vjp_packed_sequence` 反传，首末状态沿用原始样本顺序。
- [Full layer](../crates/xiyiml-gpu/tests/mamba_layer.rs) via `GpuMamba3::from_cpu(&gpu, &layer)?` or a training graph. SISO, MIMO, groups, rotary encoding and optional output normalization are supported. Use `step` and `forward_sequence` for streaming and `vjp` for checkpointed dense input, parameter and initial state gradients. Use `forward_packed` and `vjp_packed` with contiguous offsets, or `forward_packed_sequence` and `vjp_packed_sequence` with compact time-major rows. State lists follow the original sample order.
- 双精度变长训练使用 `GpuRecurrent64::from_cpu(&gpu, &layer)?` 和 `gpu.upload_packed_f64(&packed)?`。同一实例可切换批次及序列长度，`forward_packed` 与 `vjp_packed` 支持双向、多层和投影 LSTM。初末状态按原样本顺序，数据与其种子按打包顺序。独立实例持有参数快照。若 CPU 参数有变动，需要重新上传。固定形状的 `bind_recurrent_f64` 仍保留给需要显式图或高阶导数的场景。参见[动态序列与梯度](../crates/xiyiml-gpu/tests/packed_recurrent64.rs)。
- For F64 variable-length batches, pair `GpuRecurrent64` with `upload_packed_f64`. The explicit state API accepts changing batch and time dimensions. Recreate the device snapshot after replacing CPU weights.
- [变长 RNN、GRU、LSTM](../crates/xiyiml-gpu/tests/packed_recurrent.rs)用 `let seq = gpu.upload_packed(&packed)?;` 一次上传有效行和排序信息。`GpuRecurrent::forward_packed` 和 `vjp_packed` 直接在压缩布局计算。初态和末态按原样本顺序，输出种子按压缩行排列。相同布局下可用 `seq.with_data(new_data)?` 替换输入。
- [Packed RNN, GRU and LSTM](../crates/xiyiml-gpu/tests/packed_recurrent.rs) use `gpu.upload_packed(&packed)?` to upload valid rows and metadata. `GpuRecurrent::forward_packed` and `vjp_packed` operate on that layout. Initial and final states use the original batch order. Output seeds follow packed rows. Reuse the layout with `seq.with_data(new_data)?`.
- [在线 FPTT](../crates/xiyiml-gpu/tests/placement_online.rs)可用 `let mut online = model.fptt(alpha, lr)?;` 绑定已加速的自定义图。调用 `online.train(&batches)?`，每项是设备输入与 `Target`。支持 SGD、均方误差或分类交叉熵。显式流状态用 `GpuFptt::train`，回调仅记录设备计算，返回标量损失、新状态和未加正则项的各参数梯度。仅训练步推进状态，探测步丢弃返回状态。每段在设备保留参数和均值的备份，结束时读回 4 字节检查结果。非有限更新回滚这一段的参数和均值。回调须避免外部副作用。图适配器排除随机层和带运行统计的归一化。
- [Online FPTT](../crates/xiyiml-gpu/tests/placement_online.rs) binds an accelerated graph with `model.fptt(alpha, lr)?`. Pass pairs of device inputs and `Target` to `online.train(&batches)?`. It uses SGD with MSE or classification cross entropy. For explicit state use `GpuFptt::train`. Its device-only callback returns a scalar loss, next state and unregularized gradients. Only train steps advance state. A device backup of parameters and averages enables rollback on nonfinite updates, with a four-byte check per sequence. Avoid external side effects in callbacks. The graph adapter excludes stochastic layers and normalization with running statistics.

### 分数最大池化 · Fractional max pooling

将 `FractionalMaxPool2d` 或 `FractionalMaxPool3d` 放入图，随机采样状态随每次执行更新。重复使用同一实例时共享这条随机流。`sync_to_cpu()` 可同步状态。若需指定采样值并检查索引，可参考[池化测试](../crates/xiyiml-gpu/tests/pooling.rs)。

Add `FractionalMaxPool2d` or `FractionalMaxPool3d` to the graph. Each execution advances device sampling, and repeated uses of one layer share a stream. Use `sync_to_cpu()` to copy its state back. The [pooling tests](../crates/xiyiml-gpu/tests/pooling.rs) also show how to supply samples and inspect indices.

## 脉冲响应模型 · Spike response model

用 `GpuSrm::from_cpu(&gpu, &cell)?` 导入 SRM。调用 `multi_step_with_state` 可传递跨段状态，`spikes_vjp` 和 `spike_rate_vjp` 支持序列与发放率反传。输入响应、复位和动态阈值三个核均可求导。参见[分段反传与不应期测试](../crates/xiyiml-gpu/tests/srm.rs)。

Import an SRM with `GpuSrm::from_cpu(&gpu, &cell)?`. Carry state between chunks with `multi_step_with_state`. Use `spikes_vjp` or `spike_rate_vjp` for sequence or rate gradients, including the input response, reset and threshold kernels. See the [chunked backpropagation and refractory tests](../crates/xiyiml-gpu/tests/srm.rs).

## 事件输入与突触学习 · Event inputs and synaptic learning

- [事件分帧](../crates/xiyiml-gpu/tests/events.rs)使用 `gpu.upload_events(&stream, mode)?`。CPU 根据 `Binning` 分桶，每个事件只上传一个 u32 索引，GPU 累加为 `[T,2,H,W]` 的 F32 极性帧。分辨率和帧数相同的流可用 `upload_event_batch` 组为 `[B,T,2,H,W]`。若下一层要求时间在前，先调用 `transpose(0, 1)?`。
- 已有二值 `PackedSpikes` 时，用 `gpu.upload_spikes(&bits)?` 保持按位压缩。用 `gpu.spike_linear(&layer)?` 一次加载 `SpikeLinear`，再用 `forward(&packed)?` 直接投影。需要稠密输入时用 `packed.unpack()?` 在 GPU 展开。压缩投影仅支持推理。
- [局部学习](../crates/xiyiml-gpu/tests/plasticity.rs)用 `GpuStdp::linear(&weight, config)?` 创建稠密突触。单步用 `train_step`，整段用 `train_sequence`，突触前后输入分别为 `[T,B,I]` 和 `[T,B,O]`。普通 STDP 的奖励传 `None`，MSTDP 和 MSTDPET 需要标量、`[B]`、`[T,1]` 或 `[T,B]` 奖励。更新后用 `weight()` 取得新权重，独立序列间用 `reset()` 清除迹。局部更新不会自动写回原模型。

- For [event framing](../crates/xiyiml-gpu/tests/events.rs), call `gpu.upload_events(&stream, mode)?`. The CPU uses `Binning` to send one u32 index per event. The GPU accumulates FP32 polarity frames of shape `[T,2,H,W]`. Use `upload_event_batch` for streams with matching resolution and frame count. The result is `[B,T,2,H,W]`. Call `transpose(0, 1)?` for time-first layers.
- Upload binary `PackedSpikes` with `gpu.upload_spikes(&bits)?` to preserve bit packing. Load `SpikeLinear` once with `gpu.spike_linear(&layer)?` and call `forward(&packed)?` to project the bits directly. Use `packed.unpack()?` for dense GPU inputs. Packed projection supports inference only.
- For [local learning](../crates/xiyiml-gpu/tests/plasticity.rs), create dense synapses with `GpuStdp::linear(&weight, config)?`. Use `train_step` for one frame or `train_sequence` for pre- and postsynaptic inputs of shape `[T,B,I]` and `[T,B,O]`. Pass `None` for STDP. MSTDP and MSTDPET require a scalar, `[B]`, `[T,1]` or `[T,B]` reward. Retrieve updated weights with `weight()` and clear traces between independent sequences with `reset()`. Local updates leave the original model unchanged.

### 卷积突触 · Convolutional synapses

`GpuStdp::from_conv(&layer, config)?` 从一至三维非转置卷积读取参数和权重。也可用 `GpuStdp::conv` 指定几何参数。序列按 `[T, B, C, ...]` 排列。使用 `single_step_with_state` 延续状态。训练完成后用 `layer.weight = learner.weight().clone();` 将新权重接回设备卷积层。参见[分组、膨胀、填充及奖励测试](../crates/xiyiml-gpu/tests/plasticity.rs)。

`GpuStdp::from_conv(&layer, config)?` reads weights and geometry from a regular 1D, 2D or 3D convolution. Use `GpuStdp::conv` to specify the geometry directly. Sequences are `[T, B, C, ...]`. Carry state with `single_step_with_state`. After learning, use `layer.weight = learner.weight().clone();` to reuse the weights in the device convolution. See the [groups, dilation, padding and reward tests](../crates/xiyiml-gpu/tests/plasticity.rs).

## 显存中的脉冲投影 · Resident spike projection

`neuron.packed_forward(&input, initial)?` 对 `[T, ..., F]` 电流返回显存中的按位脉冲和最终电压。若下一层是 `let op = gpu.spike_linear(&layer)?`，用 `op.forward_neuron(&neuron, &input, initial)?` 可在一次提交中完成扫描和线性投影。脉冲不经过 CPU，也无需先展开成 F32。投影权重在创建快照时转置一次，训练更新后需重建快照。

`neuron.packed_forward(&input, initial)?` returns device-resident packed spikes and final voltage for `[T, ..., F]` currents. For a projection created with `let op = gpu.spike_linear(&layer)?`, use `op.forward_neuron(&neuron, &input, initial)?` to scan and project in one submission. Spikes stay on the GPU in packed form. The snapshot transposes weights once. Rebuild it after training updates.

[本机比较不同发放率 / Compare firing rates locally](../crates/xiyiml-gpu/examples/spike_projection.rs)

```powershell
cargo run --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example spike_projection
```

## 脉冲读回 · Spike readback

若下一层在 GPU 上，使用 `spikes` 保留完整序列，或使用 `spike_rate` 直接计算平均发放率。需要把二值脉冲带回 CPU 时，`packed_spikes` 在设备上按位打包，并与末帧电压一起读回。每帧在设备端按 32 位对齐，CPU 返回的 `PackedSpikes` 在帧间没有填充。每帧通道数为 32 的倍数时，脉冲部分传输量为 F32 的 1/32。输入电流和末帧电压仍为 F32。

Use `spikes` to keep a full sequence on the GPU or `spike_rate` for its mean firing rate. For CPU consumers, `packed_spikes` packs binary spikes on the device and downloads them together with the final voltage. Frames are word-aligned on the GPU. The returned CPU `PackedSpikes` has no inter-frame padding. For frame widths divisible by 32, the spike transfer uses 1/32 of the F32 raster size. Input currents and final voltage remain F32.

```rust
use xiyiml::{Result, Tensor};
use xiyiml_gpu::{Dynamics, Gpu};

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = Tensor::from_f32_values(vec![0.75; 32 * 128], vec![32, 128])?;
    let dynamics = Dynamics::Lif { tau: 2.0, decay_input: false };
    let (bits, voltage) = gpu.packed_spikes(
        &gpu.upload(&x)?, None, dynamics, Default::default(),
    )?;
    assert_eq!(bits.bytes().len(), 512);
    assert_eq!(voltage.shape(), [128]);
    let seed = Tensor::from_f32_values(vec![1.; 32 * 128], vec![32, 128])?;
    let gradients = gpu.spikes_vjp(
        &gpu.upload(&x)?, None, dynamics, Default::default(), &gpu.upload(&seed)?, None,
    )?;
    assert_eq!(gradients.grad_input.shape(), &[32, 128]);
    assert_eq!(gradients.grad_initial.shape(), &[128]);
    println!("spikes={}", bits.count());
    Ok(())
}
```

神经元参数固定时，`spikes_vjp` 在一次调度中完成前向计算和时间反向传播。上面的全 1 梯度对应所有脉冲之和。返回值包含脉冲、末帧电压、输入梯度和初态梯度。分段求导时，把后一段的 `grad_initial` 作为前一段的最后一个参数传入。支持 18 种替代梯度及 `detach_reset`。`GpuNeuron::from_cpu` 可复用已有神经元的配置。对发放率使用 `spike_rate_vjp`，对可训练标量可用 `step` 更新。该接口需要显式传入上游梯度。

For fixed neuron parameters, `spikes_vjp` runs forward and backpropagation through time in one dispatch. The all-ones seed differentiates the sum of spikes. It returns spikes, final voltage, input gradients and initial-state gradients. For chunked sequences, pass the next chunk’s `grad_initial` as the last argument for the preceding chunk. The explicit gradient API supports 18 surrogates and `detach_reset`. Use `GpuNeuron::from_cpu` to reuse the CPU cell configuration, `spike_rate_vjp` for rate gradients and `step` to update a trainable scalar.

## 计算与精度 · Execution and precision

- `Gpu::new()` 优先选独显，`Gpu::matching("3050")` 按名称筛选。找不到设备时返回错误。此接口排除软件适配器。
- `upload` 显式接收 F32 张量，支持非连续视图。`reshape` 只改变形状，`matmul` 支持向量、矩阵与最多八个广播批次轴。`bmm` 要求两个三维张量的批次数相同。张量需非空，受设备缓冲区和工作组上限约束。
- `GpuMlp` 接收一个或多个独立的 F32 `Linear` 层，隐藏层使用 ReLU，输出层返回原始值。初始化时复制权重、偏置和可训练标记。禁止共享参数。`GpuMlp::step` 和 `GpuAdam::step` 均支持 `Target::Classes` 或 `Target::Resident` 的平均交叉熵或 `Target::Mse` 的全元素均方误差。重复使用固定批量时会复用中间缓冲区，`clear_cache()` 可释放模型缓存。
- `step` 在一次提交中完成前向、反向和参数更新，返回更新前的标量损失。上传和读回不会连接 CPU 自动求导图。使用 `copy_to` 后可按原模型的参数名保存 SafeTensors。
- `spikes` 和 `spike_rate` 对 `[时间, ...]` 稠密电流执行 IF/LIF 推理，支持硬重置、软重置、输入衰减和跨批次电压。前者输出全部脉冲，后者仅输出时间平均发放率。两者都返回末帧电压。更多神经元模型使用 `GpuNeuron`。
- GPU 使用 F32 累加。CPU 的默认 Linear 累加策略保持不变。浮点舍入可能改变接近阈值的脉冲，实际模型需单独验证。

- `Gpu::new()` prefers discrete hardware. `Gpu::matching("3050")` filters by name. Missing hardware returns an error. Software adapters are excluded.
- `upload` takes F32 tensors, including noncontiguous views. `reshape` shares storage and `matmul` accepts vectors, matrices and up to eight broadcast batch axes. `bmm` requires rank-three inputs with equal batch sizes. Nonempty tensors must fit the device's buffer and dispatch limits.
- `GpuMlp` snapshots independent F32 Linear layers, biases and trainable flags. Hidden layers use ReLU. The last layer returns raw outputs. Both `GpuMlp::step` and `GpuAdam::step` support mean cross entropy for `Target::Classes` or `Target::Resident` and elementwise mean squared error for `Target::Mse`. Repeated fixed-size batches reuse intermediate storage. Use `clear_cache()` to release model caches.
- `step` submits forward, backward and updates together and returns the pre-update loss. Transfers detach the CPU autograd graph. Call `copy_to` before exporting the CPU model with its original SafeTensors names.
- `spikes` and `spike_rate` run dense IF/LIF inference on `[time, ...]` currents with hard or soft resets, optional input decay and streaming state. They return the spike raster or mean firing rate plus final voltage. Use `GpuNeuron` for additional neuron models.
- The GPU accumulates in F32. Rounding differences near a threshold can affect spike decisions. Verify the target model.

### CPU 矩阵累加精度 · CPU matrix accumulation

CPU 的 `Tensor::matmul` 对 F32 输入默认使用 F64 累加。大矩阵和批量矩阵可在当前线程的闭包内选择 F32 累加，使用单精度分块和向量化内核。此选项独立于 `with_linear_precision`。小矩阵回退和数值反向仍使用宽累加。返回值为 F32，舍入、溢出和阈值附近的发放可能发生变化。[数值与缓存测试](../tests/matmul_balance.rs)

For F32 inputs, CPU `Tensor::matmul` defaults to F64 accumulation. The scope below opts into single-precision panels for eligible matrix and batched products on this thread. Small fallback products and numerical backward retain wider accumulation. This policy is independent of `with_linear_precision`. The output stays F32. Check rounding, overflow and threshold crossings on your own data.

```rust
use xiyiml::cpu::{MatmulPrecision, with_matmul_precision};

let reference = a.matmul(&b)?;
let candidate = with_matmul_precision(MatmulPrecision::Float32, || a.matmul(&b))?;
```


## 共享存储、更新与低精度矩阵

默认模式 `InplaceMode::Isolated` 保持旧行为，`x.relu_()?` 只替换当前句柄的值。希望同一存储上的克隆、连续视图以及已录制的输入绑定都看到后续写入时，可以在创建张量前统一选择共享模式。

```rust
use xiyiml::{DType, Result, Tensor};
use xiyiml_gpu::{Gpu, InplaceMode};

fn example(gpu: &Gpu) -> Result<()> {
    let shared = gpu.with_inplace_mode(InplaceMode::Shared);
    let mut x = shared.upload(&Tensor::full(&[2, 2], -1., DType::F32)?)?;
    let view = x.reshape(&[4])?;
    x.relu_()?;
    assert_eq!(view.to_cpu()?.data(), [0.; 4]);
    Ok(())
}
```

- 新句柄复用原设备、队列与管线。原句柄创建的张量保持原设置。已有 F32 或 F64 浮点张量可用 `x.set_inplace_mode(InplaceMode::Shared)` 单独切换，之后创建的视图继承设置。共享模式覆盖激活及 `add_`、`sub_`、`mul_`、`div_`、`scale_`、`fill_` 和 `zero_`。ReLU 和填充直接写入，其他操作可以使用临时缓冲区。
- 只更新一次时仍可使用 `x.copy_(&source)?` 或 `x.update_shared(|t| t.relu_())?`。写回要求同设备、同形状、同精度的连续浮点存储。按队列顺序更新会改变被引用的输入。请等待依赖旧值的反传完成，避免在计算图中途改写保存的张量。参见[共享写入验证](../crates/xiyiml-gpu/tests/shared_updates.rs)。
- [混合精度训练](gpu-precision.md)支持 F16 和 BF16 计算策略、F32 主权重及损失缩放。[分组优化器](gpu-optimizers.md)支持 F32、F64 模型按名称分组及张量列表按索引分组。模型用 `save_checkpoint`，列表用 `save_tensor_checkpoint`，均可将权重、优化器和调度器存为一份检查点。
- `GpuMomentum::new(&parameters, config)?` 接受同一设备上的独立 F32 或 F64 张量，配置使用 `xiyiml::optim::SgdConfig`。`step` 接受按参数排列的可选梯度，`None` 会跳过对应权重和动量。`step_checked` 先核对有限性。F32 模型还可以用 `Accelerated::momentum` 和 `apply_momentum_gradients`。更新直接写回绑定参数。优化器的 `save`、`load` 只管理优化器状态，模型权重和训练进度需分别保存。[示例及验证](../crates/xiyiml-gpu/tests/momentum.rs)
- `xiyiml_gpu::quantization` 接受二维打包 FP8 或 FP4 和对应缩放表，提供 `quantize_tensor`、`quantize_tensor_dual`、`scaled_mm`、`scaled_addmm` 和沿 K 轴分段的 `scaled_grouped_mm`。矩阵用 F32 累加，选择 F16 或 BF16 时执行相应的数值舍入，设备张量仍以 F32 存储。打包矩阵和缩放表作为常量，偏置、加数有独立 VJP 接口。核对可用布局和选项请参考[量化测试](../crates/xiyiml-gpu/tests/quantization.rs)。
