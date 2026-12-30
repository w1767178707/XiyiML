# 使用原生 CUDA BF16 训练卷积和分支模型

`xiyiml_gpu::NativeBf16Model` 可以导入 `nn::Sequential`、实现 `forward_graph()` 的自定义模块，以及直接构造的 `nn::ForwardGraph`。支持单输入、单输出的前馈计算图。一个模型使用一个独立 CUDA 工作进程，参数、激活、梯度、优化器状态和当前批次驻留在显存中。原有单层接口 `NativeBf16Linear` 仍可用。

只指定可信的本地可执行文件。请用以下命令构建 XBF6 工作进程，启用分组矩阵内核、卷积舍入修正和执行路径查询。旧版 XBF5 仍可用于已有的分组卷积、共享参数和训练断点，但不含这些修正。XBF4 仍支持普通卷积、分支、优化器切换和权重快照。旧版 XBF3 可继续处理顺序稠密网络的 SGD，XBF1 仅支持单个无偏置、无激活矩阵。常规 `Gpu::new()` 和 `accelerate16` 接口仍使用 Vulkan 后端。

## 构建和验证

准备提供 BF16 Tensor Core 的 NVIDIA GPU、匹配的驱动、含 `nvcc` 的 CUDA Toolkit 和 C++17 主机编译器。Windows 可用带 x64 C++ 工具的 Visual Studio。构建脚本只使用 Python 标准库，默认生成面向 SM 80 的代码。下例在仓库根目录为 SM 86 构建，也会检查前向、输入反传和权重反传三个内核的原生 BF16 指令。

```powershell
python -B tools/build_native_bf16.py --sm 86 --sass target/worker.sass
$env:XIYIML_BF16_WORKER = (Resolve-Path target/xiyi-bf16-worker.exe).Path
cargo test --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --test native_bf16 --test native_bf16_graph --test native_bf16_resume -- --include-ignored --test-threads=1 --nocapture
```

将 `--sm` 设为实际设备的计算能力，省略小数点。`--sass` 需要 `cuobjdump`，适用于使用 `HMMA.*.F32.BF16` 助记符的架构。只构建时可省略该选项。可用 `--output` 指定目标路径。Linux 默认文件名为 `target/xiyi-bf16-worker`。测试从 `XIYIML_BF16_WORKER` 读取路径，应用程序直接传入路径。无需在启动主程序时加载 CUDA 动态库或更改 Cargo 默认依赖。

## 运行示例

在构建工作进程的终端中运行以下示例。命令行参数省略时从 `XIYIML_BF16_WORKER` 读取路径。

```powershell
cargo run --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example train_bf16_graph -- "$env:XIYIML_BF16_WORKER" --gradients
cargo run --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example train_bf16_model -- "$env:XIYIML_BF16_WORKER"
cargo run --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example train_bf16 -- "$env:XIYIML_BF16_WORKER"
```

[卷积分支示例](../crates/xiyiml-gpu/examples/train_bf16_graph.rs)将卷积特征分成两路，一路经过 ReLU，另一路直接参与相加。展平后用线性层做回归。可选的 `--gradients` 打印第一次更新前的输入、权重和偏置梯度。

[双层示例](../crates/xiyiml-gpu/examples/train_bf16_model.rs)用带偏置的两层 Linear 和 ReLU 拟合绝对值。[单层示例](../crates/xiyiml-gpu/examples/train_bf16.rs)拟合两个线性输出。

## 分支图与优化器

下例假设 `conv` 和 `head` 分别是已创建的 `nn::Conv2d` 和 `nn::Linear`，输入为 NCHW 张量。默认初始化的模型可以在导入前通过 `Module::to_dtype` 转为 F32。

```rust
use xiyiml::{DType, nn::{self, Module}};
use xiyiml_gpu::{NativeBf16Model, NativeBf16Optimizer};

conv.to_dtype(DType::F32)?;
head.to_dtype(DType::F32)?;
let flatten = nn::Flatten::default();
let graph = nn::ForwardGraph::build(|g, x| {
    let a = g.apply(x, &conv)?;
    let b = g.apply(a, &nn::Relu)?;
    let merged = g.add(a, b)?;
    let flat = g.apply(merged, &flatten)?;
    g.apply(flat, &head)
})?;
let mut net = NativeBf16Model::from_graph(worker, &graph)?;
net.set_optimizer(NativeBf16Optimizer::adamw(0.01))?;
let expected = net.output_shape(&input.shape())?;
assert_eq!(target.shape(), expected);
net.bind(input, target)?;
let loss = net.train_steps(32, 0.001)?;
```

- 支持 `Conv2d`，允许各轴设置不同的步幅、零填充和膨胀率。外部特征按 NCHW，权重按 OIHW。普通卷积把卷积窗口展开为 BF16 矩阵。无填充、步幅为 1 的 1×1 卷积可直接计算。反向复用窗口缓冲，并以 F32 对重叠的输入梯度求和。较大的卷积可能需要较多临时显存。
- 分组卷积使用 `nn::Conv2dConfig { in_channels: 6, out_channels: 8, groups: 2, ..Default::default() }`。输入和输出通道数都须能被组数整除。权重形状为 `[out, in/groups, kh, kw]`。`groups == in_channels` 可做逐通道卷积，输出通道数允许为输入通道数的整数倍。每组的前向和反传均独立计算。
- 在 `bind` 之后调用 `let kernels = gpu.layer_kernels()?;`，按 `snapshot()` 的层顺序查询实际路径。结果为 `NativeBf16Kernel::TensorCore` 或 `NativeBf16Kernel::DirectConv2d`。查询不执行训练，也不下载参数。换输入尺寸后可能选择不同路径。
- 非逐通道的分组卷积在每组输出通道数为 16 的倍数、每组卷积窗口至少包含 16 个元素且工作区足够时，使用 BF16 Tensor Core 分块。每组输入独立补齐，输出不跨组。满足对齐条件的单位步幅、无填充 1×1 卷积可直接读取原矩阵。其余分组矩阵路径使用 BF16 窗口缓存和一个共享的 F32 反向工作区，新增空间在整个批次内合计最多 64 MiB。这一预算不含模型、激活或普通卷积的空间。逐通道、未对齐的输出通道或超出预算的组使用直接卷积，无窗口缓存。
- 支持同形状的 `add`、`sub` 和 `mul`。分支可以多次使用同一中间值。每个参数只允许出现在一个投影节点中。卷积后接 Linear 时先按第 1 维开始展平。支持 `nn::Flatten::default()` 和 `flatten(1, -1)` 对应的计算图操作。
- 默认使用 SGD。可选择 `NativeBf16Optimizer::Momentum { momentum: 0.9 }`、`NativeBf16Optimizer::adam()` 和 `NativeBf16Optimizer::adamw(weight_decay)`，也可以显式设置 Adam 或 AdamW 的两个 beta 和 epsilon。AdamW 使用解耦权重衰减。动量和矩估计为 F32，更新后的参数舍入为 BF16。
- 调用 `set_optimizer` 即使指定同一配置也会清空历史并重置 `steps()`。仅变更学习率时把新值传给下一次训练即可。重新绑定输入保留历史。数值失败会回滚本次调用的参数、矩估计和计数器。

## 使用现有模型

```rust
use std::path::Path;
use xiyiml::{nn, Result, Tensor};
use xiyiml_gpu::{NativeBf16Layer, NativeBf16Model};

fn train<M: nn::Module + 'static>(
    worker: &Path, model: &M, input: &Tensor, target: &Tensor,
) -> Result<Vec<NativeBf16Layer>> {
    let mut gpu = NativeBf16Model::new(worker, model)?;
    gpu.bind(input, target)?;
    let loss = gpu.train_steps(32, 0.01)?;
    println!("MSE before update 32: {loss}");
    gpu.snapshot()
}
```

- 每次只训练一个新批次时，可用 `let loss = gpu.train_batch(input, target, 0.01)?;` 完成绑定和一次更新。无效的学习率、形状或数据不会替换已绑定的批次。要在同一批数据上连续训练，使用上面的 `bind` 和 `train_steps`。
- 用构建脚本重建工作进程后，首次连续训练至少 8 步时自动录制单步 CUDA Graph。相同学习率和相同执行形状可重用录制结果，即使批次内容已经更换。执行形状改变会重建批次。改变学习率后，短调用直接执行，长调用按新学习率重新录制。整个调用仍使用同一份更新前快照，任一步出现非有限值会回滚该次调用。手工编译需设置 `nvcc --default-stream per-thread`。
- 支持嵌套 `Sequential`、`Linear`、`LinearRelu`、`Identity`、`Relu`、`Tanh` 和 `Sigmoid`。只有投影结果未被其他分支使用时才将其与紧随的激活融合。导入模型时不支持的层会返回错误。
- 参数独立复制到设备。通过 `new` 或 `on_device` 导入模块时，读取每个权重和偏置当时的 `requires_grad`。冻结某层权重后，反向计算仍能通过它向前面的层传播梯度。冻结所有参数时，权重和偏置保持不变。如果用 `Linear::from_weights` 组装模型，普通张量通常默认冻结。导入前可调用 `linear.weight.set_requires_grad(true)?` 启用权重训练，并按需为偏置单独开启。导入后原模型与设备副本互不更新。输入模型仅接受 F32 或 BF16 参数。用 `NativeBf16Model::on_device(worker, 1, model)?` 指定其他 CUDA 设备。
- 也可使用 `NativeBf16Layer::new(weight, Some(bias)).with_activation(NativeBf16Activation::Relu)` 构造一层，将有序层列表传给 `NativeBf16Model::from_layers(worker, &layers)?`。显式构造的层默认训练权重及提供的偏置，可通过 `layer.train_weight = false;` 或 `layer.train_bias = false;` 冻结相应参数。旧的 `NativeBf16Linear` 接口默认训练传入的权重。偏置长度等于该层输出宽度。每一层的输出宽度须等于下一层的输入宽度。
- `gradients()?` 返回当前 MSE、输出、输入梯度和按前向顺序排列的 `parameter_gradients`。每个成员的 `weight` 和 `bias` 对应权重梯度与偏置梯度。此处可查看包含冻结参数在内的全部导数。仅在执行训练更新时跳过冻结参数的梯度计算和更新。
- 使用 `let saved = gpu.snapshot()?;` 取回按图顺序排列的 BF16 参数。用相同结构构造实例后调用 `gpu.load_parameters(&saved)?;` 加载权重和偏置，保留当前图和训练标志，重置优化器历史。快照不含分支连接、卷积配置或优化器历史。仅可用 `from_layers` 重建纯稠密链式模型，卷积或分支模型需要保留原始建图代码。

## 复用参数与断点续训

同一层可以在图中反复使用。也可在构造层时传入同一权重或偏置的 `clone()`，另一项仍可独立。每个共享参数只上传一次，反传按图的逆序累加梯度，每步更新一次。梯度和参数快照中重复位置指向同一张量，按 `id()` 去重即可。共享张量的训练标志必须一致。仅共享底层存储的不同视图会被拒绝。

以下命令首次运行时会创建断点。再次运行读取同一文件，保留 AdamW 历史并继续训练 32 步。工作进程路径由 `XIYIML_BF16_WORKER` 指定，或放在 `--checkpoint` 前面。

```powershell
cargo run --manifest-path crates/xiyiml-gpu/Cargo.toml --example train_bf16_graph -- --checkpoint graph.safetensors
```

断点保存 BF16 参数、训练掩码与共享关系、优化器配置、F32 动量或一二阶矩、已成功更新的步数。加载时校验内容、图结构和参数布局，保留当前批次并使旧 CUDA Graph 失效。跨进程恢复需用相同结构建模，重新绑定批次。学习率由每次调用传入，数据位置和外部随机数状态由调用者管理。加载后调用 `set_optimizer` 会重置历史。

可选用 `.safetensors` 文件，或用 `let bytes = model.checkpoint()?;` 和 `model.restore_checkpoint(&bytes)?;` 在内存中保存和恢复。单层兼容接口可经 `model_mut()` 使用这些方法。

## 单层兼容接口

```rust
use std::path::Path;
use xiyiml::{Result, Tensor};
use xiyiml_gpu::NativeBf16Linear;

fn train(worker: &Path, w: &Tensor, x: &Tensor, target: &Tensor) -> Result<Tensor> {
    let mut model = NativeBf16Linear::new(worker, w)?;
    println!("CUDA {}", model.device_name());
    model.bind(x, target)?;
    let first = model.step(0.01)?;
    let last = model.train_steps(15, 0.01)?;
    let pass = model.gradients()?;
    println!("first {first}, last {last}, after updates {}", pass.loss);
    model.weight()
}
```

- 权重形状为 `[输出宽度, 输入宽度]`。若权重为 `[19,31]`，输入可为 `[2,17,31]`，目标应为 `[2,17,19]`。可传入一维向量。输入和目标所有前导轴需逐一匹配，内部将其展平为行。只接受非空、有限的 F32 或 BF16 CPU 张量。F32 输入、目标、权重均先舍入至 BF16。
- `new` 默认选择 CUDA 设备 0。可用 `NativeBf16Linear::on_device(worker, 1, w)?` 按子进程可见的 CUDA 顺序选择其他设备，实际设备名称由 `device_name()` 返回。
- `bind` 重新上传输入和目标，保留权重。行数相同时复用已分配批次缓冲，行数改变时在 CUDA 进程内重新分配批次。矩阵在设备端以零补齐到 16 的倍数，损失按原始元素个数平均。每个补齐后的矩阵元素数须不超过有符号 32 位索引上限，实际容量还取决于可用显存。
- `step(lr)` 等价于 `train_steps(1, lr)`。步数和学习率均须为正，学习率为有限的 F32 值。返回最后一次权重更新**之前**的损失。需要更新后的结果时，`forward()` 返回目前批次的 BF16 预测值，`gradients()` 同时返回损失、预测值和两个梯度。两者均不改变权重。
- `weight()` 返回可保存在 CPU 上的当前 BF16 权重。SGD 没有额外优化器状态，将该权重传给新实例并重新绑定批次即可恢复。实例释放时进程退出，未取回的参数随之释放。

## 数据传输、精度和限制

WMMA 以 BF16 相乘、F32 累加。Linear 与逐通道卷积在舍入前加入偏置。普通卷积和其他分组卷积先将点积舍入为 BF16，再加偏置。分组矩阵路径在重叠窗口合并前保留 F32 输入梯度。反向使用已舍入的层输出计算激活导数，ReLU 在零点取零。损失梯度、层间梯度、参数梯度和更新后的参数在相应边界舍入至 BF16。损失与偏置梯度均用固定顺序的 F32 归约。训练时可以跳过对模型外部输入的求导。每个训练请求先在设备上备份所有可训练权重、偏置和优化器状态，检查所有步骤是否出现非有限值。出现非有限值时撤销本次调用的整组更新并返回错误，实例可继续使用。CUDA 执行错误、分配失败或管道中断会终止会话，需要从已取回的权重重新创建实例。

初始化和 `bind` 通过本地管道传送未补齐的 BF16 数组。每次 `train_steps` 传送一条控制请求，全部步骤完成后从 GPU 读取一次 8 字节状态与损失。Rust 收到成功状态与一个 F32 损失值。大步数会延长阻塞时间，建议按所需检查点间隔分组。显式调用 `forward`、`gradients`、`snapshot` 或 `weight` 时会额外下载所请求的完整张量。这些 CPU 快照与自动求导图分离。

目前限于单卡、MSE 和以上列出的前馈操作。尚不支持广播分支、多端口、循环、外部损失或跨 Vulkan/CUDA 的显存共享。多个实例分别占用 CUDA 上下文和显存。该接口不提供原生 FP8 矩阵运算。仅支持小端主机。跨进程调用和尾部补齐均有开销，尤其在较小矩阵上。
