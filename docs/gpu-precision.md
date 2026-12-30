# GPU 混合精度训练

Vulkan 有两种训练路径，均从 F32 主机模型开始。紧凑图将参数、激活和梯度存为 F16 或 BF16。常规混合精度保留 F32 主权重和张量存储，在训练步选择低精度运算。权重更新量小或需要在模型中保留 F32 主权重时，优先使用[常规混合精度](#常驻批次与-adam)。

仅使用 Vulkan 时，调用 `gpu.accelerate16(&model, DType::BF16)?` 或 `gpu.upload16(&x)?.matmul(&rhs)?`，其中 `x` 是 BF16 主机矩阵，`rhs` 是同设备同类型的紧凑矩阵。框架以两个 16 位元素共用一个存储字的方式读写，BF16 乘加默认在 F32 中完成。输出列数为奇数时也能分块并行，跨行共享的存储字由一个线程写入。此路径无需原生 BF16 协作矩阵指令。驱动声明支持某种指令并不保证实际执行成功。

`gpu.synchronize()?` 会检查已提交的工作。`gpu.device_loss_reason()` 返回当前上下文已经收到的首条设备丢失通知，查询本身不等待 GPU。返回 `None` 只表示还没有收到通知。收到通知后应停止使用该上下文及关联张量，创建新设备，从此前已验证的断点恢复。不要保存失败批次的权重或重复使用旧重放对象。

支持 BF16 Tensor Core 的 NVIDIA 显卡可通过 [NativeBf16Model](native-bf16.md) 训练由 Linear、ReLU、Sigmoid 和 Tanh 组成的链式稠密网络。可传入嵌套的 `Sequential`、提供链式 `forward_graph()` 的自定义模型或显式层列表。原生 CUDA 路径接受 F32 或 BF16 输入，支持 MSE 和 SGD，使用独立工作进程，不与 Vulkan 共享显存。仅使用该接口或单层 `NativeBf16Linear` 时需要编译 CUDA 程序。

## 需要实际 16 位存储时如何选择

`Gpu::accelerate16` 将支持的模型绑定为 `Accelerated16`。模型在设备上仅保留 16 位参数。输入、节点间的激活、保存到反向传播的值、梯度与候选权重都使用 `GpuTensor16`。每两个元素占 4 字节，奇数长度只在整个缓冲区末尾补 2 字节。可通过 `tensor.storage_bytes()` 和 `net.parameter_bytes()` 分别核对实际张量与参数缓冲区大小。

```rust
use xiyiml::{
    DType, Result, Tensor,
    amp::{GradScaler, GradScalerConfig, StepOutcome},
    nn::{Linear, Module, Relu, Sequential}, random::Rng,
};
use xiyiml_gpu::{Gpu, Target};

fn train_compact(gpu: &Gpu, x: &Tensor, y: &Tensor) -> Result<()> {
    let mut rng = Rng::new(7);
    let model = Sequential::new()
        .add(Linear::new(32, 64, true, &mut rng)?)
        .add(Relu)
        .add(Linear::new(64, 8, true, &mut rng)?);
    model.to_dtype(DType::F32)?;
    let dtype = DType::F16;
    let mut net = gpu.accelerate16(&model, dtype)?;
    let inputs = gpu.upload16(&x.to_dtype(dtype)?)?;
    let target = gpu.upload(&y.to_dtype(DType::F32)?)?;
    let mut scaler = GradScaler::new(GradScalerConfig {
        init_scale: 32., ..Default::default()
    })?;
    for _ in 0..10 {
        let (_, status) = net.step(&inputs, Target::Mse(&target), 0.01, &mut scaler)?;
        if status == StepOutcome::SkippedNonFinite { continue; }
        // Use a successful update to advance any external training state.
    }
    net.sync_to_cpu()
}
```

- 现有设备张量通过 `x.pack16(dtype)?` 转成紧凑格式。`x.to_f32()?` 在设备上还原为 F32。`x.to_cpu()?` 按紧凑字节数传输，并返回同精度 CPU 张量。原有 F32 模型可通过 `net.into_packed16(dtype)?` 直接转换当前权重。
- 自定义模型可用 `gpu.accelerate_graph16(&graph, dtype)?`，支持多输入、多输出和复用层。显式梯度使用 `net.vjp(&inputs, &seeds)?`，输入和输出种子都是同一精度的紧凑张量。自定义损失用 `step_with_loss`，回调接收展开的 F32 输出并返回 F32 标量损失和每个输出的未缩放 F32 梯度。标量图也可用 `step_objective`，其图内损失已经舍入到模型精度。

### 紧凑图上的 Adam 和 AdamW

在上例中，用以下代码替换 SGD 循环。优化器借用模型，离开作用域后保留已提交的 16 位参数。需要继续使用历史时，在整个训练循环中复用同一个优化器。

```rust
use xiyiml::{optim::AdamConfig, scheduler::LrScheduler};

{
    let mut opt = net.adamw(AdamConfig {
        learning_rate: 0.005,
        weight_decay: 0.01,
        ..Default::default()
    })?;
    let mut schedule = LrScheduler::step_lr(&opt, 5, 0.5)?;
    for _ in 0..10 {
        let (_loss, status) = opt.step(&inputs, Target::Mse(&target), &mut scaler)?;
        if status == StepOutcome::Applied {
            schedule.advance(&mut opt, None)?;
        }
    }
}
```

- `net.adam(config)?` 使用 `AdamConfig` 的衰减策略，`net.adamw(config)?` 强制解耦权重衰减。两者都可通过 `amsgrad: true` 启用 AMSGrad。也支持 `opt.step_objective(&inputs, &mut scaler)?` 和 `opt.step_with_loss(&inputs, &mut scaler, callback)?`，此处的 `inputs` 是紧凑张量的引用切片。
- 通过 `opt.model().parameter_bytes()` 查看参数存储，通过 `opt.state_bytes()` 单独查看常驻历史。默认一阶矩和二阶矩使用 F32，每个可训练元素合计 8 字节，AMSGrad 增加 4 字节。冻结参数不分配历史。单个参数的历史按一块连续缓冲区分配，受设备单缓冲区容量约束。改变参数是否可训练后需要重新创建优化器。
- 每步在设备上生成候选权重和候选历史，并暂时保留上一步状态。每步读回 4 字节状态标志。损失、已连接的非冻结参数梯度、候选权重或矩出现非有限值时，整步跳过，开启缩放时降低缩放系数。权重、矩和 `opt.steps()` 均保持不变。仅成功更新后推进外部调度和 EMA。
- 紧凑图支持一阶反传、SGD、Adam、AdamW 和 AMSGrad。没有设备端 F32 主权重，小更新可能因舍入而丢失。`net.sync_to_cpu()?` 只同步参数，不保存优化器历史。

### 选择优化器历史精度

按训练的数值范围选择历史格式。`config.decoupled_weight_decay` 和 `config.amsgrad` 分别控制 AdamW 和 AMSGrad。`opt.moment_dtype()` 返回历史的存储精度。

| 入口 | 权重要求 | 设备上保存的状态 | 每元素历史占用 |
| --- | --- | --- | --- |
| `net.adam(config)?` | F16 或 BF16 | F32 第一矩和第二矩 | 8 字节，AMSGrad 12 字节 |
| `net.adam_with_moments(config, DType::BF16)?` | F16 或 BF16 | BF16 第一矩和第二矩 | 4 字节，AMSGrad 6 字节 |
| `net.adam_f16(config)?` | F16 和 Vulkan `SHADER_F16` | F16 第一矩和第二矩平方根 | 4 字节，AMSGrad 6 字节 |

每个参数张量的缓冲区独立对齐到 4 字节。更新期间还需候选缓冲区。冻结参数没有优化器历史。

#### BF16 历史

分组时使用 `net.adam_with_group_moments(&groups, config, DType::BF16)?`。内核直接读取并写回紧凑历史，当前步的矩、偏置校正和参数更新都用 F32 计算，写回时舍入。设备不必具备原生 BF16 矩阵指令。

#### 原生 F16 更新

F16 容易在对梯度求平方时上溢或下溢，因此 `adam_with_moments` 仍拒绝直接存储 F16 第二矩。可在第一个紧凑训练示例中用以下方式选择保存第二矩平方根的 F16 优化器。

```rust
let mut opt = net.adam_f16(xiyiml::optim::AdamConfig {
    decoupled_weight_decay: true,
    weight_decay: 0.01,
    ..Default::default()
})?;
let (_, status) = opt.step(&inputs, Target::Mse(&target), &mut scaler)?;
```

- 上例选择 AdamW。普通 Adam 可用 `net.adam_f16(Default::default())?`，分组入口为 `net.adam_f16_with_groups(&groups, config)?`。AMSGrad 保存第二矩平方根的历史最大值。
- 内核按输入较大项归一化，再以 F16 更新第一矩、第二矩平方根及可选最大值。梯度解缩放、权重衰减、偏置校正和更新量计算保留 F32，避免默认 `epsilon = 1e-8` 在半精度中变为零。最后将更新量和衰减后的权重转换为 F16 执行减法。
- 每次更新时，Adam 和 AdamW 按参数组复用偏置校正系数。同一组内若某些参数曾缺少梯度，则按各自实际更新次数重新计算。主机用 F64 计算校正倒数、校正平方根的倒数以及 AdamW 衰减因子，按 F32 传给 Vulkan 内核。调整学习率、恢复断点或跳过非有限更新后，下一次调用从当前配置和已提交步数重新计算。改变舍入顺序后，部分结果的末位可能与旧版不同。
- 当学习率与 `epsilon` 都很大而校正后的动量很小时，内核先计算学习率与分母的比值，再乘动量，防止可以用 BF16 表示的更新量在中间除法中下溢。当 `beta2 = 0`、分母很小且动量很大时，则先乘学习率，防止中间比值溢出。两种情形的校正都保留 F32。
- BF16 的极小梯度以及 F16 的梯度解缩放或耦合权重衰减都可能让 Adam 的一阶矩或二阶矩下溢。若旧一阶矩为零、新一阶矩的绝对值小于 F32 最小正规数，内核先合并 `1 - beta1` 与偏置校正系数，再乘梯度。当历史二阶矩的衰减贡献为零、当前梯度非零且新二阶矩小于 F32 最小正规数时，内核先将 `sqrt(1 - beta2)` 与二阶矩的偏置校正系数相乘，再乘梯度绝对值。F16 历史使用平方根判断这一条件，阈值为 `2⁻⁶³`。两种保护只修正当前步，已存为零的历史矩无法恢复。非零 AMSGrad 历史最大值照常生效。
- F16 更新遇到极小的第一矩或第二矩平方根、接近半精度上界的梯度或历史值，以及衰减系数 `beta1` 或 `sqrt(beta2)` 会舍入到 1 的情形时，当前步使用 F32 计算两个矩。若平方根写回 F16 时变成零，同步清除对应的第一矩，避免下一步除以极小分母而放大更新。显式设置 `beta2 = 0` 时允许二阶矩为零。此保护无法找回半精度中未保留的动量。
- 两种紧凑历史都可能丢失小增量，尤其是 `beta2` 接近 1 时。长时间训练或梯度很小时优先使用 F32 历史，并验证收敛。见 [F16 Adam 更新与恢复测试](../crates/xiyiml-gpu/tests/packed_adam_f16.rs)。

### 紧凑 Adam 参数组、调度与断点续训

同一个模型的偏置可单独使用较大的学习率并关闭权重衰减。以下代码可替换第一个紧凑训练示例中的 SGD 循环，复用 `net`、`inputs`、`target` 和 `scaler`。缩放器由 `progress` 持有，所以初始化时可写成 `let scaler = GradScaler::new(...)?;`。

```rust
use xiyiml::{optim::AdamConfig, scheduler::{CyclicConfig, LrScheduler}};
use xiyiml_gpu::GpuTrainingState;

let mut progress = GpuTrainingState {
    rng: Some(Rng::new(42)),
    scaler: Some(scaler),
    ..Default::default()
};
let mut opt = net.adam_by_name(
    &[(0.001, 0.01), (0.002, 0.0)],
    |name, _| usize::from(name.ends_with("bias")),
    AdamConfig { decoupled_weight_decay: true, amsgrad: true, ..Default::default() },
)?;
let mut schedule = LrScheduler::cyclic_groups_with_momentum(
    &opt, &[0.001, 0.002], &[0.005, 0.01], CyclicConfig::new(50),
    &[0.8, 0.8], &[0.95, 0.95],
)?;
schedule.apply(&mut opt)?;
let (_, status) = opt.step(&inputs, Target::Mse(&target), progress.scaler.as_mut().unwrap())?;
if status == StepOutcome::Applied {
    schedule.advance(&mut opt, None)?;
}
progress.batch += 1;
opt.save_checkpoint("packed.safetensors", &progress, Some(&schedule))?;
drop(opt);

// 新进程中先用相同模型结构及精度重建 net。
let (mut opt, mut progress, mut schedule) = net.resume_adam("packed.safetensors")?;
let (_, status) = opt.step(&inputs, Target::Mse(&target), progress.scaler.as_mut().unwrap())?;
if status == StepOutcome::Applied {
    schedule.as_mut().unwrap().advance(&mut opt, None)?;
}
progress.batch += 1;
drop(opt);
```

- `net.parameter_names()` 返回名称和参数索引。按索引分组用 `net.adam_with_groups(&groups, config)?`，其中每个 `ParameterGroupState` 提供 `parameter_indices`、`learning_rate`、`weight_decay`。可训练参数须恰好出现一次，冻结参数不加入分组，别名须选择同组。通过 `opt.parameter_groups()`、`opt.group_configs()` 读取各组配置，`opt.set_group_learning_rate(i, lr)?` 单独修改某一组。`opt.parameter_steps()` 按参数记录实际更新次数，缺失梯度时不推进偏置校正计数。
- 保存前由调用方维护下一个批次的位置、抽样 RNG 和实际使用的 GradScaler。调度器可传 `None`。保存直接读取紧凑权重、运行均值与方差、批次计数器、矩历史和 AMSGrad 最大值，同时保留精度、累加与偏置舍入模式、分组及各步计数。无需预先同步 CPU。分数最大池化的设备随机流会随断点保存。`progress.ema` 应为 `None`。
- 恢复时需相同编译图、归一化模式、参数名称、冻结状态、精度及兼容硬件。`net.resume_adam(path)?` 自动重建分组，按存档格式恢复 F32（v1）、BF16（v2）或 F16 第一矩与第二矩平方根（v3）。v3 需要 F16 权重和 Vulkan `SHADER_F16`，旧版加载器不能续训 v3。已有相同分组时可用 `opt.load_checkpoint(path)?` 直接取回进度和调度器。需要保存抽样排列等自定义张量时，用 `opt.save_checkpoint_with_extras(path, &progress, schedule.as_ref(), &extras)?` 和 `opt.load_checkpoint_with_extras(path)?` 成对调用。加载会先校验所有记录，再替换权重及历史。恢复后从 `opt.model().parameters()` 重新获取设备句柄。示例参见[断点与分组测试](../crates/xiyiml-gpu/tests/packed_resume.rs)。

#### 迁移旧构建的紧凑权重

先用 `resume_adam` 做完整恢复。部分 v1 断点的脉冲层和逐帧 BatchNorm 把设备对象写进执行计划。加载器只在已知节点内识别这些旧字段，并继续校验调用顺序、参数映射、神经元动力学、时间布局、归一化设置、统计槽数量、矩和权重。对使用零静息电位且输入不衰减的旧版 LIF、PLIF，加载器也识别旧动力学编号。固定 LIF 仅在当前时间常数重新算出的衰减系数与旧档的 F32 位模式一致时接受。PLIF 仍从保存的权重恢复可训练系数。更新公式的计算顺序曾改变，F16 续训可能出现舍入差异。

旧版若写入了过期运行统计，加载只能恢复文件中的值。首次载入历史逐帧 BatchNorm 文件时，`net.resume_adam(path)?` 默认按当前规则继续更新。需要严格复现历史行为时改用 `net.resume_adam_frame_v1(path)?`。已保存的回放模式会随新断点恢复，详见[逐帧训练说明](snn-native-f16.md)。成功恢复后用 `save_checkpoint` 写入新文件即可采用稳定签名。

若旧构建的池化、广播或其他执行计划改变，或无法确认其结构兼容，完整恢复会被拒绝。确需仅复用权重时，可从紧凑 Adam v1、v2 或 v3 断点导入。

```rust
let mut net = gpu.accelerate16(&model, dtype)?;
let imported = net.import_adam_weights("packed-old.safetensors")?;
let mut opt = net.adam(Default::default())?;
```

导入要求所有参数有名称，且名称、共享关系、槽位顺序、形状和精度全部一致。`imported` 是导入的参数槽数。验证或上传失败时，设备上的权重保持原值。导入仅替换设备权重，保留目标模型当前的运行统计、随机流和计算设置。优化器历史、调度器、进度和缩放器需要重新初始化。需要在 CPU 上继续使用权重时，在借用模型创建优化器之前调用 `net.sync_to_cpu()?`。

### 紧凑算子与精度

- Linear、二维矩阵乘、支持广播的四则、所有 `Activation` 激活及其导数、融合逐点表达式、GLU、支持广播的激活门控乘法及可选残差、Sum、Mean、Softmax、LogSoftmax、Softmin 和 Softmax2d 可直接读写紧凑张量。Reshape 与 Flatten 复用底层缓冲区。可在张量上调用 `x.activate(Activation::Gelu)?`、`x.gelu()?`、`x.silu()?`、`x.glu(-1)?`、`x.glu_vjp(-1, &dy)?`、`x.activation_vjp(op, &dy)?` 等接口。融合表达式的内部标量采用 F32，结果写回时舍入。
- 默认乘积以 F32 累加。具备 `SHADER_F16` 的设备可对 F16 模型调用 `net.set_f16_accumulation(true)?`，单次矩阵乘法用 `a.matmul_f16_accum(&b)?`。这会进一步降低数值范围和精度，长点积需单独验证。它不改变偏置或归约算术。BF16 使用 16 位存储与 F32 运算，缺少原生 F16 时通过设备指令解包和打包。
- 可直接对 `GpuTensor16` 调用 `x.sum_dim(-1, false)?` 和 `x.mean_dim(1, true)?`，第二个参数控制是否保留被归约的轴。输入和输出保持 F16 或 BF16，累加与平均值缩放使用 F32。长度为 1 的轴在前向和反传时只改变视图，无须提交归约命令。偶数步幅可一次读取两个相邻通道。开启原生 F16 归约后，成对加法会逐通道检查范围，允许一个通道使用 F16，另一个通道保留 F32。超过 512 项的轴归约和 Linear 偏置梯度会根据步幅及输出大小选择 128 线程并行求和。归约顺序变化可能带来末位差异。
- 对连续且宽度为偶数的行，Softmax 系列前反向和交叉熵梯度一次写入两个相邻的 16 位值，省去显式清零与逐元素原子或操作。奇数宽度或跨步布局仍按半字写入，避免相邻行覆盖。[紧凑张量测试](../crates/xiyiml-gpu/tests/packed16.rs)覆盖不同步幅、奇数输出尾部及前反向。
- 设备支持 Vulkan `SHADER_F16` 时，同形 F16 张量的加、减、乘和独立的 `square()` 前向自动使用成对半精度运算。内核先检查两个通道的指数，确保输入和非零结果都在 F16 正规数范围内。任一通道不符合条件、奇数尾部、BF16 和缺少该设备特性的场景继续用 F32 计算后舍入。乘法反向和分支梯度合并复用同一路径。融合表达式内部仍用 F32，归约和优化器的精度开关保持独立。
- `GpuTensor16` 支持 `transpose`、`permute`、`channel_shuffle`、`pixel_shuffle`、`pixel_unshuffle` 和 `unflatten`。紧凑图中的转置和对应空间重排层前反向均直接搬运 16 位数据，保留有符号零、次正规数及 NaN 的原始位。最内轴连续且长度为偶数时按整字拷贝。`unflatten` 和仅移动长度为 1 的轴的置换共享原缓冲区。通用置换与 F32 一样最多支持 8 个轴。
- Vulkan 设备支持 `SHADER_F16` 时，F16 图可调用 `net.set_f16_reductions(true)?`。它将原生 F16 求和用于 `sum_dim`、`mean_dim`、Softmax 系列前反向、Linear 偏置梯度、广播反传、普通卷积和转置卷积的前向、输入梯度、权重与偏置梯度，以及归一化层的仿射参数梯度。卷积和归一化的梯度乘积、运行统计、均值缩放、指数、对数、最大值与损失归约仍用 F32。
- 默认使用 F32 累加。开启上述选项后，串行求和或点积超过 512 项时保留 F32。由 128 个线程并行归约的轴向求和、Linear 偏置梯度、Softmax、广播和参数梯度等，最多 65,536 项可以使用 F16，每个线程最多串行处理 512 项，超出后保留 F32。这样可以避免重复加一时累加值停滞。任一加数的绝对值不在 `[2⁻¹⁴, 32752]` 内时，该次加法保留 F32。卷积前向和输入梯度的串行点积在两侧均未经累加舍入且相消余量不超过较大绝对值的 `1/1024` 时保留 F32。树形归约中的普通加法则同时舍入两个部分和，避免将单侧舍入误差当成乘积残差。最终写入仍受 F16 范围和精度限制。恢复已开启该选项的旧断点会使用扩展路径，513 至 65,536 项的并行轴归约可能与旧版有舍入差异。历史逐帧复现模式下的广播及空间层继续使用原有 F32 归约。
- `net.set_f16_sgd(true)?` 启用原生 F16 SGD 乘减。梯度先用 F32 解缩放，再与学习率一起转换至 F16。正学习率超过 65504 或舍入到零会报错。非有限候选仍会触发整步跳过。该选项不会改变 Adam。两个开关均默认关闭，设为 `false` 可恢复默认值，开启任一会在 Adam 断点增加 `packed/arithmetic` 记录。加载缺少该记录的旧档时，两项均恢复为关闭状态。[Vulkan 回归用例](../crates/xiyiml-gpu/tests/compact_vulkan.rs)包含舍入、回退和恢复验证。
- 默认 Linear 在加完偏置后舍入一次。若参考模型先将矩阵乘法的结果写入 16 位张量再加偏置，可用 `net.set_round_before_bias(true)` 显式选择相同的舍入顺序。它只影响紧凑 Linear 的偏置加法，不影响矩阵累加精度。PyTorch CUDA 可能根据尺寸、设备或版本选择不同路径。
- `step` 中的 MSE 与交叉熵直接读取紧凑预测并输出缩放后的紧凑梯度，不创建完整的 F32 预测和梯度。MSE 目标仍用 F32，每 256 个元素生成一个 F32 部分和。交叉熵支持 `Target::Classes` 与 `Target::Resident`，按每个非类别位置暂存一个 F32 损失。自定义损失回调仍以 F32 接收输出和返回梯度。
- [紧凑路径](gpu-packed-ops.md)覆盖 1D 至 3D 卷积与转置卷积、最大、平均、自适应、Lp 与分数最大池化、插值、独立填充、LayerNorm、RMSNorm、GroupNorm、InstanceNorm 和 BatchNorm。局部响应归一化（LRN）使用 `GpuTensor16::local_response_norm`，梯度通过 `local_response_norm_vjp` 传入紧凑输出及上游梯度，反向仅另存一份与输入同形的 F32 分母。归一化层可保留 F32 通道统计，反向可使用每行两个 F32 的统计量。
- 其余没有紧凑内核的受支持节点会在设备上暂时展开为 F32，复用已有算子和反向规则，再写回 16 位。绑定阶段也会临时使用 F32 模型。命令缓冲区可能保留中间分配至提交完成，峰值显存需根据模型实测。不支持的层会在绑定时返回错误，尤其是 Dropout、循环层和单独注册的自定义内核。参考[紧凑张量与图训练测试](../crates/xiyiml-gpu/tests/packed16.rs)。

## 常驻批次与 Adam

```rust
use xiyiml::{
    DType, Result, Tensor,
    amp::{GradScaler, GradScalerConfig, StepOutcome},
    nn::{Linear, Module},
    random::Rng,
    scheduler::LrScheduler,
};
use xiyiml_gpu::{Device, Gpu};

fn train(gpu: &Gpu, x: &Tensor, target: &Tensor) -> Result<()> {
    let model = Linear::new(32, 8, true, &mut Rng::new(7))?;
    model.to_dtype(DType::F32)?;
    let mut runner = Device::Gpu(gpu).bind(&model)?;
    let batch = runner.prepare_mse(x, target)?;
    let mut scaler = GradScaler::new(GradScalerConfig {
        init_scale: 128.,
        ..Default::default()
    })?;
    {
        let mut adam = runner.adam(Default::default())?;
        let mut lr = LrScheduler::step_lr(&adam, 10, 0.5)?;
        for _ in 0..20 {
            let (loss, outcome) =
                adam.mixed_precision_step_prepared(DType::F16, &batch, &mut scaler)?;
            if outcome == StepOutcome::Applied {
                lr.advance(&mut adam, None)?;
            }
            // Only download the loss when needed.
            drop(loss);
        }
    }
    runner.sync_to_cpu()
}
```

本例要求 F32 输入形状为 `[B,32]`，目标形状为 `[B,8]`。分类用 `prepare_classes`。普通 SGD 在 `runner` 上直接调用 `mixed_precision_step_prepared(dtype, &batch, lr, &mut scaler)`。CPU 或 GPU F64 绑定收到这些调用会返回错误。想保留非混合精度基线时可以继续使用 `train_prepared`。

## 设备张量和自定义模型

| 用途 | 接口 |
| --- | --- |
| 单独检查 F16、BF16 舍入 | `tensor.round_to(dtype)` |
| 多输入、多输出前向 | `net.mixed_precision_forward(dtype, &[&x, &aux])` |
| SGD | `net.mixed_precision_step_as(dtype, &x, target, lr, &mut scaler)` |
| Adam、AdamW、AMSGrad | `adam.mixed_precision_step_as(dtype, &x, target, &mut scaler)` |
| 多参数组优化器 | `net.mixed_optimize(&mut optimizer, dtype, &x, target, &mut scaler)` |
| 自定义多输出损失 | `mixed_precision_step_with_loss_as` 或 `mixed_optimize_with_loss` |

自定义损失回调接收本次前向的全部输出。请返回一个设备端浮点标量和每个输出对应的**未缩放梯度**。框架负责缩放、反传、反缩放和有限性检查。回调中的运算使用 F32。无需再预跑前向，避免额外推进 Dropout 的随机流。用法可参考[硬件测试](../crates/xiyiml-gpu/tests/amp_graph.rs)。

## 范围和精度

- `mixed_precision_step_as` 及上表同类接口在普通矩阵乘法和线性层内部执行输入、偏置和输出舍入，F32 累加。F16 在支持 `SHADER_F16` 的设备上使用原生半精度分块。BF16 以及不支持该特性的设备使用显式设备端舍入。
- 广播批量矩阵乘法以及普通和转置卷积复用现有 F32 内核，在前向和反向对操作数与输出显式舍入，会有额外的缓冲区和调度开销。归一化、损失和独立逐点操作保持 F32。复合层内调用的上述矩阵原语会使用混合精度，独立融合着色器与用户自定义内核的内部计算仍由各自实现决定。
- `GpuTensor::matmul_f16` 和无 `_as` 后缀的 `mixed_precision_step` 保留原生 F16 乘积、F32 输出规则，要求设备支持 `SHADER_F16`。检测硬件能力用 `gpu.supports_f16()`。没有合适的计算操作时会显式报错。
- 设备端检查损失和所有已连接的可训练梯度，读回一个 4 字节标志。Adam 还会上传偏置修正等更新常量。分组优化器还会在同一次状态检查中验证候选权重和历史。普通 SGD 和旧版 `AcceleratedAdam` 的检查仅覆盖损失和梯度。检查失败时返回 `SkippedNonFinite`，主参数、矩和优化器步数均保持不变。前向已用到的随机流、运行统计会推进。学习率调度和外部 EMA 应由调用者在成功更新时推进。
- 保存时将当前 `GradScaler` 放入 `GpuTrainingState.scaler`，恢复后继续使用返回的 scaler。调用者需继续选择相同的精度策略。详见[恢复与调度](gpu-resume.md)。
