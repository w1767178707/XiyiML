# Vulkan 原生 FP16 脉冲训练

`GpuNeuron::native_f16()` 创建独立的 `GpuNeuron16` 设备快照。IF、LIF、参数化 IF 和 PLIF 使用 WGSL `f16` 电流、膜电位、充电、阈值比较、硬复位或软复位、替代梯度及跨时间的梯度递推。可通过 `Gpu::supports_f16()` 检查 Vulkan 设备的 `SHADER_F16` 能力。缺少该特性时构建返回错误。

## 单个神经元与分块反传

```rust
use xiyiml::{DType, Result, Tensor};
use xiyiml_gpu::{Gpu, GpuNeuron};

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut neuron =
        GpuNeuron::parametric_lif(&gpu, 2., true, Default::default())?.native_f16()?;
    let upload = |values: &[f32]| {
        let host = Tensor::from_f32_slice(values, &[2, 3])?;
        gpu.upload16(&host.to_dtype(DType::F16)?)
    };
    let first = upload(&[1.5, 1., 0.25, 1.5, 0.5, 0.75])?;
    let next = upload(&[0.5, 1.5, 1., 0.75, 1., 0.5])?;
    let seed = upload(&[1.; 6])?;

    let (_, state) = neuron.multi_step_with_state(&first, None)?;
    let right = neuron.spikes_vjp(&next, Some(&state), &seed, None)?;
    let left = neuron.spikes_vjp(&first, None, &seed, Some(&right.grad_initial))?;
    if let (Some(a), Some(b)) = (left.grad_w, right.grad_w) {
        neuron.step(&a.add(&b)?, 0.01)?;
    }
    Ok(())
}
```

输入和脉冲为时间优先的 `[T, ...]`，初态和末态为 `[...]`。全部输入、输出、梯度种子和参数使用同一设备的 `GpuTensor16`，类型必须为 `DType::F16`。返回的 `grad_initial` 可作为上一段的末态梯度。各段共享同一权重，在合并各段的标量参数梯度后再执行一次更新。独立神经元的 `step` 直接进行 FP16 SGD 更新，原 F32 快照保持不变。

`multi_step_trace` 返回全部复位后电压。`trajectory_vjp` 接收两个与输入同形状的梯度种子，分别对应脉冲和电压轨迹。若目标函数同时依赖末态和全程电压，将额外末态梯度加入电压种子最后一帧。

### 对齐 PyTorch eager 的 PLIF 舍入

独立原生 PLIF 配合 Sigmoid 替代梯度时，可选择 `let eager = neuron.clone().with_torch_rounding(true)?;`，再按相同方式调用 `spikes_vjp` 或 `trajectory_vjp`。传入 `false` 可切回默认模式。其它神经元或替代梯度开启此选项会返回错误。

PyTorch eager 在复位梯度、替代梯度相乘后保存 FP16 结果，先对一帧的广播梯度求和，再按逆时间顺序用 FP16 累加标量。该模式保留这些舍入点，避免驱动把相邻乘加融合，最后求衰减参数的 Sigmoid 导数。每帧至多 128 个单元时，一个工作组直接完成逆时间标量累加并写回权重梯度。更宽的帧每 128 个单元需要一个 F32 部分和。默认模式使用 F32 点积和标量累加，适合更看重抵消误差的训练。不同后端的低精度归约顺序和指数函数实现仍可能影响末位。

使用兼容模式分段时，在第一段前向之前设置 `with_torch_rounding(true)?`，全程使用同一快照。前向传递上一段的末态，反向把下一段的 `grad_initial` 传给上一段的 `spikes_vjp`。每段返回的 `grad_w` 均已独立经过 Sigmoid 导数和 FP16 舍入，合并后的末位可能与整段结果不同。复现完整序列的 eager 运算顺序时，应对整个序列调用一次 `spikes_vjp` 或 `trajectory_vjp`。此开关仅作用于独立快照，组合图继续使用默认归约。

## 组合模型

`gpu.accelerate16(&net, DType::F16)?` 识别原生 `SpikingLayer::sequence` 和 `SpikingLayer::rate`。支持 `StepMode::Single`、`TimeMajor`、`BatchFirst` 和 `TimeLast`。直接调用 `forward` 或 `vjp` 时，图中的每个脉冲层都会按配置初始化状态。跨调用续态使用 `spike_stream()`，跨调用训练使用 `spike_tape()`。

```rust
use xiyiml::{
    DType, Result, Tensor,
    amp::{GradScaler, GradScalerConfig},
    nn::{Linear, Module, Sequential},
    optim::AdamConfig,
    random::Rng,
    snn::{Neuron, SpikingLayer},
};
use xiyiml_gpu::{Gpu, Target};

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    let rng = &mut Rng::new(12);
    let net = Sequential::new()
        .add(Linear::new(3, 8, true, rng)?)
        .add(SpikingLayer::rate(Neuron::parametric_lif(
            2., true, Default::default(), DType::F32,
        )?))
        .add(Linear::new(8, 2, true, rng)?);
    net.to_dtype(DType::F32)?;
    let mut graph = gpu.accelerate16(&net, DType::F16)?;
    let mut scaler = GradScaler::new(GradScalerConfig {
        init_scale: 4.,
        ..Default::default()
    })?;
    let x = Tensor::from_f32_slice(&[0.75; 24], &[2, 4, 3])?;
    let x = gpu.upload16(&x.to_dtype(DType::F16)?)?;
    let mut opt = graph.adam(AdamConfig::default())?;
    let (_loss, _status) = opt.step(&x, Target::Classes(&[0, 1]), &mut scaler)?;
    opt.model().sync_to_cpu()?;
    Ok(())
}
```

也可调用 `graph.step(&x, target, lr, &mut scaler)?` 执行 SGD，或通过 `step_with_loss` 注入自定义损失。在创建 `spike_tape()` 或优化器前，可单独为 F16 图启用以下选项。三项均默认关闭，不影响脉冲内核的选择。

```rust
graph.set_f16_accumulation(true)?; // 密集矩阵乘积及其反传
graph.set_f16_reductions(true)?;   // sum_dim、mean_dim 的求和及 Linear 偏置梯度
graph.set_f16_sgd(true)?;          // F32 解缩放后以 F16 计算 SGD 更新
```

启用 `set_f16_reductions(true)` 还会切换 Softmax、LogSoftmax、Softmin 和 Softmax2d 的逐行归约及其反向。行最大值、指数和对数仍使用 F32。

三项都需要 Vulkan `SHADER_F16`。长轴求和可能溢出，微小的权重更新可能丢失。建议逐项与默认结果比对。脉冲参数梯度、损失、Adam 仍按各自的精度策略计算。

### 可选 F16 Adam

组合模型示例中可以将优化器初始化替换为下列代码。

```rust
let mut opt = graph.adam_f16(AdamConfig {
    decoupled_weight_decay: true,
    weight_decay: 0.01,
    ..Default::default()
})?;
```

这段配置使用 AdamW。使用 `AdamConfig::default()` 可得到 Adam，设置 `amsgrad: true` 开启 AMSGrad。多参数组使用 `graph.adam_f16_with_groups(&groups, config)?`。第一矩和二阶矩平方根保存在 F16 中，避免小梯度直接平方后下溢。解缩放、权重衰减、偏差校正、含 epsilon 的归一化及增量缩放保留 F32，更新量转回 F16 后做减法。均方根极小时会以 F32 重算当前步，若写回时下溢为零则同时清除配对的动量（显式设置 β₂ 为零时除外）。长时间训练或极小更新建议优先选用默认的 F32 历史。新模式使用 v3 断点，恢复时通过 `resume_adam` 读取精度策略。详见[精度与恢复说明](gpu-precision.md)。

## 紧凑图的跨调用训练

上例中的 Adam 优化器可直接接收分块反传所得的参数梯度。下面对连续两段输出分别计算平方和损失的梯度，目标值取零。反向仅执行一次，每层末态的梯度会自动传给前一段。

```rust
let grads = {
    let mut tape = opt.model().spike_tape()?;
    let first = tape.forward(&x)?;
    let second = tape.forward(&x)?;
    let a = first.scale(2.)?;
    let b = second.scale(2.)?;
    tape.backward(&[&a, &b], &[])?
};
let status = opt.apply_gradients(&grads.parameters)?;
```

- 当前支持单输入、单输出图。每个脉冲调用点独立持有一帧电压。即使两处使用同一个 PLIF 权重，两处电压仍独立，参数梯度会相加。用 `state_slots()` 确定顺序。不同调用的时间长度可变，单帧形状须一致。
- `backward` 的第一个参数按调用顺序提供 FP16 输出梯度。第二个参数可传 `&[]`，也可以按调用点提供 `Option<GpuTensor16>` 作为各层末态梯度。返回值包含 `inputs`、`parameters`、`initial` 和 `voltages`。历史在反传成功后释放，末态保留。错误的种子形状或类型可修正后重试。
- `detach()` 截断历史并保留当前电压，`reset()` 同时清除电压。更新权重后可给新建的训练记录调用 `set_voltages(&grads.voltages)` 延续数值。纯推理用 `graph.spike_stream()?`，它不保存反向所需的充电历史。
- 逐段计算放电率、归一化和损失。若目标为整段平均放电率的线性函数，每段的输出梯度乘以该段帧数占总帧数的比例。分段参数梯度逐次舍入为 FP16，可能与整段一次归约略有差异。
- SGD 使用 `graph.apply_gradients(&grads.parameters, lr)?`。Adam 和 AdamW 使用上例的优化器接口。三者均接收未缩放梯度，检测非有限候选后会跳过本次权重和优化器历史更新。已执行的每段前向所产生的归一化统计、随机数和膜态不会回滚。
- `widened_slots()` 列出最近一次成功前向中将图操作数临时展开为 GPU F32 张量的节点。GLU 和局部响应归一化（LRN）的前后向均直接读写紧凑张量。LRN 反向保留一份与输入同形的 F32 分母暂存。空列表仍允许内核局部使用 F32 算术、归约暂存和默认的 F32 优化器历史。选择 `graph.adam_with_moments(AdamConfig::default(), DType::BF16)?` 可用 [BF16 保存运行矩](gpu-precision.md#选择优化器历史精度)。

## 归一化模式和训练恢复

逐帧 BatchNorm 在紧凑优化器的 `step` 中暂存运行均值、方差和计数。更新成功后提交，非有限值导致的跳步会丢弃这些暂存结果。单独调用 `forward`、`vjp` 或训练记录的 `forward` 则直接推进训练模式下的运行统计。

模型和 Adam 优化器都可使用 `try_set_training(false)?` 切换到评估模式。多进程 SyncBatchNorm 可绑定用于评估，`try_set_training(true)` 会拒绝切换并保留原有模式。兼容接口 `train()` 或 `set_training(true)` 会在下一次执行时报错，可再切回评估模式。需要跨进程统计时，在紧凑图外调用 `GpuTensor::sync_batch_norm`。

紧凑 Adam 断点中的原生脉冲层签名保留动力学类型、替代梯度和布局，排除设备计数与可训练标量的初始值。旧版含原生脉冲层或逐帧 BatchNorm 的 v1 签名会尝试在 `resume_adam` 时自动识别。可验证兼容时保留优化器历史和运行统计。无法确认图结构时，加载器仍会拒绝恢复。若参数名和别名一致，可调用 `graph.import_adam_weights(&path)?` 迁移权重，再创建优化器。该接口不迁移历史矩、运行统计或训练进度。

旧编号 2 和 8 只兼容零静息电位、输入不衰减的对应 LIF 和 PLIF。固定 LIF 还会精确校验由时间常数换算出的旧衰减系数。旧逐帧 BatchNorm 未保存 `local_training` 时，仅可接续到本地归一化。默认的 `resume_adam` 读取旧档已保存的统计，并从下一步开始正常更新。无法补出旧实现未保存的统计。

如需复现历史训练轨迹，可以选择 `graph.resume_adam_frame_v1(&old_path)?`。这个入口只接受已识别的早期逐帧 BatchNorm 断点或由其生成的复现续档。训练时仍按当前帧归一化，保存的均值、方差和计数保持不变。零静息电位且输入不衰减的 LIF 和 PLIF 同时沿用旧版半精度运算顺序。评估仍使用已保存的统计。

用 `opt.model().replays_frame_v1()` 查询当前模式。保存复现续档后，使用普通 `resume_adam` 即可自动恢复这个选择。调用 `opt.finish_frame_replay()` 会切回当前行为，同时保留权重、优化器历史和已有统计。建议保留原文件，将迁移后的状态写到新路径。[回归用例](../crates/xiyiml-gpu/tests/packed_frame_replay.rs)覆盖迁移、评估以及错误档案保护。

保留原文件，先用原模型配置调用 `let (opt, progress, schedule) = graph.resume_adam(&old_path)?;`，再将 `opt.save_checkpoint(&new_path, &progress, schedule.as_ref())?;` 写到另一个路径。使用额外张量时请用 `load_checkpoint_with_extras` 和 `save_checkpoint_with_extras` 成对保存。


## 数值和存储边界

- 通道数为奇数时，可直接寻址最后一个半精度元素。按整个张量末尾补齐至 4 字节，存储字节数为 `4 × ceil(numel / 2)`。训练时暂存复位前电压，反向完成每个时间步后在同一位置写入输入梯度。推理无需保留这些电压。
- 默认模式的 Sigmoid 替代梯度利用偶对称性，在 FP16 中计算 `q = sigmoid(-abs(alpha * z))` 和 `alpha * q * (1 - q)`，减小正半轴饱和时的误差。每步将复位和放电两路梯度在 F32 中相加。可训练标量的梯度直接使用这个和做 F32 点积及时间、通道归约，最后写回 FP16。输入梯度和传给前一帧的电压梯度继续使用 FP16，整段和分块反传的交界处精度一致。
- 放电率使用整数计数，均值归约采用 F32。图损失、数值检查、优化器和其他图节点使用各自的既有精度策略。Vulkan 的 `SHADER_F16` 表示可执行半精度着色器，不保证使用矩阵专用指令。
- FP16 有限范围和舍入会改变临界放电、较小梯度和长序列行为。独立 `step` 不做非有限梯度检测。需要损失缩放和拒绝非有限更新时，用组合模型的 `GradScaler`。普通 `GpuNeuron` 的独立精度配置和紧凑状态接口见 [脉冲精度与膜电位轨迹](snn-spike-precision.md)。
- 此路径不接受 BF16、QIF 或 EIF。设备上其他算子支持 BF16 存储或矩阵计算，并不能证明逐元素脉冲内核具有原生 BF16 算术能力。

## 复现

```powershell
cargo test --manifest-path crates/xiyiml-gpu/Cargo.toml --test spike_native16 -- --ignored
cargo test --manifest-path crates/xiyiml-gpu/Cargo.toml --test snn_native_training --test compact_moments --test packed_adam_f16 -- --ignored --test-threads=1
cargo test --manifest-path crates/xiyiml-gpu/Cargo.toml --test packed_frame_state --test packed_frame_replay -- --ignored --test-threads=1
cargo test --manifest-path crates/xiyiml-gpu/Cargo.toml --lib missing_half_feature_rejects_native_spikes -- --ignored
```

前三组使用实际 Vulkan 半精度设备，覆盖奇数通道、多工作组标量归约、CPU 展开对照、跨段反传、时序布局、紧凑图训练和断点恢复。最后一组在创建设备时关闭可选半精度特性，验证原生入口会拒绝执行。

`plif_weight_gradient_with_cancelling_time_and_channel_terms` 使用与 `tools/compare_snn.py` 一致的输入和梯度种子，分别检查 `[32, 64, 256]` 和 `[129, 8, 257]` 的 PLIF 权重梯度。这两组数据包含大量正负抵消项。测试还会验证逐帧舍入模式下 PyTorch eager 的权重梯度。默认模式同时对照本机 GPU F32 与 SpikingJelly 2.1.0 的 CUDA torch 后端参考值。该后端默认使用 F32 动力学和反向计算，最后将标量梯度转回权重类型，因此 FP16 输入相同也可能产生舍入差异。
