# 脉冲模型的 CPU 与 GPU 计算图

先在 CPU 上构造模型并加载权重，再用 `let mut model = gpu.accelerate(&net)?;` 绑定 F32 设备模型。普通前向从静息电压开始。需要跨调用保留电压时，推理用 `spike_stream`，训练用 [`spike_tape`](snn-spike-tape.md)。

| 需求 | Vulkan 入口 | 使用条件 |
| --- | --- | --- |
| [原生 FP16 脉冲训练](snn-native-f16.md) | `gpu.accelerate16(&net, DType::F16)?` | 原生半精度运算需要 `gpu.supports_f16()` |
| [节省 Adam 历史显存](gpu-precision.md) | `graph.adam_f16(config)?` | 先核对小梯度与训练收敛，默认 Adam 保留 F32 历史 |
| [对照 PyTorch eager 的 PLIF 梯度](snn-comparison.md) | `neuron.native_f16()?.with_torch_rounding(true)?` | 独立 PLIF、Sigmoid 替代梯度。默认模式保留高精度累加 |
| [复现早期逐帧 BatchNorm](snn-native-f16.md) | `graph.resume_adam_frame_v1(&path)?` | 仅用于匹配的历史模型。常规续训用 `resume_adam` |
| [变长批次与按样本停止](snn-flex-callback.md) | `GpuSegments`、`gpu.device_masked_until(…)` | 区间计划使用预留容量。循环推理需要保证终止 |

## 切换训练与评估

`Accelerated` 初次绑定时沿用各层的 CPU 模式。验证前调用 `model.eval()?`，恢复训练调用 `model.train()?`，也可用 `model.set_training(training)?` 统一各层模式。用 `model.is_training()` 查询根模型模式。切换保留设备权重、运行统计和随机流，CPU 源模型的模式保持不变。`predict` 沿用当前模式，`eval()` 下仍可求梯度。

下例让同一个转码层在训练时传递原始计数，在评估时把每个计数展开为两个时间槽。

```rust
use xiyiml::{Result, Tensor, snn::layer::SpikeCountToBinary};
use xiyiml_gpu::Gpu;

fn switch_modes(gpu: &Gpu) -> Result<()> {
    let layer = SpikeCountToBinary::new(2)?;
    let mut model = gpu.accelerate(&layer)?;
    let x = Tensor::from_f32_slice(&[1., 2.], &[2, 1, 1])?;
    assert_eq!(model.predict(&x)?.shape(), [2, 1, 1]);
    model.eval()?;
    assert_eq!(model.predict(&x)?.shape(), [4, 1, 1]);
    model.train()?;
    assert_eq!(model.predict(&x)?.shape(), [2, 1, 1]);
    Ok(())
}
```

- `SpikeCountToBinary` 与 `TemporalBinSum` 切换后可能改变时间长度。请按实际输出形状准备时序标签和外部梯度。需要两种模式都转换时使用 `always_convert(true)`。
- 评估时 Dropout、RReLU 和循环网络的层间 Dropout 暂停采样。跟踪统计量的 BatchNorm、InstanceNorm、逐帧 BatchNorm、TEBN 和 BNTT 沿用已有统计。`MultiStep<BatchNorm2d>` 切回训练后按时间顺序逐帧更新统计。
- `AcceleratedAdam` 借用模型期间，依次调用 `opt.eval()?`、`opt.model().predict(&x)?` 和 `opt.train()?`，即可保留步数和动量。`DynamicSequence` 也提供这些模式方法，切换长度后沿用显式设置的模式。
- 切换前先结束借用模型的推理重放或训练会话。切换会清除旧模式的命令缓存和临时掩码，下次调用按需重新录制。模型结构、时间布局或 CPU 权重改变后仍需重新绑定。

内置 CLIF 和可移植 FlexSn 支持上述切换。自定义 GPU 算子在两种模式下行为相同时，可在 `impl GpuOperator` 中实现 `fn mode_independent(&self) -> bool { true }`。单独声明 `frame_local` 只表示可按帧重算。带 CPU 回退的混合计划、未声明模式契约的注册算子，以及需要多进程同步统计的 SyncBatchNorm 训练会在更改任何层之前返回错误。若 Rust 构图代码根据模式选择不同分支，改变分支仍需重建图。

参见[设备模式切换测试](../crates/xiyiml-gpu/tests/snn_modes_live.rs)与[断点恢复](gpu-resume.md)。

## 交叉注意力

`SpikingCrossAttention` 接收查询 `[B,T,Lq,D]` 和记忆 `[B,T,Lkv,C]`。两者的序列长度与输入宽度可以不同。通常两个流使用相同的批次和时间维。若其中一维为 1，矩阵乘法会在各自的脉冲计算完成后按广播规则扩展该维。

查询、键、值先独立投影并沿 T 产生脉冲。每个头先算 `Kᵀ V`，再左乘 Q，最后合并各头、缩放、产生注意力脉冲并线性投影。中间矩阵的两条边均为 `D / heads`。这个算子不使用 softmax，适合序列长度大于头宽的场景。输出是模拟值。

```rust
use xiyiml::{DType, Result, Tensor, nn::Module, random::Rng};
use xiyiml::snn::layer::{SpikingCrossAttention, SpikingCrossAttentionConfig};
use xiyiml::snn::models::CellKind;
use xiyiml_gpu::Gpu;

// q 和 memory 为 F32，dy 是输出的上游梯度，与输出形状相同。
fn update(gpu: &Gpu, q: &Tensor, memory: &Tensor, dy: &Tensor) -> Result<()> {
    let mut cfg = SpikingCrossAttentionConfig::new(64, 4);
    cfg.memory_dim = 48;
    cfg.cell.kind = CellKind::Plif { init_tau: 2., decay_input: true };
    cfg.attention_cell.kind = cfg.cell.kind;
    let layer = SpikingCrossAttention::with_config(cfg, &mut Rng::new(42))?;
    layer.to_dtype(DType::F32)?;
    let mut model = gpu.accelerate(&layer)?;
    let (q, kv, dy) = (gpu.upload(q)?, gpu.upload(memory)?, gpu.upload(dy)?);
    let grads = model.vjp(&[&q, &kv], &[&dy])?;
    model.apply_gradients(&grads.parameters, 0.01)?;
    model.sync_to_cpu()?;
    Ok(())
}
```

实际训练时在循环外创建模型，每轮使用新的输入和上游梯度，仅在需要主机权重时调用 `sync_to_cpu`。单独推理可用 `model.forward_multi(&[&q, &kv])?`。VJP 一次执行返回前向结果、两个输入梯度和参数梯度，参数顺序可查 `model.parameter_ids()`。若无需读取梯度，可以直接调用 `step_gradients` 执行一次前向、反向和 SGD 更新。

CPU 调用 `layer.forward_cross(&q, &memory)?`。将模块嵌入用户自定义多输入计算图时，可用 `layer.append(g, query, memory, "decoder_")?`，重复调用同一组参数需要不同的名称前缀。仅 CPU 的 `layer.forward(&q)?` 还可在 C 等于 D 时复用同一个流做自注意力。GPU 编译后的交叉注意力始终有两个输入端口。

## 已验证的完整模型

下表区分[评估态测试](../crates/xiyiml-gpu/tests/snn_vision_graphs.rs)与[训练态测试](../crates/xiyiml-gpu/tests/snn_training_matrix.rs)。两者均使用小宽度配置。VJP 逐元素核对前向输出、输入梯度和图中全部活动参数梯度。评估态使用 `eval()` 固定统计量并关闭随机失活。

| 模型 | 实测配置 | 评估态 | 训练态 |
| --- | --- | --- | --- |
| VotingNet | MNIST，2 通道，每类 2 票，PLIF | VJP | VJP + SGD，失活概率 0.5 |
| VGG | V11，含 BatchNorm，保留时间维 | VJP | VJP + SGD，失活概率 0.5 |
| ResNet | R18 的 PostActivation、Add、And、IAnd，以及 R50 的 IAnd | VJP | 5 种配置均验证 VJP + SGD |
| MsResNet | Membrane、Max、Attention 三种块 | VJP | VJP + SGD，Attention 失活概率 0.2 |
| MA-SNN | 2 步，非方形 8×6 输入 | VJP | VJP + SGD，脉冲阈值 0.05 |
| Spikformer | 8 维、2 头、1 层 | VJP | VJP + SGD |
| SpikeDrivenTransformer | 8 维、2 头、1 层 | VJP | VJP + SGD |
| QKFormer | Token 和 Channel 两种缩减轴 | VJP | 两种均验证 VJP + SGD |
| MaxFormer | 常规和 CIFAR 两种布局 | VJP | 两种均验证 VJP + SGD |
| SNAS | 无反馈，包含恒等、卷积、池化和零连接 | VJP | VJP + SGD，失活概率 0.5 |
| SpikeDHS | 完成搜索后的固定主分类器 | VJP | VJP + SGD，仅更新选中分支 |
| OTTT VGG | Small，开启和关闭权重标准化 | 仅推理 | 逐帧 SGD 见下文 |

表中标为 VJP + SGD 的 19 种训练配置均采用批量 2、时间步 2、学习率 0.01。每组使用相同种子的独立 CPU 与 GPU 模型。对于这批 MA-SNN 输入，默认阈值 0.3 在两端均产生全零参数梯度，因此训练用例将阈值设为 0.05，以验证实际更新。

输入和上游梯度已在设备上时，一次 `vjp` 和 `apply_gradients` 期间的主机上传、下载与等待计数均为零。测试随后显式下载结果，确认主机权重在 `sync_to_cpu()` 之前保持不变。同步后逐项核对 SGD 更新、运行均值、方差、批次计数与模型暴露的随机数状态，并检查至少一个参数确实发生变化。此处覆盖单次更新，未验证长时间训练收敛或所有模型尺寸。

[注意力测试](../crates/xiyiml-gpu/tests/spiking_cross_attention.rs) 还单独检查训练模式下的 Spikformer 自注意力、变长交叉注意力的两个输入和 12 个参数梯度、SGD 更新及权重同步。上述测试在模型编译、输入和梯度上传后检查设备执行区间的上传、下载与等待计数，读回结果做对照的开销另计。这些是正确性测试，不衡量提速比例。

## 训练态与状态传递

[训练图测试](../crates/xiyiml-gpu/tests/snn_training_graphs.rs) 在训练模式下将以下 GPU 路径与 CPU 逐项对照。只统计设备执行区间，主机上的模型构建、输入上传、测试结果读回与权重同步均单独执行。

| 训练路径 | 已测输入或配置 | 核对内容 |
| --- | --- | --- |
| 逐帧 BatchNorm2d | `[2,3,2,3,5]` | 各帧输出、输入和参数梯度、SGD、运行均值、方差与批次计数 |
| SNAS 有反馈及无反馈 | 三步独立单元与 8×8 小型完整分类器 | 跨步梯度、全部参数更新、逐帧统计量 |
| SpikeDHS 搜索 | 2 步、宽度 1，主头与辅助头 | 两个输出的联合反传、三分支 logits、参数和缓冲区 |
| OTTT VGG Small | 有或无权重标准化，失活概率 0.18，连续三帧，重置后切换批量 | 每帧损失和预测、SGD 后全部参数、锁定掩码与随机数流 |

### 跨调用推理

用 `model.spike_stream()?` 为一个加速模型建立独立推理会话。每个 IF、LIF 或 PLIF 发放位置都持有自己的设备电压，包括共享同一组权重的分支。同一模型可以同时服务多个会话。分块时保持批次内样本顺序、批大小与帧形状不变。

```rust
use xiyiml::{Result, nn::Sequential};
use xiyiml_gpu::{Gpu, GpuTensor};

fn infer(gpu: &Gpu, net: &Sequential, chunks: &[GpuTensor]) -> Result<Vec<GpuTensor>> {
    let model = gpu.accelerate(net)?;
    let mut session = model.spike_stream()?;
    let mut out = Vec::new();
    for frames in chunks {
        out.push(session.forward(frames)?);
    }
    session.reset();
    Ok(out)
}
```

使用评估模式，避免失活或批统计影响跨块对照。普通 `model.forward` 仍从静息电位开始。会话在整张图提交成功后才替换电压，形状错误不会消耗状态。通过 `session.voltages()` 获取最后各位置的电压。发放率读出以当前块为单位。计算整段发放率需按每块帧数加权。

会话支持单输入、单输出的 F32 设备图，保留跨调用状态，不保存跨调用梯度图。其他循环单元、自定义内核和 CPU 回退需要各自的显式状态接口。对完整时间序列求导可使用常规 `vjp`。手动分块时可以用 `GpuNeuron::spikes_vjp` 将后一块的初态梯度传给上一块。

### 跨调用训练与显存预算

输入分块抵达时，用 [`model.spike_tape()?`](snn-spike-tape.md) 保存中间值，按调用顺序传入各块的输出梯度。一次性持有完整序列并希望限制中间值占用时，用 [`model.spike_trainer(&sample)?`](snn-network-memory.md) 估算整网峰值并在反传时重算区块。两种用法都能让梯度穿过块边界，支持范围和限制见各自文档。

### 一次提交后继续处理主机工作

`gpu.batch_fenced(|| ...)` 一次返回计算结果和本次提交的完成标记。主机可用 `done.is_ready()?` 查询，或用 `done.wait()?` 等待。后续同一队列的设备操作可以直接使用返回的张量，无需等待。完成标记不会冻结输出内容。立即提交模式遇到并发提交时，等待可能包含较新的操作。不支持嵌套调用。需要立刻等待时可直接使用 `gpu.batch_and_wait(|| ...)`。

### 事件索引与二值输入

根据输入形式选择入口。下面的 `projection` 可以是 `gpu.spike_linear(layer)?` 或 `gpu.spike_conv(layer)?`，在训练循环外创建一次即可。

| 手头的数据 | 建议调用 |
| --- | --- |
| 展平、递增且不重复的索引 | `let events = gpu.upload_spike_indices(&shape, &indices)?;` |
| 位流，只需要投影结果 | `projection.forward(&bits)?` |
| 位流，需要复用事件做前向和反向 | `let events = bits.events()?;`，将 `&events` 传给 `forward_events` 和 `vjp_events` |
| 每次都要从位流提取索引并立即投影 | 使用 `gpu.batch` 合并提交，见下方示例 |

```rust
let output = gpu.batch(|| projection.forward_events(&bits.events()?))?;
```

固定形状且确实需要每次提取时，可以先录制，再多次执行。下面的 `bits` 和 `projection` 在录制前创建。

```rust
let mut plan = gpu.bind_replay(|| projection.forward_events(&bits.events()?))?;
let output = plan.run_and_wait()?;
```

每次运行都会重新生成索引。`output` 借用计划内部的输出缓冲区，下一次执行前要用完，或另存一份。更换位流对象、投影参数缓冲区或形状后需重新录制。如果输入是同一个不可变位流，且无需重新提取，可以把 `let events = bits.events()?;` 移到录制前，改为录制 `projection.forward_events(&events)`。只需将结果传给同一队列的下一层时，使用 `plan.run()?`，让主机继续执行。

短图连续运行时优先使用默认重放，框架可以在设备执行期间提前编码下一次命令。较长的固定图或多步组在连续两次使用相同步数同步执行、整组不超过 128 条命令时，也能复用提前编码的命令。计算派发、复制和清零都占用这个预算。超出预算时仍可正常执行。对于较长的图，如果主机在请求到达前有空闲时间，可调用一次 `plan.prepare_next()?`。随后 `plan.run_and_wait()?` 或 `plan.run_fenced()?` 使用提前编码的命令。准备阶段不会提交工作或复制输入，重复准备也只保留一份。`run()` 和多步执行不消耗这份命令。`BoundCompute` 同样支持 `prepare_next()`，可以在准备后再用 `write_input` 更新输入。准备本身需要 CPU 时间，连续执行时请将它一起计时。

固定参数的 `GpuNeuron` 直接调用 `spikes_vjp` 或 `spike_rate_vjp` 时，若不传初始电压与末端电压梯度，框架可复用最近的输入和梯度绑定。相同形状的下一批数据可通过 `copy_` 写入原来的设备张量。每次调用均重新执行计算，之前保留的脉冲、末电压、输入梯度或初态梯度不会被覆盖。使用可训练参数、显式续态或轨迹梯度时依然按原路径计算。

直接上传索引时，内存随事件数增长。`gpu.upload_spikes` 在上传时统计发放数，`bits.known_count()` 可直接返回 `Some(发放数)`，无需读回显存。此时 `bits.events()?` 按有效发放数分配索引，空输入保留一个占位。设备产生的脉冲在每次重放时可能变化，计数返回 `None`，提取索引按最大长度预留。

```rust
use xiyiml::Result;
use xiyiml_gpu::{Gpu, GpuTensor};
use xiyiml::snn::spike_ops::SpikeLinear;

fn project(gpu: &Gpu, layer: &SpikeLinear, dy: &GpuTensor) -> Result<GpuTensor> {
    // 两个样本，每个样本四个输入通道，第二个样本的第一个通道发放。
    let spikes = gpu.upload_spike_indices(&[2, 4], &[0, 3, 4])?;
    let projection = gpu.spike_linear(layer)?;
    let ((y, gradients), done) = gpu.batch_fenced(|| {
        Ok((projection.forward_events(&spikes)?, projection.vjp_events(&spikes, dy)?))
    })?;
    // 可以在这里准备下一批主机数据。仅在需要主机确认完成时等待。
    done.wait()?;
    assert_eq!(gradients.grad_input.shape(), [2, 4]);
    Ok(y)
}
```

`gpu.spike_conv(layer)?` 支持同样的 `forward_events`、`vjp_events` 和 `step_events`。输入梯度按稠密张量计算，因为静默位置也可能有梯度。前向和权重梯度根据索引的密度选择计算方式。

- 直接上传索引或从已知发放数的位流提取时，`events.known_count()` 返回 `Some(n)`。框架直接按数量派发，省去间接调度和尺寸计算。索引和计数共占 `4 + 4 × max(n, 1)` 字节。连续的不可变位流在发放数至少 512、发放率不低于 1/16 时，另用 `4 × ceil(总位置数 / 32)` 字节保存与索引一起生成的投影位图。`events.storage_bytes()` 包含这部分空间。`events.pack()?` 可以直接复用这份位图。对于不可变位流，重复调用 `bits.events()?` 可复用已释放的索引缓冲区和命令。每次都会重新提取索引。对于不超过 1,024 个 32 位字的连续已知计数位流，带投影位图的输入按每组 8 个字并行提取索引。没有投影位图且发放数不超过 1,024 时，单个工作组完成提取。这两条路径都省去单独的清零派发。需要重复使用时，请保留返回的事件列表。设备动态生成的位流返回 `None`，依然使用间接派发，每次重放都读取新的计数。
- F32 投影在事件总数已知、至少 512 个、发放率不低于 1/16、每个发放位置对应至少 32 个输出贡献时，调用压缩投影。已有投影位图时，前向和反传共享这份位图。直接上传的索引没有附带位图，按需在 GPU 上转换，减少多个线程争用同一浮点输出。卷积按每组输出通道数和卷积核体积计算贡献数。该策略不下载索引，也不展开为稠密浮点输入。
- 其余 F32 Linear 前向中，已知 1～1,024 个事件、展平后最多 128 行、输出宽度为 32～1,024，且输入宽度和事件数中较小的值不超过 512 时，每个工作组在共享内存筛选一行的事件，直接写出含偏置的结果。每列最多发放一次，因而每行最多需要保存 512 个列号。静默行同样得到正确的偏置。
- 更长或动态的稀疏列表仍按发放位置散射。工作组筛选和浮点原子累加顺序都可能变化。需要固定顺序，或同一组索引要供多个层使用时，可以调用 `let bits = events.pack()?;`，随后复用 `bits`。如果输入本来就是位流，优先直接调用 `forward(&bits)`，避免反复转换。

对输入宽度至少 256、输入和输出宽度都是 32 的倍数且没有帧内填充的 F32 投影，框架自动将输入位流分四路并行累加。对于连续位流，输入宽度是 128 的倍数且已知发放比例不超过 1/256 时，投影按 128 位跳过全零块。设备动态生成的位流无需等待主机统计。每次归约顺序固定，结果与逐位串行累加可能有末位舍入差异。其他形状继续支持跨字、跨帧和尾部填充。

F32 压缩 Linear 和卷积的位流、索引投影都能复用前向与反传命令。相同设备缓冲区、形状和参数的独立调用及 `gpu.batch` 可命中缓存。每次都重新读取设备数据，输入梯度、权重梯度和偏置梯度一起管理。只要仍有一个输出或其视图存活，下一次计算就不会覆盖它们。批次内即使提前释放结果，也会保留到提交完成。

设备上下文最多保留四个投影计划。绑定的输入输出合计限额为 64 MiB，包含提取索引时生成的投影位图。直接上传索引后按需转换产生的临时位图、带偏置散射的中间结果及驱动内部开销另计。更换模型时可用 `gpu.clear_operation_cache()` 释放缓存引用，已有张量仍然有效。

需要把多个算子一起提交时使用 `gpu.batch(|| …)`。已有固定输入输出绑定，且会重复执行一整段模型时，可先用 `gpu.bind_replay(|| …)` 录制。录制过程不复用独立投影的输出缓冲区。

例如，位流固定、上游梯度多次变化时，压缩 Linear 和卷积都可将前向和梯度计算一起录制。下面的 `dy` 是可写的设备张量，`next_seed` 与它同形状且位于同一设备。

```rust
let mut plan = gpu.bind_replay(|| {
    Ok((layer.forward(&bits)?, layer.vjp(&bits, &dy)?))
})?;
dy.copy_(&next_seed)?;
let (output, gradients) = plan.run_and_wait()?;
```

`run_and_wait()` 等待这次执行完成，返回的引用指向可重复写入的输出。要在后续重放后保留结果，先复制所需数据。替换位流对象、改变形状或更换权重缓冲区时请重新录制。该片段只计算梯度，没有更新参数。

如果录制的计算会在设备上更新状态，且只需要最后一步的输出，可用 `plan.run_steps_and_wait(steps)?`。它按顺序执行正整数 `steps` 次并只等待一次。每一步复用相同的缓冲区，能读到上一步的写入。它不会自动切换输入批次。上面的静态示例在输入和梯度都不变时重复执行只会得到相同结果。要逐步读回结果，请使用单次调用。

### 压缩脉冲卷积

`gpu.spike_conv(&layer)?` 接受转换到 F32 的 `SpikeConv<1>`、`SpikeConv<2>` 或 `SpikeConv<3>`。输入可以来自 `gpu.upload_spikes` 或神经元的 `packed_forward`。后者的时间轴可作为独立帧的卷积批次维，`[T,B,C,H,W]` 输入在扫描后调用 `bits.flatten_time_batch()?`，以共享存储视图形成卷积所需的 `[T*B,C,H,W]`，不要把时间和通道合并。需要跨批次独立膜状态时，先完成神经元时间扫描。

```rust
use xiyiml::{Result, snn::spike_ops::SpikeConv};
use xiyiml_gpu::{Gpu, GpuPackedSpikes, GpuTensor};

fn update(gpu: &Gpu, layer: &SpikeConv<2>, x: &GpuPackedSpikes,
          dy: &GpuTensor) -> Result<GpuTensor> {
    let mut conv = gpu.spike_conv(layer)?;
    let dx = conv.step_gradients(x, dy, 0.01)?;
    conv.copy_to(layer)?;
    Ok(dx)
}
```

多步训练应复用 `conv`，仅在需要保存或交还 CPU 时调用 `copy_to`。前向 `forward` 和 `vjp` 中的权重梯度直接读取二值位流。输入梯度保留稠密 F32，静默位置也能收到梯度。支持分组、步幅、膨胀和对称零填充。无填充、步幅和膨胀均为 1 的 3×3 二维卷积会复用相邻的六个位，一次计算最多四个输出列。该路径仍遍历感受野。需要按发放位置计算时，改用 `forward_events`。

### SNAS 与逐帧统计量

`SnasNetConfig::build` 使用配置中的 `steps`，训练时直接调用 `gpu.accelerate(&net)?`。独立单元使用 `config.build_unrolled(channels, steps, &mut rng)?`。反馈电压与延迟连接参与跨帧求导，最后一帧的反馈边仍需更新运行统计量。展开图的大小随帧数增长，固定接口在更改时长后需重建。

自定义网络可用 `snn::layer::FrameBatchNorm2d::new(bn, steps)?`，输入采用 `[B,T,C,H,W]`。训练时同一层按顺序执行 T 次。评估且使用运行统计量时可以合并帧。`MultiStep<BatchNorm2d>` 保留动态长度的 CPU 语义，GPU 上仅支持使用固定统计量的评估路径。

使用变长接口时，模型和 GPU 会话共享 `SequenceSteps`。下面的单元从输入的第 1 轴读取帧数。

```rust
use xiyiml::{DType, Result, nn::Module, random::Rng,
             snn::{layer::SequenceSteps, models::SnasCellConfig}};
use xiyiml_gpu::{Gpu, GpuTensor, Target};

fn fit(gpu: &Gpu, cell: SnasCellConfig, channels: usize,
       examples: &[(GpuTensor, GpuTensor)]) -> Result<()> {
    let steps = SequenceSteps::default();
    let net = cell.build_dynamic(channels, &steps, &mut Rng::new(42))?;
    net.to_dtype(DType::F32)?;
    let mut session = gpu.dynamic_sequence(&net, &steps)?;
    for (x, y) in examples {
        session.for_input(x)?.step(x, Target::Mse(y), 0.01)?;
    }
    session.model().sync_to_cpu()
}
```

完整 SNAS 分类模型可以使用 `config.build_dynamic(&steps, rng)?` 和 `session.for_steps(t)?` 选择静态图像的仿真长度。自定义模型用 `FrameBatchNorm2d::dynamic(bn, &steps)`。CPU 运行前直接 `steps.set(t)?`。对需要按时间展开的反馈图，GPU 默认保留当前长度的图。可以设置 `session.set_cache_capacity(2)` 额外保留最近两种长度，`session.cached_plans()` 查看已缓存数目。命中时会沿用当前参数与统计量。含随机层的图不进入缓存，新的展开长度仍需主机构图。独立的动态逐帧归一化可以直接用同一个设备层处理不同长度。

使用分组优化器时，先调用 `session.model().optimizer(config)?`。每一步都用 `session.with_optimizer(t, &mut opt)?` 选择执行图，再调用返回模型的 `optimize_with_loss`。此入口保留优化器历史，参数次序变化会报错。请勿在同一优化器仍绑定旧图时通过其他入口切换长度。


### SpikeDHS 搜索和分类

```rust
use xiyiml::{DType, Result, nn::Module, snn::models::SpikeDhs};
use xiyiml_gpu::{Gpu, GpuTensor};

fn search_update(gpu: &Gpu, net: &mut SpikeDhs, x: &GpuTensor,
                 d_main: &GpuTensor, d_aux: &GpuTensor) -> Result<()> {
    net.train();
    net.to_dtype(DType::F32)?;
    net.dgs_init_stage()?;
    let stage = net.search_classifier()?;
    let graph = stage.graph_with_aux()?;
    let mut model = gpu.accelerate_graph(&graph)?;
    model.step_gradients(&[x], &[d_main, d_aux], 0.01)?;
    model.sync_to_cpu()
}
```

每个搜索阶段只调用一次 `dgs_init_stage`，该方法会复制候选权重并重新初始化 logits。阶段内可以重复调用训练方法。主头和辅助头的输出顺序与 `forward_with_aux` 一致，梯度需分别传入。只需要主头时使用 `stage.graph()?`。同步后在 CPU 上调用 `dgs_finish_stage` 选择方向，再通过 `net.fixed_classifier()?.graph()` 编译固定分支。请将分类器对象保存在局部变量中，使其生命周期覆盖计算图。设备模式切换保留现有分支和输出头。若模式改变了构图分支，或需要改变搜索阶段、输出头或斜率，请重建图。独立搜索单元仍走 CPU。

### OTTT 逐帧训练

```rust
use xiyiml::{Result, snn::online::OtttSequential};
use xiyiml_gpu::{Gpu, GpuTensor};

// 模型应处于训练模式，参数为 F32。每个输入都是已上传的单帧批次。
fn train_sequence(gpu: &Gpu, net: &OtttSequential,
                  samples: &[(GpuTensor, GpuTensor)]) -> Result<()> {
    let mut online = gpu.accelerate_ottt(net)?;
    for (frame, target) in samples {
        let (_loss, _prediction) = online.step_with_loss(frame, 0.01, |prediction| {
            let diff = prediction.sub(target)?;
            Ok((diff.mul(&diff)?.sum()?.scale(0.5)?, diff))
        })?;
    }
    online.reset();
    online.sync_to_cpu()
}
```

`step_with_loss` 对每帧执行一次 SGD，返回更新前的标量损失和预测。回调只执行设备运算，返回损失及对预测的导数。上例使用平方误差和的一半。电压、迹和锁定掩码留在设备中，跨步不反传。新序列开始前调用 `reset()`，保留权重与随机数流，允许更改批量。`sync_to_cpu()` 将参数和随机数流同步回原模型。

此接口支持 OTTT VGG 使用的 LIF、标准或权重标准化卷积和线性层、池化、展开、缩放及时间锁定失活。含未支持自定义层的模型会在编译时返回错误。整序列推理仍使用 `eval()` 和 `gpu.accelerate(&net)?`。

### 多帧累积与恢复

要在固定权重下处理多帧并更新一次，使用 `step_accumulated`。回调收到从 0 开始的帧序号和当前预测。返回值是损失之和与按时间排序的预测。每帧梯度独立求出并在设备端相加，默认不除以帧数。要优化时间均值，可在回调中将损失和种子同时乘以帧数的倒数。每次调用在一个命令缓冲区中提交，需为该段的计算与预测预留空间。

```rust
use std::path::Path;
use xiyiml::Result;
use xiyiml_gpu::{GpuOttt, GpuTensor, GpuTrainingState};

fn update(model: &mut GpuOttt<'_>, frames: &[&GpuTensor], targets: &[&GpuTensor],
          state: &GpuTrainingState, path: &Path) -> Result<()> {
    assert_eq!(frames.len(), targets.len());
    let (_sum, _predictions) = model.step_accumulated(frames, 0.01, |i, y| {
        let d = y.sub(targets[i])?;
        Ok((d.square()?.sum()?.scale(0.5)?, d))
    })?;
    model.save_checkpoint(path, state)
}
```

在相同配置的新实例中调用 `let state = model.load_checkpoint(path)?;`，从下一帧继续。OTTT 检查点额外保存电压、迹、锁定掩码和帧形状。恢复时会检查 LIF 位置、衰减、阈值、复位方式、代理梯度和状态布局。请确保其余模型超参数与训练时一致。若在 `reset()` 后保存，恢复到新序列的起点。

## 其他支持边界

- `SeqToAnn` 可将独立帧合并为 `[B*T, ...]`，执行常用卷积、归一化、池化、线性层或 `Sequential` 后恢复批次与时间维。具体类型见[注册表](../crates/xiyiml-gpu/src/accelerate/graph/snn.rs)。内部各层仍需可编译，且须保留合并后的首维。自定义图可显式组合 `flatten_range`、`apply` 和 `restore_frames`。

## 复现

在仓库根目录运行。离线模式需要本地已有依赖缓存。GPU 用例默认标记为忽略，需显式启用并确保有支持计算的 Vulkan 设备。

```sh
cargo test --locked --offline --test snn_cross_attention --test snn_models --test snn_vision --test snn_online
cargo test --locked --offline --test snn_containers --test snn_discrete --test snn_learning --test snn_training_graphs
cargo test --locked --offline --manifest-path crates/xiyiml-gpu/Cargo.toml --test snn_vision_graphs --test spiking_cross_attention --test snn_training_graphs -- --ignored --test-threads=1
cargo test --locked --offline --manifest-path crates/xiyiml-gpu/Cargo.toml --test snn_training_matrix -- --ignored --test-threads=1 --nocapture
```
