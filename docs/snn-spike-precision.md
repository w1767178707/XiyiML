# GPU 脉冲精度与膜电位轨迹

另见[原生 FP16 训练及其精度边界](snn-native-f16.md)。

在 `GpuNeuron` 的 IF、LIF 和 PLIF 多步接口中，输入为时间优先的 `[T, ...]`，可选初态的形状为去掉时间轴的 `[...]`。需要类似 `store_v_seq` 的观测结果时调用 `multi_step_trace`，返回脉冲和每次放电复位**之后**的膜电位。两个张量均为 `[T, ...]`。只需要末态时使用 `multi_step_with_state`，无需为整段电压轨迹分配空间。

```rust
use xiyiml::{DType, Result, Tensor, snn::Neuron};
use xiyiml_gpu::{Gpu, GpuNeuron, SpikePrecision};

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    let cpu = Neuron::lif(2., true, Default::default())?;
    let cell = GpuNeuron::from_cpu(&gpu, &cpu)?.with_precision(SpikePrecision {
        storage: DType::BF16,
        forward: DType::F16,
        backward: DType::F32,
    })?;
    let frame = Tensor::from_f32_slice(&[0.25, 1.5, 0.5, 1.5], &[2, 2])?;
    let x = gpu.upload(&frame)?;
    let (spikes, voltages) = cell.multi_step_trace16(&x, None)?;
    assert_eq!(voltages.storage_bytes(), 8);
    let ds = gpu.upload(&Tensor::from_f32_slice(&[1.; 4], &[2, 2])?)?;
    let dv = gpu.upload(&Tensor::from_f32_slice(&[0., 0., 0.5, 0.5], &[2, 2])?)?;
    let grads = cell.trajectory_vjp(&x, None, &ds, &dv)?;
    assert_eq!(spikes.shape(), grads.grad_input.shape());
    Ok(())
}
```

| 设置 | 作用 | 默认值 |
| --- | --- | --- |
| `storage` | 舍入初态和复位后传给下一步的膜电位 | F32 |
| `forward` | 舍入输入电流、读入电压、阈值比较前的电压以及复位结果 | F32 |
| `backward` | 舍入损失种子、局部替代梯度、充电梯度、输入梯度和跨步传播的梯度 | F32 |

三项均接受 F32、F16 或 BF16。可移植 WGSL 在 F32 算术中显式执行边界舍入，舍入处按直通估计求导。模型参数、参数梯度归约和常规接口张量仍使用 F32。此策略没有启用原生低精度矩阵指令。阈值附近舍入可能直接改变放电次数，长序列训练建议先保留 F32 反向精度。

`multi_step_with_state16` 可将上一个分块的紧凑末态直接作为下一个分块的初态，压缩状态的形状为单帧形状。它直接读写压缩字，包括奇数通道的尾部，不需要展开为 F32 张量。

`multi_step_trace16` 要求 `storage` 为 F16 或 BF16。它仅将电压轨迹压缩为 `GpuTensor16`，占用 `4 × ceil(T × 每帧元素数 / 2)` 字节。每帧元素数为偶数时相邻通道直接合写，奇数时额外使用一次设备端压缩，执行时需要临时 F32 轨迹。可用 `voltages.to_f32()?` 在设备上展开。脉冲和反向临时缓冲仍为 F32。

`trajectory_vjp` 一次计算前向和反向，返回的 `voltage` 为完整轨迹。两个梯度种子 `ds`、`dv` 均与输入同形状，分别表示对脉冲和复位后电压的损失偏导。若还需要加入末态损失，将其梯度加到 `dv` 最后一帧。可用返回的 `grad_initial` 续接上一段的末态梯度。仅对终态附加损失时，可直接使用 `spikes_vjp`，它返回的 `voltage` 为末态。

在具有 Vulkan 计算能力的设备上运行 `cargo test --manifest-path crates/xiyiml-gpu/Cargo.toml --test spike_precision -- --ignored`，检查 CPU 展开对照、PLIF 权重梯度、独立舍入、奇偶宽度和设备端存储。


## E4M3FN 电压与跨块训练

`GpuNeuron::multi_step_with_state8`、`multi_step_trace8` 和 `spikes_vjp8` 都在每次复位后量化电压。它们覆盖 `SpikePrecision.storage` 的设置，并保留 `forward`、`backward` 的选择。E4M3FN 使用单位缩放，有限值超出范围时饱和到 ±448。每个 `GpuVoltage8` 在设备端占用 `4 × ceil(元素数 / 4)` 字节，可通过 `to_f32()` 在原设备展开，也可用 `GpuTensor::pack_voltage8()` 准备自定义初态。

```rust
use xiyiml::Result;
use xiyiml_gpu::{GpuNeuron, GpuTensor};

fn train(cell: &mut GpuNeuron, x: [&GpuTensor; 2], dy: [&GpuTensor; 2]) -> Result<()> {
    let (_, middle) = cell.multi_step_with_state8(x[0], None)?;
    let right = cell.spikes_vjp8(x[1], Some(&middle), dy[1], None)?;
    let left = cell.spikes_vjp8(x[0], None, dy[0], Some(&right.grad_initial))?;
    if let (Some(a), Some(b)) = (left.grad_w, right.grad_w) {
        cell.step(&a.add(&b)?, 0.01)?;
    }
    Ok(())
}
```

反传按直通估计处理电压量化。充电、梯度和参数归约使用 F32 缓冲。初态展开和结果压缩在同一次 GPU 提交中执行，完整轨迹压缩时仍需要临时 F32 轨迹。此接口提供 FP8 存储和量化训练，未使用原生 FP8 算术。阈值附近的量化可能改变放电时刻。

## 稀疏投影与融合训练

`gpu.spike_linear16(&layer, DType::BF16)?` 或 `DType::F16` 创建独立参数快照。输入位流可来自 `GpuNeuron::packed_forward` 或 `Gpu::upload_spikes`。已有紧凑设备参数时可直接调用 `bits.linear16(&weight, bias)?`，其中权重按 `[输出宽度, 输入宽度]` 排列。

| 输入 | 前向 | 显式梯度 | SGD 更新 |
| --- | --- | --- | --- |
| `GpuPackedSpikes` | `forward` | `vjp` | `step_gradients` |
| `GpuSpikeEvents` | `forward_events` | `vjp_events` | `step_events` |

```rust
use xiyiml::{DType, Result, snn::spike_ops::SpikeLinear};
use xiyiml_gpu::{Gpu, GpuPackedSpikes, GpuTensor16};

fn train(gpu: &Gpu, layer: &SpikeLinear, bits: &GpuPackedSpikes, dy: &GpuTensor16) -> Result<()> {
    let mut compact = gpu.spike_linear16(layer, DType::F16)?;
    let events = bits.events()?;
    let _y = compact.forward_events(&events)?;
    let _dx = compact.step_events(&events, dy, 0.01)?;
    Ok(())
}
```

权重、偏置、输出、梯度种子和返回梯度均为相同的 16 位格式，累加使用 F32。位流路径只访问置位通道的权重，事件路径按非零位置间接调度，使用临时 F32 原子累加缓冲，浮点求和顺序可能变化。输入梯度覆盖静默通道。SGD 返回更新前权重计算的输入梯度，调用方负责梯度缩放和非有限值检查。可用 `weight()` 和 `bias()` 获取更新后的设备参数。

只需 F32 投影和末态时，`GpuSpikeLinear::forward_neuron_fused(&cell, &input, initial)` 将 IF、LIF 等时间优先扫描与 Linear 合并到一次计算调度。每个工作组处理一个样本，在工作组内为每个输入特征打包最多四个时间步的放电决策，按 128 个特征分块并跨时间步复用投影权重，不分配全局中间脉冲张量或位流。输出仍为 `[时间, ..., 输出宽度]`，末态保留输入特征宽度。样本很少或输出很宽时，常规 `forward_neuron` 具有更多并行工作组。

融合训练直接接收投影梯度 `dy` 与可选末态梯度 `dv`。当输入和初态均为同形的 `[批量, 输入宽度]` 时按单帧处理。当二维输入不带初态或初态是一维向量时，输入按 `[时间, 输入宽度]` 处理。融合投影的输入、输出、参数和梯度缓冲均为 F32，神经元沿用 `SpikePrecision` 设置的舍入策略。

```rust
use xiyiml::Result;
use xiyiml_gpu::{GpuNeuron, GpuSpikeLinear, GpuTensor, SpikeLinearVjp};

fn differentiate(
    projection: &GpuSpikeLinear, cell: &GpuNeuron, x: &GpuTensor,
    initial: &GpuTensor, dy: &GpuTensor, dv: &GpuTensor,
) -> Result<SpikeLinearVjp> {
    projection.vjp_neuron_fused(cell, x, Some(initial), dy, Some(dv))
}
```

`SpikeLinearVjp` 返回投影 `output`、末态 `voltage`、输入梯度 `grad_input`、初态梯度 `grad_initial`、按 `[输出宽度, 输入宽度]` 排列的 `grad_weight` 和可选 `grad_bias`。参数化 IF、PLIF 另返回标量 `grad_w`。反传读取融合前向保存的复位前电压，将其缓冲复用为输入梯度。整个 VJP 在一次提交内完成，其中包含投影权重归约、脉冲梯度矩阵乘法与神经元反向扫描。

需要根据本次输出计算损失时，可用 `vjp_neuron_fused_with`。回调在 GPU 录制期间接收投影，返回 `(损失, dy, 可选末态梯度)`，期间请避免读回或同步。已有外部梯度时，`step_neuron_fused` 一次更新可训练的投影权重、偏置及存在的神经元标量，返回更新前的结果和梯度。分块反传时先将后一块的 `grad_initial` 传给前一块，并汇总各块参数梯度，避免在分块之间更新权重。

用 `cargo test --manifest-path crates/xiyiml-gpu/Cargo.toml --test spike_compact --test spike_projection -- --ignored` 在 Vulkan 设备上检查这些接口。

## 时序交叉熵

`losses::temporal_cross_entropy` 和 `losses::temporal_cross_entropy_soft_targets` 返回标量均值和仅包含 logits 梯度的向量，可直接用于 `step_with_loss`。布局使用 CPU 同一枚举 `TemporalCrossEntropy`。在 `BatchFirst` 下输入为 `[B,T,C,...]`，在 `TimeFirst` 下输入为 `[T,B,C,...]`。每个样本的标签沿时间共享，分类内核按时间布局索引，不生成包含 T 份拷贝的标签张量。

```rust
use xiyiml::{Result, snn::TemporalCrossEntropy};
use xiyiml_gpu::{Accelerated, GpuTensor, losses};

fn train(model: &mut Accelerated<'_>, x: &GpuTensor, soft: &GpuTensor) -> Result<GpuTensor> {
    model.step_with_loss(&[x], 0.01, |out| {
        losses::temporal_cross_entropy_soft_targets(
            &out[0], soft, TemporalCrossEntropy::TimeFirst,
        )
    })
}
```

- 硬标签按 `[B,...]` 顺序展平，用 `losses::ClassTargets::new(&gpu, &ids, classes, Some(-100))?` 上传。忽略的样本位置不计入均值分母。全部忽略时损失为 NaN，logits 梯度为零。
- 软标签为驻留设备上的 `[B,C,...]` 分布，调用方负责归一化。教师网络也需要反传时，使用 `temporal_cross_entropy_soft_targets_vjp`，第二个梯度已沿时间求和，对应共享的软标签张量。
- 使用 F64 模型时，调用 `losses::double` 下的同名函数。标签索引可复用同一份 `ClassTargets`。

## 在线训练与恢复

`gpu.accelerate_ottt(&net)?` 接收处于训练模式、参数为 F32 的 `OtttSequential`。`step` 接收 `Target::Mse`、`Target::Classes` 或已上传的 `Target::Resident`。内置损失对每个单帧求均值。一次提交多帧时，`step_targets` 求各帧损失和梯度之和，统一更新一次。OTTT 沿用分离的膜电位及迹状态，不通过历史帧反传。

```rust
use xiyiml::{Result, optim::AdamConfig, snn::online::OtttSequential};
use xiyiml_gpu::{Gpu, GpuTensor, GpuTrainingState, Target};

fn train(gpu: &Gpu, net: &OtttSequential, frames: &[&GpuTensor],
         y: &GpuTensor, path: &std::path::Path) -> Result<()> {
    let mut online = gpu.accelerate_ottt(net)?;
    let mut opt = online.adam(AdamConfig::default())?;
    let targets = vec![Target::Mse(y); frames.len()];
    let (_loss, _predictions) = opt.step_targets(frames, &targets)?;
    opt.save_checkpoint(path, &GpuTrainingState::default())?;
    opt.reset();
    Ok(())
}
```

使用 SGD 时，直接调用 `online.step(frame, Target::Mse(y), lr)?`。使用 AdamW 或 AMSGrad 时，在 `AdamConfig` 中配置 `decoupled_weight_decay`、`weight_decay` 或 `amsgrad`。两种入口均可调用 `step_with_loss` 或 `step_accumulated` 实现自定义损失，回调返回单个标量和同预测形状的梯度张量。失败回调会丢弃整批待提交的设备命令。

`opt.reset()` 清空当前序列状态，保留权重和优化器历史。中途恢复时，在相同结构的模型上创建 `online.adam(...)?`，然后调用 `opt.load_checkpoint(path)?` 恢复权重、矩估计、优化器超参数、更新计数、随机流及在线状态。普通 SGD 检查点由 `online.save_checkpoint` 和 `online.load_checkpoint` 处理。

可运行 `cargo test --manifest-path crates/xiyiml-gpu/Cargo.toml --test temporal_cross_entropy --test ottt_optimizer -- --ignored` 复现对照，其中双精度用例需要支持 `shader_float64` 的设备。
