# 按预算训练 GPU 组合脉冲网络

对已加速的 F32 网络调用 `model.spike_trainer(&sample)?`。训练器用一次单帧录制确认网络结构和每层张量形状，随后丢弃录制，不提交采样计算。批量和每帧形状保持不变时，可连续传入不同时间长度的序列，模型参数和优化器历史保持在设备上。

```rust
use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module, Sequential}, random::Rng,
    snn::{Neuron, SpikingLayer},
};
use xiyiml_gpu::Gpu;

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(4);
    let net = Sequential::new()
        .add(Linear::new(4, 16, true, &mut rng)?)
        .add(SpikingLayer::sequence(Neuron::lif(2., true, Default::default())?))
        .add(Linear::new(16, 8, true, &mut rng)?)
        .add(SpikingLayer::rate(Neuron::parametric_lif(
            2.5, true, Default::default(), DType::F32,
        )?));
    net.to_dtype(DType::F32)?;
    let mut model = gpu.accelerate(&net)?;
    let sample = gpu.upload(&Tensor::full(&[2, 1, 4], 0., DType::F32)?)?;
    let target = gpu.upload(&Tensor::full(&[2, 8], 0.25, DType::F32)?)?;
    let mut trainer = model.spike_trainer(&sample)?;
    for steps in [37, 59] {
        let x = gpu.upload(&Tensor::full(&[2, steps, 4], 0.4, DType::F32)?)?;
        let budget = Some(32 * 1024);
        let plan = trainer.plan(&x, budget)?;
        let loss = trainer.step_mse(&x, &target, 0.01, budget)?;
        println!("时间长度 {steps}，块长 {}，估算峰值 {} 字节，损失 {}",
            plan.chunk, plan.estimated_peak_bytes, loss.to_cpu()?.item()?);
    }
    model.sync_to_cpu()?;
    Ok(())
}
```

- `Some(bytes)` 优先选满足预算且分块最少的方案，整段能放下时直接执行一次完整前反向。`None` 优先选估算峰值最低的方案。预算不足时，更新前返回最低估算开销。
- `step_mse` 使用完整输出的均方误差。自定义损失可用 `step_with_loss`，回调接收完整的预测张量，返回设备标量损失和与预测同形的上游梯度。每个训练步只调用一次损失回调。请保持回调为无副作用的 GPU 计算。
- 需要其他优化器时，在创建训练器之前调用 `model.optimizer(...)`，再用 `trainer.optimize_with_loss(&mut optimizer, &x, budget, loss)`。需要自行归约梯度时使用 `gradients_with_loss`，返回的参数梯度顺序与 `Accelerated::parameter_ids` 一致。
- 每次训练步从静息膜电位开始。前向按块运行，保留每个脉冲调用点的边界膜电位。共享参数的节点各自保留膜电位。在设备上拼接完整序列，时间平均读出按块长加权。反向逆序重算每个块，把初态梯度传给前一块，释放已使用的边界并累计参数梯度。所有块完成后只更新一次权重。
- 多层脉冲扫描在设备上执行块内的时间循环。主机仍负责按块提交和等待，以限制临时缓冲的驻留时间。张量无需在块间传回 CPU。分块执行不能嵌套在批录制或回放内。

## 预算口径和支持边界

估算覆盖一次训练的逻辑张量开销，沿图节点统计不同前向存储、逆向边和分支合并梯度、参数梯度与累加、边界膜电位、整体输出和损失种子。估计不含已有模型及优化器存储、驱动分配、算子内部临时空间、损失回调额外创建的张量和其他并发任务。整个输入、传入的目标和输出梯度仍需放入对应的设备缓冲区。用户需要给驱动和内核留出余量。分块可能改变浮点求和顺序。

支持单输入单输出、统一使用批优先或时间优先的确定性网络，包括标准脉冲层、可移植 FlexSn、Linear、残差与共享脉冲节点、逐元素变换、合并批与时间维后逐帧卷积及池化、时间平均读出与后续线性投影。会拒绝不能安全分块的结构，例如跨时间 Softmax、同时在多个时间步上统计均值和方差的 BatchNorm、随机层（包括分数最大池化）和未提供状态语义的自定义核。更换批量或每帧形状时重新创建训练器即可。需要在独立调用之间保留状态时使用 `spike_stream` 或 `spike_tape`。

## 设备校准和多卡预算

有明确设备预算时，可以在训练前校准一次。训练器会为相同的时间长度和预算记住通过试算的方案。

```rust
let budget = 128_u64 << 20;
let mut trainer = model.spike_trainer(&x)?;
let measurement = trainer.calibrate(&x, budget)?;
println!("{:?}", measurement.sampled_peak_bytes);
let loss = trainer.step_mse(&x, &target, 0.01, Some(budget))?;
```

校准在设备上执行代表性块的前向和反向，保留跨块边界与输出所需的空间。以试算前的已分配字节为基线，在前向和反向边界采样增量。`sampled_peak_bytes` 是采样最大值，采不到分配器数据时返回 `None`。它不包括任意损失函数、优化器工作区或驱动层的瞬时峰值。试算不调用用户损失，不更新权重或运行统计。遇到可捕获的显存分配失败会尝试更小的块，设备丢失和正式更新中的错误直接返回。避免在同一设备上并发运行其他任务干扰测量。

本机多卡使用 `SpikeTrainer::calibrate_replicas(&mut [(&mut a, &xa, budget_a), (&mut b, &xb, budget_b)])?`。所有副本需有相同的时间长度，批量和预算可不同。仅当所有设备都能执行同一分块方案时才更新各自的计划。

## 让自定义层参与分块

可移植 FlexSn 自动参与状态保存和重算。通过 `GpuRegistry` 注册的无状态逐帧层可在 `impl GpuOperator` 中实现 `fn frame_local(&self) -> bool { true }`。这要求前向和反向均确定、无副作用、保留批量及时间维度且不跨帧读取。跨时间归约、随机变换和修改运行状态的回调不能声明该属性。训练器只能检查形状，分块与整段的等价性由算子作者保证。

## 变长逐帧归一化

`FrameBatchNorm2d::dynamic` 接收 `[batch, time, channels, height, width]`。在 F32 GPU 路径上，`gpu.accelerate(&layer)?` 只需调用一次，后续每个输入的时间长度由张量形状决定。设备按时间步和通道并行归约每帧的批量及空间维度，按时间顺序更新运行均值、方差及计数器。反向时每一帧独立计算输入梯度，再按通道合并共享仿射参数梯度。前后向各自最多两次计算派发，主机不展开每一个时间步。

```rust
use xiyiml::{
    DType, Result, Tensor, nn::{BatchNorm2d, Module},
    snn::layer::{FrameBatchNorm2d, SequenceSteps},
};
use xiyiml_gpu::Gpu;

fn run(gpu: &Gpu) -> Result<()> {
    let steps = SequenceSteps::default();
    let bn = FrameBatchNorm2d::dynamic(BatchNorm2d::new(3, 1e-5, 0.1)?, &steps);
    bn.to_dtype(DType::F32)?;
    let model = gpu.accelerate(&bn)?;
    for t in [3, 8, 2] {
        let x = gpu.upload(&Tensor::full(&[2, t, 3, 4, 4], 0.4, DType::F32)?)?;
        model.forward(&x)?;
    }
    model.sync_to_cpu()?;
    assert_eq!(bn.module.num_batches_tracked.data_i64()?, [13]);
    Ok(())
}
```

逐帧归一化在分块前向期间使用私有的运行统计，整段反向成功后再提交。若损失回调报错或传入错误形状的梯度种子，可以更正后重试，计数器不会因此多记一遍。用户回调对外部资源的修改仍由调用方管理。

需要对照 CPU 时，先调用 `steps.set(t)?` 同步 CPU 的时间长度。固定层 `FrameBatchNorm2d::new` 仍校验指定步数。动态内核针对 F32 一阶训练。F16 与 BF16 紧凑图在该层临时展开为 F32 计算，运行统计保存在设备端。包含反馈边的 SNAS 仍按相应图执行。

使用支持 Vulkan 计算的硬件验证

```sh
cargo test --test snn_frame_batch_norm
cargo test --manifest-path crates/xiyiml-gpu/Cargo.toml --test spike_network_memory --test frame_batch_norm -- --ignored
```
