# GPU 双精度脉冲神经元

需要能区分很小的电压或参数差异时，可在支持 Vulkan `SHADER_F64` 的设备上绑定 F64 模型。用 `gpu.supports_cable_f64()` 查询支持情况。权重、静态浮点张量、输入和外部梯度都应使用 `DType::F64`。本路径的输入、状态、参数、梯度和跨样本归约保留双精度。硬发放的梯度取决于选择的替代函数。

## 整图训练

- `Device::Gpu(&gpu).bind_f64(&layer)?` 适用于独立神经元层或组合模型。用 `bind_graph_f64(&graph)?` 绑定借用本地模块的 `ForwardGraph`。没有可训练参数时也能显式选择 F64。
- 支持 [`FlexSn::portable`](snn-flex-gpu.md)、[`FlexSn::callback`](snn-flex-callback.md) 及其多通道版本。标准神经元可用 `SpikingLayer::sequence` 或 `SpikingLayer::rate` 包装 IF、参数化 IF、LIF、PLIF、QIF、EIF。
- `ModelRunner` 的 `vjp`、`jvp`、`hessian_vector_product` 和 `mse_hessian_vector_product` 沿用整图接口。输入和参数方向用 `ModelDirection`，参数顺序以 `parameter_ids()` 为准。仅需在设备上调用前向或一阶反向时，可使用 `forward_resident_f64` 和 `vjp_resident_f64`。
- 硬发放、比较、选择和有限循环使用前向选取的局部分支。无界 Rust 循环和主机动态内存分配仍需自行实现或留在 CPU。

## 跨调用轨迹与二阶方向导数

下面使用一层 PLIF，把五步输入分为 2 步和 3 步。目标是两段输出之和加上每步膜电位之和的 0.01 倍。方向只作用于 PLIF 的标量参数。二阶求导保留记录，随后可执行一阶反传和一次 Adam 更新。

```rust
use xiyiml::{DType, Result, Tensor, nn::{Module, StepMode}, snn::{Neuron, SpikingLayer}};
use xiyiml_gpu::{Device, Gpu, SpikeDirection64};

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut layer = SpikingLayer::sequence(Neuron::parametric_lif(
        2.5, false, Default::default(), DType::F64,
    )?);
    layer.set_step_mode(StepMode::TimeMajor);
    let mut runner = Device::Gpu(&gpu).bind_f64(&layer)?;
    let mut adam = runner.adam(Default::default())?;
    let upload = |shape: &[usize], value: f64| {
        gpu.upload_f64(&Tensor::full(shape, value, DType::F64)?)
    };
    let mut tape = adam.spike_tape_f64()?;
    let (a, va) = tape.forward_traced(&upload(&[2, 3], 0.6)?)?;
    let (b, vb) = tape.forward_traced(&upload(&[3, 3], 0.8)?)?;
    let da = upload(a.shape(), 1.)?;
    let db = upload(b.shape(), 1.)?;
    let dv = [Some(upload(va.shape(), 0.01)?), Some(upload(vb.shape(), 0.01)?)];
    let dw = upload(&[], 1.)?;
    let direction = SpikeDirection64 {
        parameters: &[Some(&dw)],
        ..Default::default()
    };
    let product = tape.hessian_vector_product(&[&da, &db], &dv, None, &direction)?;
    let grads = tape.backward_traced(&[&da, &db], &dv, None)?;
    adam.apply_gradients_f64(&grads.parameters)?;
    assert_eq!(product.inputs.len(), 2);
    Ok(())
}
```

`spike_tape_f64()` 适用于只有一个有状态脉冲位置的单输入单输出模型，可以在前后组合 Linear 等图节点。每次调用保留图中间值、随机层的采样记录和各脉冲位置的起始状态。反传按块在设备上重算脉冲轨迹。`forward_traced` 还会返回每步更新后的状态。

| 张量 | 标准神经元 | 自定义神经元 |
| --- | --- | --- |
| 初态、末态及对应梯度 | `[..单帧形状]` | `[状态数, ..单帧形状]` |
| 轨迹和轨迹梯度 | `[T, ..单帧形状]` | `[T, 状态数, ..单帧形状]` |

- 首次调用前用 `set_voltage` 设置初态。给定非零 `initial` 方向时须显式设置初态。输入方向按调用顺序给出，`None` 表示该项为零，整类方向为零可用空切片。
- 输出、轨迹和末态的系数都视为常量，末态系数与最后一步轨迹系数相加。传入平方损失的一阶梯度会漏掉损失自身的曲率。单次整图平方误差用 `mse_hessian_vector_product`。
- `detach` 保留当前状态并截断历史，`reset` 同时清除历史和状态。反传成功后仅保留末态，失败可以更正输入后重试。更新后新建会话，用 `set_voltage(&grads.voltage)` 继续训练。
- 使用 SGD 时直接从 `runner.spike_tape_f64()?` 建立会话，完成反传后用 `runner.apply_gradients_f64(&grads.parameters, lr)?` 更新。同一训练窗口只更新一次。

## 多层模型、分支和共享参数

对绑定好的 F64 模型或 Adam 调用 `spike_graph_tape_f64()?`。即使同一模块在图中使用多次，每个调用位置也有独立的状态。共享参数在每个位置、每次调用上产生的梯度会累加。下例中同一个 PLIF 用了两次，中间有一个非线性操作。

```rust
use xiyiml::{DType, Result, Tensor, nn::{ForwardGraph, Module, StepMode}, snn::{Neuron, SpikingLayer}};
use xiyiml_gpu::{Device, Gpu, SpikeGraphDirection64};

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    let cell = Neuron::parametric_lif(2.0, false, Default::default(), DType::F64)?;
    let mut spike = SpikingLayer::sequence(cell);
    spike.set_step_mode(StepMode::TimeMajor);
    let graph = ForwardGraph::build(|g, x| {
        let a = g.apply(x, &spike)?;
        let h = g.tanh(a)?;
        g.apply(h, &spike)
    })?;
    let mut runner = Device::Gpu(&gpu).bind_graph_f64(&graph)?;
    let mut tape = runner.spike_graph_tape_f64()?;
    assert_eq!(tape.sites(), &[0, 2]);
    let upload = |shape: &[usize], v| gpu.upload_f64(&Tensor::full(shape, v, DType::F64)?);
    let (a, va) = tape.forward_traced(&upload(&[2, 3], 0.6)?)?;
    let b = tape.forward(&upload(&[3, 3], 0.8)?)?;
    let da = upload(a.shape(), 1.)?;
    let db = upload(b.shape(), 1.)?;
    // 只给第一段第二个位置的轨迹加一项损失。
    let trace = [None, Some(upload(va[1].shape(), 0.01)?), None, None];
    let dw = upload(&[], 1.)?;
    let direction = SpikeGraphDirection64 {
        parameters: &[Some(&dw)],
        ..Default::default()
    };
    let product = tape.hessian_vector_product(&[&da, &db], &trace, &[], &direction)?;
    assert_eq!(product.initial.len(), 2);
    let grads = tape.backward_traced(&[&da, &db], &trace, &[])?;
    runner.apply_gradients_f64(&grads.parameters, 0.001)?;
    let mut next = runner.spike_graph_tape_f64()?;
    next.set_voltages(&grads.voltages)?;
    Ok(())
}
```

| 数据 | 传入和返回顺序 |
| --- | --- |
| 输入方向、输入梯度 | 先按调用，再按输入端口 |
| 输出梯度 | 先按调用，再按输出端口 |
| 轨迹梯度 | 先按调用，再按 `sites()` 列出的图节点位置 |
| 初态方向、末态梯度和 `voltages()` | 每个位置一项 |
| 参数方向、参数梯度 | 按模型参数顺序，共享参数只占一项 |

前向在同一个 Vulkan 提交段内对输入、输出和历史初态做独立快照。复用输入缓冲区或覆写返回的轨迹不会改变反传结果。`voltages()` 是当前状态的借用视图，只用于读取。梯度结果中的 `voltages` 是可以独立修改的副本。

录制期间权重必须保持固定。通过 `runner.optimizer_f64(...)` 另行绑定的优化器会在还有未结束的脉冲历史时拒绝更新或写回检查点。完成所有会话的 `backward`、`detach` 或释放会话后可继续。HVP 仍会保留历史。

多端口使用 `forward_many(&inputs)` 或 `forward_many_traced(&inputs)`。只传输出梯度时使用 `backward(&seeds, &[])`。不需要的轨迹或末态梯度可传空切片，部分位置为零用 `None`。指定初态方向前先调用 `set_voltages`。各段可以有不同的时间长度，但同一个位置的帧形状必须一致。

该接口对浮点输入的普通 F64 图自动传递有状态脉冲节点的边界。其它节点按单次图调用计算。显式循环图和 HH 的边界有各自的布局，不能通过此接口隐式延续。长序列可在更新前分段反传，或用 `detach()` 主动截断已记录的历史。

## 复现

```powershell
cargo test --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --test graph64 flex64 -- --ignored
cargo test --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --test spike_tape64 -- --ignored
```

[整图对照](../crates/xiyiml-gpu/tests/graph64/higher.rs)与[跨调用对照](../crates/xiyiml-gpu/tests/spike_tape64.rs)使用 CPU 双精度自动求导作参考。
