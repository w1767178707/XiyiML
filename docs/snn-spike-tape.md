# GPU 跨调用反向传播

`model.spike_tape()?` 适用于含因果时序层、标准 IF、LIF、PLIF、[可移植 FlexSn](snn-flex-gpu.md) 或[特殊神经元](snn-pointwise-cells.md) 的单输入单输出 F32 设备图。每次 `forward` 都延续上次的膜电位，同时保留当前调用的中间张量。最后一次 `backward` 从最后一块往前传递电位梯度，按参数槽累加梯度。共享神经元的两个调用位置拥有独立的电位，参数仍共享。

只需推理时可用 `model.spike_stream()?`，不保留反向历史。逐帧投票可以随模型跨块执行。延迟、滑窗 PSN、突触滤波和 NeuNorm 可在会话内自动续接历史。SRM 的单帧独立调用可直接加速，连续调用请通过 `GpuSrm` 显式传入带年龄信息的历史。

[可运行示例](../crates/xiyiml-gpu/examples/spike_trace_training.rs)将两个长度不同的分块合并反传，用输出误差和逐步电压共同训练 PLIF。

```sh
cargo run --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example spike_trace_training
```

F64 用户可以用 [`spike_tape_f64` 和 `spike_graph_tape_f64`](snn-f64.md) 做跨调用反传和二阶方向求导。前者适合只有一个脉冲位置的单输入单输出模型，后者还支持多层、分支、共享参数和多个输入输出端口。

## 一个窗口内分块训练

```rust
use xiyiml::{DType, Result, Tensor, snn::{Neuron, SpikingLayer}};
use xiyiml_gpu::Gpu;

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = SpikingLayer::sequence(Neuron::parametric_lif(
        2., false, Default::default(), DType::F32,
    )?);
    let mut model = gpu.accelerate(&layer)?;
    let x = gpu.upload(&Tensor::full(&[2, 10, 3], 0.625, DType::F32)?)?;
    let mut tape = model.spike_tape()?;
    let first = tape.forward(&x.narrow(1, 0, 4)?)?;
    let second = tape.forward(&x.narrow(1, 4, 6)?)?;

    // 这里的目标是全序列的平均平方脉冲值。
    let scale = 2.0 / (first.numel() + second.numel()) as f32;
    let da = first.scale(scale)?;
    let db = second.scale(scale)?;
    let grad = tape.backward(&[&da, &db], &[])?;
    drop(tape);
    model.apply_gradients(&grad.parameters, 0.01)?;
    model.sync_to_cpu()?;
    Ok(())
}
```

`grad.inputs` 按原始前向顺序排列。没有可微路径的槽为空。输出梯度必须与每块的输出同形状。梯度按所给种子直接相加，不自动按块数取平均。发放率层输出的是每块的均值。若目标是整段的平均发放率，应给每块的种子乘以 `块长度 / 总长度`。归一化、随机掩码和其他时间归约均按照单次调用执行，分块训练可能改变这些操作的数值。

若改用带状态的优化器，在进入训练循环前构造一次 `let mut opt = model.optimizer(xiyiml::optim::RmspropConfig::default())?;`。将 SGD 更新一行换为 `model.apply_optimizer_gradients(&mut opt, &grad.parameters)?;`。同一窗口只更新一次。完成反向之前请保持权重、运行模式和输入电位缓冲区不变。

## 边界梯度与截断

- 初次调用前用 `tape.set_voltages(&states)?` 显式指定初态，或使用各层默认初态。标准脉冲层的状态为该层输入去掉时间轴之后的形状。其他层的布局见下表。状态数按图中有状态层的调用位置计算，顺序与 `tape.voltages()` 一致。
- `tape.backward(&seeds, &[])?` 表示损失只依赖输出。若还依赖末态，请传入每个位置的可选电位梯度，例如双层图使用 `&[None, Some(dv)]`。即使脉冲输出已被 `detach`，独立的末态损失仍可传回输入。
- 若将长序列拆成若干训练窗口，先计算后一个窗口的反向，再将 `grad.initial` 传给上一个窗口的 `backward`。同一串连续反向之间不要更新权重。
- 成功反向后清空已用的历史并保留末态。也可调用 `tape.detach()` 丢弃已记录的前缀，仅让后续块参与求导。调用 `tape.reset()` 同时清除历史和电位。应用更新后重建会话，用 `tape.set_voltages(&grad.voltages)?` 在新的权重下继续下一窗口。
- 每次前向会在设备端保存输入和中间值。时间窗口过长时建议缩小窗口或使用预算分块。其他递归模型、未声明逐帧语义的 GPU 回调或混合 CPU 回退图需要各自的显式状态接口。该训练会话遇到不支持的模型会提前报错。

## 让每一步的膜电压参与损失

CPU 使用 `cell.store_v_seq(true)` 和 `cell.v_seq()?`。GPU 按调用选择是否取回轨迹，`forward_traced` 的第二个返回值保持在设备上。`state_slots()` 列出调用点，顺序与 `voltages()` 和反向种子一致。普通神经元返回 `[T, ..单帧形状]`，多状态单元返回 `[T, 状态数, ..单帧形状]`。改变输入布局或使用发放率读出都不改变轨迹布局。`Single` 的轨迹保留长度为 1 的时间轴。

以下代码用于只有一个有状态调用点的模型。损失是两块输出的平方和，加上第一块各步膜电压平方和的 0.01 倍。

```rust
use xiyiml::Result;
use xiyiml_gpu::{Accelerated, GpuTensor, SpikeTapeGradients};

fn gradients(model: &Accelerated<'_>, a: &GpuTensor, b: &GpuTensor)
    -> Result<SpikeTapeGradients>
{
    let mut tape = model.spike_tape()?;
    let (ya, states) = tape.forward_traced(a)?;
    let yb = tape.forward(b)?;
    let dva = [Some(states[0].scale(0.02)?)];
    tape.backward_traced(&[&ya.scale(2.)?, &yb.scale(2.)?], &[&dva, &[]], &[])
}
```

- 外层种子按调用的先后排列。`&[]` 跳过整块，`None` 跳过一个调用点。末态梯度与最后一步的轨迹梯度相加。
- `backward` 保持原语义。`backward_traced` 也可为普通 `forward` 传入轨迹种子。种子形状错误时仍可更正后重试。
- 标准 IF、LIF、PLIF 和可移植 FlexSn 都可使用 `StepMode::Single`。普通 GPU `model.forward` 将每次请求视为独立输入。连续推理使用同一个 `model.spike_stream()?`，连续训练使用同一个 `model.spike_tape()?`。完成训练窗口并释放会话后，已绑定的 F32 模型可用 [`model.eval()?` 与 `model.train()?`](snn-gpu-graphs.md) 切换模式。

## 自动续接时序层

以下形状用 `F` 表示去掉时间轴后的单帧形状。`forward_traced` 为每个有状态调用点返回更新后的历史，在表中形状前加一维 `T`。首次调用时可省略初态。窗口会在左侧补零，队列按从旧到新的顺序保存，即使一次输入比窗口短也能连续使用。

| 层 | 一个槽中的状态 |
| --- | --- |
| `Delay(k)` | `[k, ..F]`，待输出的输入帧 |
| `Psn::sliding(k)` | `[k-1, ..F]`，下次投影所需的历史输入 |
| `SynapseFilter` | `F`，累积电流 |
| `NeuNorm` | `[B, 1, H, W]`，跨通道统计 |

零延迟、宽度为 1 的滑窗和逐帧投票不占状态槽。四种时间布局都支持一阶跨块反传。滑窗 PSN 的发放率以当前块为单位。稠密或带全局掩码的时间投影不能保证分块后行为等价，会在建立会话时返回错误。紧凑 FP16 路径的状态类型与支持范围见[原生半精度训练](snn-native-f16.md)。

## 跨调用二阶方向导数

F32 标准脉冲层和可移植神经元可在同一份记录上执行多次海森矩阵向量积（HVP），再做一次普通反传。以下函数假设已经调用两次 `forward`，模型只有一个可训练参数。`da` 和 `db` 是两段输出的固定系数，`dva` 是第一段轨迹的固定系数，`dw` 与该参数同形状。

```rust
use xiyiml::Result;
use xiyiml_gpu::{GpuTensor, GraphDirection, SpikeTape, SpikeTapeGradients};

fn product(tape: &SpikeTape<'_, '_>, da: &GpuTensor, db: &GpuTensor,
           dva: GpuTensor, dw: &GpuTensor) -> Result<SpikeTapeGradients> {
    let direction = GraphDirection { inputs: &[], parameters: &[Some(dw)] };
    tape.hessian_vector_product(
        &[da, db], &[&[Some(dva)], &[]], &[], &direction, &[],
    )
}
```

- 输出、轨迹和末态的系数被视为常量，目标是对应内积之和。将平方损失的一阶梯度作为固定系数会漏掉损失函数自身的曲率。单次整图均方误差请直接使用 `model.mse_hessian_vector_product`。
- `direction.inputs` 对应各次调用，`direction.parameters` 对应 `model.parameter_ids()`。末尾的初态方向按 `state_slots()` 排列，非零初态方向需在首次前向前设置 `set_voltages`。省略某类方向用空切片，省略单项用 `None`。返回值的 `inputs`、`parameters`、`initial` 是乘积，`voltages` 是前向末态。
- 使用解析规则传播方向和伴随量，硬发放沿用所选替代梯度的导数。标准和可移植脉冲层可与 Linear、卷积、常用激活、池化、归一化和形状变换组合。上表中的四种因果时序层同样支持跨块 HVP，初态、轨迹和末态沿用一阶接口的形状。稠密 PSN 和全局掩码 PSN 仍需整段执行。
- 在同一份记录上重复计算 HVP 时，Dropout 及其通道和 Alpha 变体沿用前向种子，RReLU 沿用负半轴斜率，随机分数最大池化沿用已选择的位置。BatchNorm 和逐帧 BatchNorm 不会重复写入运行统计。更正错误种子后可以重试，随后仍能在该记录上完成一阶反传。重新调用 `forward` 仍然会按当前模式推进随机流和运行统计。
- 仅支持可以重建方向导数的层。任意外部注册内核、带额外隐状态的循环模型和专用逐帧时间归一化网络仍有限制。推荐用[跨调用二阶测试](../crates/xiyiml-gpu/tests/tape_higher.rs)检查自定义组合。

## 回归

```powershell
cargo test --manifest-path crates/xiyiml-gpu/Cargo.toml --test spike_stream_training --test spike_trace --test flex_higher --test temporal_stream --test tape_higher -- --ignored
```

测试覆盖共享 PLIF、Linear、SGD、RMSprop、发放率、截断、边界梯度、错误种子重试、单步及三种序列布局、时序层历史、二阶方向导数和 32 步专用内核。

## 可移植神经元的状态

每个有状态的 FlexSn 调用点占用一个槽。`tape.voltages()[i]` 的形状是 `[状态数, ..单帧形状]`，以声明顺序保存所有状态。例如批量为 8、通道数为 64 的双状态神经元对应 `[2, 8, 64]`。多路输入沿额外的通道维拆开后再计算单帧形状。`set_voltages`、`backward` 的末态梯度和返回的 `initial` 均沿用该布局。初次调用省略初态时使用表达式中的初值。无状态的表达式不占槽。

`StepMode::Single` 可逐帧调用 `tape.forward`，每次传入一帧。使用 `tape.detach()` 保留状态并截断历史。只需推理时，使用 `model.spike_stream()?` 可以避免保存反向所需的中间值。
