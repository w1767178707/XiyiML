# 脉冲模型的 CPU 与 GPU 计算图

先在 CPU 上构造模型、设置训练或评估模式并加载权重，再用 `gpu.accelerate(&net)?` 编译。模型结构、模式或主机权重改变后需要重新编译。测试使用 Vulkan 硬件和 F32。每次前向都从新的脉冲状态开始。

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

### SNAS 与逐帧统计量

`SnasNetConfig::build` 使用配置中的 `steps`，训练时直接调用 `gpu.accelerate(&net)?`。独立单元使用 `config.build_unrolled(channels, steps, &mut rng)?`。反馈电压与延迟连接参与跨帧求导，最后一帧的反馈边仍需更新运行统计量。展开图的大小随帧数增长，更改时长后需重建。

自定义网络可用 `snn::layer::FrameBatchNorm2d::new(bn, steps)?`，输入采用 `[B,T,C,H,W]`。训练时同一层按顺序执行 T 次。评估且使用运行统计量时可以合并帧。`MultiStep<BatchNorm2d>` 保留动态长度的 CPU 语义，GPU 上仅支持使用固定统计量的评估路径。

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

每个搜索阶段只调用一次 `dgs_init_stage`，该方法会复制候选权重并重新初始化 logits。阶段内可以重复调用训练方法。主头和辅助头的输出顺序与 `forward_with_aux` 一致，梯度需分别传入。只需要主头时使用 `stage.graph()?`。同步后在 CPU 上调用 `dgs_finish_stage` 选择方向，再通过 `net.fixed_classifier()?.graph()` 编译固定分支。请将分类器对象保存在局部变量中，使其生命周期覆盖计算图。改变模式、搜索阶段或斜率后重建图。独立搜索单元仍走 CPU。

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
