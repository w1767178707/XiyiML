# CPU 脉冲神经网络 · Spiking neural networks

[事件与语音 · Events](snn-events.md) · [Transformer 转换 · Conversion](snn-conversion.md) · [监测与算量 · Monitoring](snn-stats.md)

`xiyiml::snn` 与框架的张量、自动微分、优化器和 SafeTensors 共用一套接口。神经元可接入 `SpikingLayer`，用 17 种二值发放替代梯度之一通过时间训练输入连接。连续模型保留完整动作电位，复位模型在发放时重置指定状态。

Backpropagation through time (BPTT) uses hard firing events and a choice of 17 surrogate derivatives. Physical coefficients in configuration structs are fixed. You can differentiate currents, floating initial states and synaptic weights. KLIF, PLIF, parametric IF and SRM also expose trainable internal parameters.

## 神经元选择 · Choosing a cell

下表中的方法属于 `Neuron`。配置类型均可用 `Default::default()` 创建。Each constructor returns a `Result`. The state order matches the explicit-state API.

| 模型 / Model | 构造 / Constructor | 状态与动力学 / State and dynamics |
| --- | --- | --- |
| IF | `integrate_and_fire(config)` | `v`，累加输入 / input accumulation |
| LIF | `lif(tau, decay_input, config)` | `v`，固定衰减 / fixed leak, `tau > 1` |
| PIF | `pif(PifConfig)` | `v, refractory_left`，无泄漏电容 / perfect integrator |
| 参数化 IF / Parametric IF | `parametric_if(gain, config, dtype)` | `v`，可学习输入增益 / gain `exp(w)` |
| PLIF | `parametric_lif(init_tau, decay_input, config, dtype)` | `v`，可学习衰减 / `sigmoid(w) = 1 / tau` |
| KLIF | `klif(tau, decay_input, scale_reset, config, dtype)` | `v`，可学习充电增益 / trainable gain after charging |
| LIAF | `liaf(tau, decay_input, threshold_related, activation, config)` | `v`，连续输出与脉冲复位 / analog output, spike-triggered reset |
| 三值发放 / Signed | `ternary_if(config)`, `ternary_lif(tau, decay_input, config)` | `[v]`，正负阈值 / positive and negative spikes |
| 半阈值初态 / Half-threshold IF | `half_threshold_if(threshold, surrogate, detach_reset)` | `[v]`，初值为阈值的一半 / soft reset |
| ILIF | `ilif(tau, threshold, maximum, window, detach_reset)` | `[v]`，多级发放计数 / integer spike counts |
| 逐通道阈值 / Activation-aware IF | `activation_aware_if(threshold, offset, axis, reset, surrogate, detach_reset)` | `[v]`，按单帧指定通道轴 / thresholds and offsets can be parameters |
| 非脉冲读出 / Analog readout | `non_spiking_if()`, `non_spiking_lif(tau)` | `[v]`，直接读出膜电位 / no threshold or reset |
| CUBA-LIF | `cuba_lif(current_decay, voltage_decay, config)` | `[v, current]`，突触电流与电压各自衰减 / separate synaptic and membrane decay |
| RAF | `raf(b, omega, dt, config)` | `[v, u]`，阻尼谐振 / damped rotation followed by an input impulse |
| CLIF | `clif(tau, threshold, surrogate)` | `[v, m]`，互补记忆 / complementary memory |
| ALIF | `alif(tau, decay_input, trace_decay, beta, config)` | `[v, trace]`，阈值随历史发放升高 / adaptive threshold |
| QIF | `qif(QifConfig)` | `v`，二次反馈 / quadratic feedback |
| EIF | `eif(EifConfig)` | `v`，指数电流 / exponential current |
| [Hodgkin–Huxley](https://raw.githubusercontent.com/neuronsimulator/nrn/master/src/nrnoc/hh.mod) | `hodgkin_huxley(HhConfig)` | `v,m,h,n`，钠、钾、漏电流 / Na, K and leak currents |
| [Wang–Buzsáki](https://www.cns.nyu.edu/wanglab/publications/pdf/wang_buzaski1996.pdf#page=2) | `wang_buzsaki(WangBuzsakiConfig)` | `v,h,n`，钠激活取瞬时稳态 / instantaneous Na activation |
| [Morris–Lecar](https://sites.pitt.edu/~phase/bard/bardware/tut/newstyle.html) | `morris_lecar(MorrisLecarConfig)` | `v,w`，瞬时钙激活 / instantaneous Ca activation |
| [Morris–Lecar, three states](https://models.physiomeproject.org/e/3c/morris_1981.cellml/@@cellml_codegen/Python) | `morris_lecar_full(MorrisLecarFullConfig)` | `v,m,n`，钙和钾均有门控动力学 / dynamic Ca and K gates |
| [Hindmarsh–Rose](https://pubmed.ncbi.nlm.nih.gov/6144106/) | `hindmarsh_rose(HindmarshRoseConfig)` | `x,y,z`，快慢变量与簇发 / slow adaptation and bursting |
| [AdEx](https://brian2.readthedocs.io/en/2.9.0/examples/frompapers.Brette_Gerstner_2005.html) | `adex(AdExConfig)` | `v,w`，指数激活和适应电流 / adaptation current |
| [Izhikevich](https://www.izhikevich.org/publications/spikes.pdf) | `izhikevich(IzhikevichConfig)` | `v,u`，恢复变量和发放增量 / recovery and spike increment |
| [IFB](https://journals.physiology.org/doi/full/10.1152/jn.2000.83.1.588) | `ifb(IfbConfig)` | `v,h`，T 型钙通道与反跳簇发 / integrate-and-fire-or-burst |
| [电导型 / Conductance-based LIF](https://nest-simulator.readthedocs.io/en/v3.9/models/iaf_cond_exp.html) | `conductance(ConductanceConfig)` | `v,g_e,g_i`，兴奋与抑制性电导 / excitatory and inhibitory conductances |
| [SRM](https://neuronaldynamics.epfl.ch/online/Ch6.S4.html) | `srm(SrmConfig, dtype)` | `SrmState`，输入、发放历史、发放后年龄和电压 / histories, age and voltage |

对 IF、LIF、参数化 IF、PLIF、QIF、EIF，`Reset::Hard(v)` 将初始电位与发放后的电位设为 `v`。如果该值转换到输入 dtype 后溢出，调用会返回错误，并保留原状态。`Reset::Soft` 从零开始，发放后减去阈值。`detach_reset` 控制复位中的脉冲是否参与求导。`decay_input` 控制输入电流是否也按时间常数衰减。

## 生物物理模型训练 · Training with membrane dynamics

下面以 10 µA/cm² 恒定电流驱动 HH 神经元 10 ms，用末端电压误差和发放计数训练输入增益。The gain is the trainable synaptic weight. Each call starts from the equilibrium gates at the configured initial voltage.

```rust
use xiyiml::{
    Result, Tensor, optim::{Optimizer, Sgd},
    snn::{HhConfig, Neuron, Solver, Surrogate},
};

fn main() -> Result<()> {
    let cell = Neuron::hodgkin_huxley(HhConfig::default())?
        .with_solver(Solver::Rk4, 2)?
        .with_surrogate(Surrogate::ATan { alpha: 0.1 })?;
    let input = Tensor::new(vec![10.; 400], [400, 1])?;
    let gain = Tensor::parameter(vec![1.], [])?;
    let mut sgd = Sgd::new(vec![gain.clone()], 0.001)?;
    sgd.zero_grad();
    let (spikes, [v, _m, _h, _n]) = cell.multi_step_trace(&input.mul(&gain)?, None)?;
    let voltage_error = v.select(0, 399)?.add_scalar(65.)?.square()?.mean()?;
    let count_error = spikes.sum()?.add_scalar(-2.)?.square()?;
    voltage_error.scale(0.01)?.add(&count_error)?.backward()?;
    sgd.step()?;
    println!("spikes = {}, gain = {}", spikes.sum()?.item()?, gain.item()?);
    Ok(())
}
```

- `dt` 是一帧的时长。默认每帧一次 RK4 积分。`with_solver(Solver::Midpoint, 4)` 将一帧等分为四个子步，也可选 Euler 或 RK4。输入电流在帧内恒定。PIF 按不应期结束后剩余的时间精确积分，计时器固定为 F64。Izhikevich 可设 `recovery_after_voltage = true` 并选择 Euler，按更新后的电压计算恢复变量。
- HH、Wang–Buzsáki、Morris–Lecar、HR 按子步起点低于阈值且终点达到阈值计一次发放。它们保留波形。AdEx、Izhikevich、IFB、电导型和 PIF 在子步末检查发放并复位。每帧输出是各子步的计数之和，`rate` 得到每帧平均次数。时间步过大可能漏掉发放，研究时应减小步长复查收敛性。
- HH、Wang–Buzsáki、Morris–Lecar、IFB 使用 ms、mV、µA/cm²。HR 为无量纲。电导型输入末轴为 `[I, Δg_e, Δg_i]`，单位分别是 pA、nS、nS。每帧只在开始时加入一次非负电导增量，电导跨复位保留。

The solver holds current constant for each frame and evaluates events at substep boundaries. Increase the substep count to check convergence. Continuous waveforms count upward threshold crossings. Reset cells emit at most once per substep. For conductance input `[T, ..., 3]`, the last axis holds applied current (pA) and two nonnegative synaptic increments (nS), applied once at frame onset. The output is `[T, ...]`. The default integrator is RK4. PIF uses the exact active part of each interval after its refractory clamp expires. The numerical solver uses F64 internally and stores frame states in the input dtype except for the F64 refractory clock.

## 脉冲响应模型 · Spike response model

`epsilon[age][lag]` 处理当前和历史输入。`eta` 叠加历史脉冲的膜电位响应，`threshold_kernel` 对动态阈值做同样的叠加。后二者都从上一帧开始。`age` 是上次发放后已过的完整帧数，超过行数或从未发放时选择最后一行。`absolute_refractory` 指定发放后禁止再次发放的帧数。三个核默认可学习，`trainable = false` 可将其固定。

For each lane, SRM evaluates the sampled kernels over their configured finite supports. A spike occurs when the voltage reaches the dynamic threshold outside the absolute refractory period. The integer age selects a kernel row and has no gradient. Set `detach_reset` to cut gradients through previous spikes. Histories in `SrmState` are newest first.

```text
v[t] = resting + Σ(k≥0) ε[age,k] x[t−k] + Σ(k≥1) η[k−1] s[t−k]
θ[t] = threshold + Σ(k≥1) threshold_kernel[k−1] s[t−k]
```

## 小批量训练 · Minibatch training

```rust
use xiyiml::{DType, Result, Tensor, nn::{Linear, Module, Sequential}, optim::{Adam, Optimizer},
             loss, random::Rng, snn::{Neuron, NeuronConfig, SpikingLayer}};

fn main() -> Result<()> {
    let mut rng = Rng::new(7);
    let neuron = Neuron::parametric_lif(2.5, true, NeuronConfig::default(), DType::F64)?;
    let model = Sequential::new()
        .add(Linear::new(2, 4, true, &mut rng)?)
        .add(SpikingLayer::rate(neuron))
        .add(Linear::new(4, 2, true, &mut rng)?);
    let currents = Tensor::ones(&[2, 8, 2])?;
    let mut optimizer = Adam::new(model.trainable_parameters()?, 0.01)?;
    optimizer.zero_grad();
    loss::cross_entropy(&model.forward(&currents)?, &[0, 1])?.backward()?;
    optimizer.step()
}
```

`SpikingLayer` 接收 `[batch, time, ...]`。使用 `sequence` 构造中间层可保留所有时间步，使用 `rate` 对时间求均值得到 `[batch, ...]`。每次调用从复位电位开始，不同小批量相互独立。标准训练器 `train::fit` 可以直接训练这样的模型，包括 PLIF 的 `w`。[从事件序列训练、保存和加载分类器](../examples/spiking_classifier.rs)

Use `SpikingLayer::sequence` between layers to retain the batch-first time axis, or `SpikingLayer::rate` to pool spikes into firing rates. Both start a fresh sequence on each call. The ordinary trainer, optimizers and weight APIs operate on the same parameter handles, including the learnable PLIF decay.

## 逐时间步分类 · Per-step classification

`TemporalCrossEntropy` 对每个时间步的分类损失求均值。标签在时间步间共享。对带空间维度的序列，每个位置可以有自己的标签。I64 标签 `-100` 会被忽略；整个批次均被忽略时，损失为 NaN，梯度为零。

Use `BatchFirst` with a sequence layer followed by a linear readout. Use `TimeFirst` with the explicit-state API. For spatial predictions, logits have shape `[B,T,C,...]` or `[T,B,C,...]` and labels have shape `[B,...]`. Pass `criterion.as_loss_fn()` to `train::fit_with_options` for minibatch training.

```rust
use xiyiml::{
    Result, Tensor, nn::{Criterion, Linear, Module, Sequential}, optim::{Adam, Optimizer},
    random::Rng, snn::{Neuron, QifConfig, SpikingLayer, TemporalCrossEntropy},
};

fn main() -> Result<()> {
    let mut rng = Rng::new(3);
    let model = Sequential::new()
        .add(SpikingLayer::sequence(Neuron::qif(QifConfig::default())?))
        .add(Linear::new(2, 2, true, &mut rng)?);
    let mut adam = Adam::new(model.trainable_parameters()?, 0.01)?;
    let events = Tensor::new(vec![3., 0., 2., 0., 0., 3., 0., 2.], [2, 2, 2])?;
    let labels = Tensor::from_i64(vec![0, 1], [2])?;
    adam.zero_grad();
    TemporalCrossEntropy::BatchFirst.forward(&model.forward(&events)?, &labels)?.backward()?;
    adam.step()
}
```

时间监督的损失与梯度使用 SpikingJelly 的 CPU 实现生成参考值。 [SpikingJelly temporal efficient training cross entropy](https://spikingjelly.readthedocs.io/zh-cn/0.0.0.0.14/sub_module/spikingjelly.activation_based.functional.html#spikingjelly.activation_based.functional.temporal_efficient_training_cross_entropy)

## 流式与分段序列 · Streaming and truncated BPTT

- `single_step` 接收一个时间步；`multi_step` 接收时间优先的 `[time, ...]` 输入。这两个入口保留最终膜电位，后续调用会继续同一条序列。
- 新样本或独立批次开始前调用 `reset()`。对长序列分段训练时，先完成本段反向，再调用 `detach_state()` 保留数值并截断跨段求导。
- `single_step_with_state` 和 `multi_step_with_state` 返回 `(spikes, state)`。普通 IF 系列使用单个电压张量，多状态模型按表中顺序使用张量数组，SRM 使用 `SrmState`。`multi_step_trace` 适用于 `StatefulNeuron`，返回各帧结束时的全部状态。显式调用不修改内部状态。

The streaming methods carry the entire state across calls. Use `reset()` between independent streams and `detach_state()` to truncate BPTT. The explicit-state methods leave the stored stream untouched. Use `xiyiml::no_grad` for inference. SafeTensors stores model weights including trainable gains, decay and kernels. Supply the cell configuration and any live stream state separately.

### 切换执行模式 · Switching execution modes

`set_step_mode` 沿 `Sequential` 切换支持对应模式的子层。`Single` 每次输入一帧，保留流式状态。切换独立样本时用 `reset_net`。需要保留数值并截断历史梯度时用 `detach_net`。完整序列的 `SpikingLayer` 默认采用批次优先布局，每次从初态计算。

```rust
use xiyiml::{Result, Tensor, nn::{Module, Sequential, StepMode},
    snn::{NeuronConfig, base::{BaseNode, Integrate},
          functional::{detach_net, reset_net, set_step_mode}}};

fn main() -> Result<()> {
    let cell = BaseNode::new(Integrate, NeuronConfig::default())?;
    let mut model = Sequential::new().add(cell);
    set_step_mode(&mut model, StepMode::Single);
    let x = Tensor::parameter(vec![0.6], [1, 1])?;
    assert_eq!(model.forward(&x)?.item()?, 0.0);
    detach_net(&model)?;
    assert_eq!(model.forward(&x)?.item()?, 1.0);
    reset_net(&model);
    set_step_mode(&mut model, StepMode::TimeMajor);
    let frames = Tensor::stack(&[x.clone(), x], 0)?;
    let spikes = model.forward(&frames)?;
    assert_eq!(spikes.data(), [0.0, 1.0]);
    spikes.sum()?.backward()
}
```

Use `try_set_step_mode` to check registered children before switching layouts. Implement `Module::temporal_memory` for a custom stream, `named_children` for state traversal and `visit_step_children` for mutable layout propagation. The traversal visits shared modules once. Ordered frame containers keep the inner module in single-step mode.

### 多路流式推理 · Interleaving streams

同一组权重可以服务多条输入流。先切换为单步模式，再为每条流保留一份 `Memories`。下面交替处理 A 和 B，两条流互不累加电压。

```rust
use xiyiml::{Result, Tensor, nn::StepMode, no_grad,
    snn::{Neuron, NeuronConfig, SpikingLayer,
          functional::{extract_memories, to_functional_forward, try_set_step_mode}}};

fn main() -> Result<()> {
    let mut net = SpikingLayer::sequence(
        Neuron::integrate_and_fire(NeuronConfig::default())?
    );
    try_set_step_mode(&mut net, StepMode::Single)?;
    let run = to_functional_forward(&net);
    let mut a = extract_memories(&net)?;
    let b = a.clone();
    let x = Tensor::new(vec![0.6], [1, 1])?;
    no_grad(|| -> Result<()> {
        let (y, state) = run(&x, &a)?;
        a = state;
        assert_eq!(y.item()?, 0.0);
        assert_eq!(run(&x, &b)?.0.item()?, 0.0);
        assert_eq!(run(&x, &a)?.0.item()?, 1.0);
        Ok(())
    })
}
```

快照在内存中保留计算图和已注册的随机数状态。`load_memories` 校验名称与类型。`with_memories` 在回调退出时恢复原流。快照共享张量存储，应替换状态值并避免原地修改。模型参数、归一化统计量和监视器记录独立管理。默认 SafeTensors 权重文件不保存活动输入流。

Snapshots preserve graph connections and registered RNG states. Use `no_grad` for inference. For custom layers, register named tensor slots in `base::MemoryModule` or implement `TemporalMemory::memory_slots`. See [stream isolation and gradient tests](../tests/snn_memories.rs).

`base::Charge` 可定义电压更新、发放和复位。`PopulationNode` 支持群内反馈与有色噪声，`MpbnBaseNode` 支持膜电位归一化。自定义替代梯度见[可训练参数示例](../tests/snn_runtime.rs)。

Use `SurrogateFunctionBase` to switch a custom differentiable primitive between continuous output and hard spikes. A `StatefulEncoder` generates one period from the first sample and repeats it until reset. Use `StatelessEncoder` to apply a module directly.

## 输入和编码 · Events and encoding

`events::EventStream::load(path, format)` 读取本地事件文件。选择 `EventFormat::NMnist`、`Cifar10Dvs` 或 `Dvs128Gesture`，标签和手势区间由调用方提供。时间戳单位为微秒，`window(start, end)` 左闭右开。`frames(Binning::Time(16), DType::F32)` 输出 `[16,2,H,W]`，将同一像素同一极性的事件累加。用 `weighted_frames` 对每个事件的权重求导。

Use `Binning::Time(k)` for k equal-time bins, `Count(k)` for k bins by event count or `Duration(us)` for fixed intervals. The two channels store negative and positive events. Supply local [N-MNIST](https://neuromorphicsystems.github.io/land/n-mnist), CIFAR10-DVS (AEDAT 2) or DVS128 Gesture (AEDAT 3.1) recordings and labels separately. See the [event file readers in Tonic](https://tonic.readthedocs.io/en/latest/_modules/tonic/io.html) for format details.

静态输入可用 `encoding::Latency`、`PoissonEncoder` 或 `weighted_phase` 编码。`PeriodicEncoder` 循环播放已有序列，`sigma_delta` 编码时间变化。编码器输出时间轴在前。The encoders return time-major sequences. Use `PoissonEncoder::state` and `restore` to replay a random sequence.

### 标签、窗口与批处理 · Labels, windows and batching

`EventDataset::from_folders` 从类别子目录建立索引，按批读文件。数字目录保留原标签，其他名称按字典顺序从零编号。训练集和验证集应使用同一组目录名。如果类别映射不同，用 `EventDataset::new` 明确指定 `EventSample` 的路径、标签及可选时间窗。对 DVS128 Gesture，使用 `gesture_split` 读取原始划分清单和同目录下的 `*_labels.csv`，或用 `gesture_recording` 指定单个录像及其标注文件。标签 1 到 11 会转换为 0 到 10。

`batches(16, Binning::Time(8), DType::F32, Some(42))?` yields shuffled pairs of frames `[B,8,2,H,W]` and Int64 labels `[B]`. Pass `None` for stable file order. The last batch can be smaller. Use fixed frame counts for clips of unequal duration. `Duration` requires matching lengths within each batch. [Train and evaluate on local N-MNIST files](../examples/spiking_events.rs).

| 接口 · API | 时间边界 · Time boundaries |
| --- | --- |
| `frames_in(start..end, Time(k), dtype)` | 保留两端静默。Divide the full half-open window into k equal bins. |
| `frames_in(start..end, Duration(us), dtype)` | 按窗口起点计时。The final bin can be shorter. |
| `SpikingJellyTime(k)` | 筛选后以首末事件的时间差整除 k，余量归末帧。If the step is zero, all events go to the final bin. |
| `weighted_frames_in` | 权重对应整段原始事件。Gradients outside the selected interval are zero. |
| `time_surface(at, tau, dtype)` | 每个极性和像素保留最近事件的指数衰减值。Includes events at the requested timestamp. |

对 `Binning` 做穷举匹配的代码需增加 `SpikingJellyTime` 分支。Add this variant to exhaustive matches on `Binning`.

## 视觉模型 · Vision models

模型构造器返回 `nn::Sequential`，每次前向从初态开始。默认 `Readout::Mean` 输出 `[B,classes]`，换成 `Readout::Sequence` 可保留 `[B,T,classes]` 供逐帧损失使用。输入是浮点事件帧或静态图像的时间序列。用 `net.to_dtype(DType::F32)?` 同时转换参数和浮点缓冲区。预设生成可训练的新权重，未附预训练参数。

| Constructor | Architecture |
| --- | --- |
| `VotingNetConfig::new(dataset, channels)` | PLIF, time-shared dropout and voting for MNIST, Fashion-MNIST, N-MNIST, CIFAR-10, CIFAR10-DVS or DVS128 Gesture |
| `VggConfig::new(depth, classes)` | VGG-11/13/16/19 with optional batch normalization and adjustable classifier size |
| `ResNetConfig::new(depth, connection, classes)` | ResNet-18/34/50/101/152 with post-addition firing or SEW Add, And and IAnd connections |
| `SpikformerConfig::default()` | Four convolutional stages, relative positional encoding, multi-head spiking self-attention and residual MLPs |

The following small network accepts a two-channel image. For recorded data, pass `[B,T,C,H,W]` directly. `static_frames` repeats the image with shared gradients. Set `cell.kind` to `If`, `Lif` or `Plif` and use `cell.config` for threshold, reset and surrogate choices. Each PLIF layer owns its own trainable time constant.

```rust
use xiyiml::{Result, Tensor, nn::Module, random::Rng, snn::models::*};

fn main() -> Result<()> {
    let mut cfg = ResNetConfig::new(ResNetDepth::R18, Connection::Add, 10);
    cfg.in_channels = 2;
    cfg.width = 4;
    cfg.small_stem = true;
    cfg.cell.kind = CellKind::Plif { init_tau: 2.0, decay_input: true };
    let net = cfg.build(&mut Rng::new(5))?;
    let frames = static_frames(&Tensor::ones(&[2, 2, 12, 12])?, 3)?;
    let logits = net.forward(&frames)?;
    assert_eq!(logits.shape(), [2, 10]);
    logits.square()?.mean()?.backward()
}
```

`spiking_self_attention` 接受 `[B,T,C,L]` 输入，包含投影、归一化、发放和输出投影。若已有 Q、K、V 脉冲，沿通道拼接成 `[B,T,3*C,L]` 后用 `spike_attention`。The core computes `(V Kᵀ) Q × scale` separately per head, with a square intermediate over channels per head. The [offline comparisons](../tests/snn_models.rs) check training and evaluation against [SpikingJelly](https://spikingjelly.readthedocs.io/zh-cn/latest/APIs/spikingjelly.activation_based.model.html). SEW IAnd uses skip × (1 − branch) in basic blocks and branch × (1 − skip) in bottlenecks.

## 自定义递推 · Custom recurrence

`FlexSn` 可注册参数和缓冲区。下例的衰减系数参与训练，阈值随模型权重保存。显式序列接口按时间在前排列，`chunked` 最后一个参数控制分段时是否截断梯度。把单元放入 `SpikingLayer::sequence` 或 `SpikingLayer::rate` 即可使用批次在前的训练器。

```rust
use xiyiml::{Result, Tensor, snn::{Surrogate, flex::FlexSn}};

fn main() -> Result<()> {
    let decay = Tensor::parameter(vec![0.8], [])?;
    let cell = FlexSn::new(
        [0.0],
        [("decay", decay.clone()), ("threshold", Tensor::scalar(1.0))],
        |x, [v], [d, h]| {
            let u = v.mul(d)?.add(x)?;
            let s = Surrogate::Sigmoid { alpha: 4.0 }.spike(&u.sub(h)?)?;
            let next = u.sub(&s.mul(h)?)?;
            Ok((s, [next]))
        },
    )?;
    let x = Tensor::ones(&[16, 2, 3])?.scale(0.7)?;
    let (spikes, _) = cell.chunked(&x, None, 8, true)?;
    spikes.mean()?.backward()?;
    assert!(decay.grad().is_some());
    Ok(())
}
```

For multiple input and output channels use `FlexSn::from_core`. The step function receives current inputs, prior states and registered tensors in declaration order. Return outputs and next states without mutating the inputs. Use `multi_step_trace` for every state or `multi_step_with_state` for the final state. See [truncation, second derivatives and state restoration](../tests/snn_flex.rs).

## 计时与运算量 · Timing and operation counts

`Profile::measure` 只计时传入的计算闭包，随后统计连接数和运算量。卷积支持 `conv` 和 `conv2d`。下例的能耗由可调整的单价模型估计，默认神经元更新单价为零。比较硬件时需要校准各单价。The event-driven estimate assumes ideal zero skipping. The counts describe logical traffic and operations. Only elapsed time is measured on this CPU.

```rust
use xiyiml::{Result, Tensor, nn::{Linear, Module}, random::Rng, snn::stats::*};

fn main() -> Result<()> {
    let mut profile = Profile::default();
    let fc = Linear::new(3, 2, false, &mut Rng::new(17))?;
    let x = Tensor::new(vec![1., 0., 1.], [1, 3])?;
    let _ = profile.measure("fc", || fc.forward(&x),
        |_| LayerStats::linear(&x, &fc, Signal::Spikes))?;
    let energy = profile.total().estimate(Execution::EventDriven, EnergyModel::default())?;
    println!("{:?}  {:.2} pJ", profile.layers()[0].elapsed, energy.total_pj());
    Ok(())
}
```

## 脉冲循环网络 · Spiking recurrent networks

下面将两条样本编码成八帧，训练脉冲 GRU。编码结果从 `[T,B,F]` 转换到 `Module::forward` 的 `[B,T,F]`。`RateMse` 比较平均发放率和类别对应的目标发放率。

```rust
use xiyiml::{
    Result, Tensor, nn::{Criterion, Module}, optim::{Adam, Optimizer}, random::Rng,
    snn::{TemporalCrossEntropy, encoding::Latency, functional::RateMse, rnn::{RnnKind, SpikingRnn}},
};

fn main() -> Result<()> {
    let x = Tensor::new(vec![1., 0.2, 0.2, 1.], [2, 2])?;
    let spikes = Latency::Linear.encode(&x, 8)?.transpose(0, 1)?;
    let labels = Tensor::from_i64(vec![0, 1], [2])?;
    let model = SpikingRnn::new(RnnKind::Gru, 2, 2, Default::default(), &mut Rng::new(7))?;
    let mut adam = Adam::new(model.trainable_parameters()?, 0.001)?;
    let loss = RateMse { layout: TemporalCrossEntropy::BatchFirst, on: 1., off: 0. };
    adam.zero_grad();
    loss.forward(&model.forward(&spikes)?, &labels)?.backward()?;
    adam.step()
}
```

Choose `RnnKind::Vanilla`, `Gru` or `Lstm`. Set `RnnConfig.layers` and `bidirectional` for stacked and bidirectional sequences. The explicit `multi_step_with_state` API expects `[T,B,F]`. Hidden and LSTM cell states have shape `[layers × directions,B,H]`. Use a unidirectional model for streaming.

## 并行时间模型 · Parallel temporal models

`temporal::Psn::new` 让每帧读取完整序列。`Psn::masked` 的 `lambda` 控制历史窗口外的权重，设为 1 时只使用当前帧和最近的历史。`Psn::sliding` 在各帧共享同一组权重。按段推理时让同一个实例持续处理一条序列，新序列开始前调用 `reset()`。

Use the full sequence for dense PSN and a partially relaxed mask. A fully masked PSN accepts chunks up to its configured sequence length. Sliding PSN accepts arbitrary lengths. `GatedLif::new(steps, GateConfig, rng)` learns channel gates and time-dependent conductance. Use `multi_step_with_state` to carry voltage, spike and position between chunks.

```rust
use xiyiml::{Result, Tensor, random::Rng, snn::{Surrogate, temporal::Psn}};

fn main() -> Result<()> {
    let model = Psn::masked(6, 3, 1., Surrogate::ATan { alpha: 2. }, &mut Rng::new(7))?;
    let x = Tensor::ones(&[6, 2, 4])?;
    let (all, _) = model.multi_step_with_state(&x, None)?;
    let a = model.multi_step(&x.narrow(0, 0, 2)?)?;
    let b = model.multi_step(&x.narrow(0, 2, 4)?)?;
    assert_eq!(all.data(), Tensor::concat(&[a, b], 0)?.data());
    model.reset();
    Ok(())
}
```

## 训练、监测与推理 · Training, monitoring and inference

| 入口 / API | 用法 / Usage |
| --- | --- |
| `Surrogate` | `spike` 做硬发放，`derivative` 和 `primitive` 分别提供替代导数与平滑函数。For `PiecewiseLeakyRelu` the hard backward slope inside the window is 1/w, while the smooth primitive uses 1/(2w), following the [reference implementation](https://spikingjelly.readthedocs.io/zh-cn/0.0.0.0.14/_modules/spikingjelly/activation_based/surrogate.html). |
| `layer` | 用 `SeqToAnn` 批量处理独立帧，`MultiStep` 依次调用有状态层。Use `SynapseFilter`, `NeuNorm`, `Delay`, `Recurrent`, temporal or multidimensional attention, time-shared dropout, DropConnect and threshold batch normalization. |
| `functional` | `first_spike_index` 返回首次发放的布尔掩码，`first_spike_time` 为静默单元填入指定值。Use `threshold_margin`, `redundant_one_hot` and `spike_similar_loss` for classification and pairwise objectives. |
| `online` | `tbptt` 每段更新并截断历史，`Fptt::train` 逐帧更新。Pass explicit state and return a scalar task loss and next state. FPTT calls the closure in training and probe modes. Avoid changing unrelated state during the probe. |
| `plasticity` | `Stdp::linear` 和卷积构造器支持 STDP、MSTDP 和 MSTDPET。Use `train_step` for a local update or `accumulate_grad` to combine a weight change with optimizer gradients. |
| `monitor` | `Monitor::new(capacity)` 限制记录条数，`wrap` 包装模型，`record_spikes` 记录发放和可选电压。Use `Capture::STATISTICS_ONLY` to reduce storage. Gradient records require a successful `backward` call. |
| `conversion` | 在 `eval()` 后用 `Converted::new(&model, &samples, Calibration::Max)` 标定，`rate(&x, steps)` 推理。Supports a subset of `nn::Sequential` layers and adjacent batch normalization folding. Unsupported layers return an error. Recalibrate after changing weights. |
| `spike_ops` | `PackedSpikes` 压缩二值脉冲。`SpikeConv1d/2d/3d` 根据布局、发放密度和梯度需求选择稀疏或稠密计算。Use floating inputs for gradients at silent positions. Packed inputs are detached. |

`PopulationEncoder` 的可训练均值和标准差将每个特征映射到一组神经元。可选模拟输出、确定性发放和随机发放。`encode` 返回 `[T,B,F × population]`，`Module::forward` 返回批量优先布局。Use `functional::multi_level_spike_count` to round and saturate counts. `spike_count_to_binary` expands each count into binary slots with a straight-through gradient. `temporal_bin_sum` groups consecutive slots and pads an incomplete last bin with zeros.

`online::OnlineLif::ottt` 将滤波发放历史用于当前帧的权重梯度，`sltt` 只用当前帧。用 `online::ottt` 传入时间优先的输入、目标和显式状态，闭包返回标量损失、预测及新状态。With online updates enabled each frame commits separately. Otherwise frame gradients are summed before one optimizer update. Use `SpikeTrace::project` with deterministic stateless modules such as linear layers and convolutions.

## 编码、反馈与归一化 · Coding, feedback and normalization

| 模块 / Module | 用法 / Usage |
| --- | --- |
| `coding::DsrNeuron` | `integrate_and_fire` 和 `lif` 按整段发放率计算梯度，`DsrConfig.steps` 必须等于输入时间长度。Direct calls take time-major input. Wrap in `SpikingLayer` for batch-first input. The threshold is optionally trainable. |
| `coding::FewSpikeTable` | `new(theta, h, d)` 依次指定各阶段的阈值、扣除量和输出幅值。Use `FewSpikeNode` for a single table, `HgNode` for multiple tables or `OutlierAwareThresholdNode` to handle outliers. Tables are fixed buffers. Gradients propagate to inputs. |
| `interaction::Interaction` | `ilc` 支持 IF、LIF 和 CUBA-LIF 的分组反馈。`with_noise` 加入有色噪声。`noisy_cuba` 和 `noisy_non_spiking_if` 可独立使用。Load an explicit noise tensor with `load_colored_noise` for reproducibility across different random number generators. Readouts include sequence, maximum, largest magnitude, mean and last voltage. |
| `normalization` | `TemporalEffectiveBatchNorm` 学习时间因子，`BatchNormThroughTime` 为各时刻分别维护统计量。`MpbnLif` 在发放前归一化膜电位。Use these as ordinary batch-first modules. MPBN threshold folding requires positive gains. Call `fold_threshold` again after loading weights. |

## 时间差分 · Temporal differences

对输入增量逐帧累加，在每个时刻计算算子结果，输出相邻时刻的差值。第一帧保留算子的常数项。例如，线性层的偏置只计入一次。用 `TemporalDifference::new` 包装确定性的单输入层，流式调用后使用 `reset()` 清空历史。

For multiple inputs use `difference::product`, `matmul`, `attention` or `multihead`. Pass the returned `DifferenceState` to the next chunk. A custom deterministic operator can use `difference::apply`. Attention masks apply within one frame.

```rust
use xiyiml::{Result, Tensor, snn::difference};

fn main() -> Result<()> {
    let a = Tensor::new(vec![1., 2., -1.], [3, 1])?;
    let b = Tensor::new(vec![2., -1., 3.], [3, 1])?;
    let (increments, state) = difference::product(&a, &b, None)?;
    assert_eq!(increments.data(), vec![2., 1., 5.]);
    assert_eq!(state.output.data(), vec![8.]);
    Ok(())
}
```

## 残差转换 · Residual conversion

用 `ConversionGraph` 显式构造单输入、单输出的无环计算图。`add` 做残差相加，`concat` 沿指定轴拼接。同一层可多次引用，权重共享，发放状态独立。标定样本应能代表实际输入，修改权重后重新标定。

```rust
use xiyiml::{Result, Tensor, nn::LinearRelu, random::Rng,
    snn::conversion::{Calibration, ConversionGraph}};

fn main() -> Result<()> {
    let layer = LinearRelu::new(2, 2, false, &mut Rng::new(7))?;
    layer.linear.weight.assign(&[1., 0., 0., 1.])?;
    let mut graph = ConversionGraph::new();
    let x = graph.input();
    let h = graph.apply("projection", x, &layer)?;
    let y = graph.add(h, x)?;
    let sample = Tensor::new(vec![1., 0.25, 0.5, 0.], [2, 2])?;
    let model = graph.convert(y, &sample, Calibration::Max)?;
    let rates = model.rate(&sample, 16)?;
    assert_eq!(rates.shape(), [2, 2]);
    Ok(())
}
```

The graph explicitly records supported layers and their connections. `conversion::Stbif` performs bounded signed inference without gradients. `SignedQcfsSequenceEncoder` supports signed sequence encoding, reconstruction and gradient masks.

## 连续时间放电 · Continuous-time spikes

`timing::SpikeBatch` 用事件时间、输入通道编号和每个样本的起止偏移保存稀疏事件。稠密输入形状为 `[batch, features]`，正无穷表示该通道没有事件。时间与权重支持一阶反传，编号和偏移是离散量。

Use `SpikeBatch::new` for repeated events on the same channel. `tempotron` returns voltage maxima, peak times and first crossings. Use `srm` for multiple piecewise-linear crossings and `cubic_srm` or `cubic_conv2d` for a finite cubic response. For custom curves, pass extrema to `first_spike_time` to separate monotonic intervals.

```rust
use xiyiml::{Result, Tensor, snn::timing::{SpikeBatch, SrmConfig, srm}};

fn main() -> Result<()> {
    let times = Tensor::parameter(vec![0.25, 0.75], [2])?;
    let events = SpikeBatch::new(times.clone(), vec![0, 1], vec![0, 2])?;
    let weights = Tensor::parameter(vec![1., 1.], [1, 2])?;
    let spikes = srm(&events, &weights, SrmConfig::new(2.2))?;
    assert_eq!(spikes.times().data(), [1., 1.5, 2.]);
    spikes.times().sum()?.backward()?;
    assert!(times.grad().is_some() && weights.grad().is_some());
    Ok(())
}
```

`Tempotron` 的 `Module::forward` 返回峰值，`Srm`、`CubicSrm` 和 `CubicConv2d` 返回首次放电时间。使用 `.events(...)` 保留完整稀疏输出。计算稠密时间损失前需要屏蔽静默通道。触及阈值但未穿越的极值点不提供隐函数梯度。

Mask silent channels before evaluating a loss on dense times. The event APIs preserve multiple spikes. At tangencies, ties and changes in event count the time map need not be differentiable.

## 在线学习与存储 · Online learning and storage

`OtttVggConfig` 可选择三次平均池化的轻量结构或 VGG 11、13、16、19。默认使用标准化权重和轻量分类头。设置 `hidden` 可切换为双隐藏层。下例用小通道数验证逐帧状态传递。

```rust
use xiyiml::{Result, Tensor, nn::Module, random::Rng,
    snn::models::{OtttVggConfig, OtttVggLayout}};

fn main() -> Result<()> {
    let mut config = OtttVggConfig::new(OtttVggLayout::Small, 10);
    config.width = 2;
    let net = config.build(&mut Rng::new(7))?;
    let frame = Tensor::ones(&[1, 3, 8, 8])?;
    let (_, state) = net.single_step_with_state(&frame, None)?;
    let (step, _) = net.single_step_with_state(&frame, Some(&state))?;
    assert_eq!(step.output.shape(), [1, 10]);
    step.output.sum()?.backward()?;
    assert!(net.parameters().last().unwrap().grad().is_some());
    Ok(())
}
```

`online::OtttSequential::train_batch` accepts batch-first input. Select per-frame updates or gradient accumulation. State carries voltage, detached eligibility traces and shared dropout masks. Start a new sample with `None`. Use `layer::TLastMultiStep` for a final time axis, `functional::seq_to_ann_forward_many` for multiple tensors and `layer::WsLinear` or `WsConv2d` for sample-variance weight standardization.

`memopt::optimize_memory` 在反传时重算中间激活，并校验重算值。显式调用 `CompressedActivation::compress` 生成脱离计算图的快照。`Compression::Auto` 根据取值选择稀疏索引、位打包、单字节整数或浮点存储。强制二值压缩非二值输入会返回错误。

Verified checkpointing restores registered randomness and buffers. A standalone activation snapshot has no gradient history. `precision` offers explicit FP8 emulation using E4M3Fn or E5M2 with F32 accumulation. `quantize::AffineKBit` exposes trainable affine parameters. These modes require explicit selection.

`memopt::checkpoint_sequence` 将时间序列切分为多个重算段，保留段与段之间的状态梯度。通过参数切片显式传入可训练参数。`functional::collect_reset_modules` 可预先收集嵌套 `Sequential` 中受支持的流式层。自定义单元可实现 `TemporalMemory` 后加入列表。

Use `functional::detach_net` to truncate history while keeping values or `reset_net` to clear a stream. `layer::StepModeContainer` selects single-step, time-major, batch-first or time-last execution at runtime.

### 多状态重算 · Checkpointing multiple states

`CheckpointEstimate::probe` 用一帧估计重算存储量。传入确定性函数并显式提供可训练参数。`plan(None)` 选择估计开销最低的块长，`plan(Some(bytes))` 在给定预算内优先减少块数。训练时仍可通过块边界传播梯度。

```rust
use xiyiml::{Result, Tensor, snn::{functional::multi_step_forward,
    memopt::{CheckpointEstimate, checkpoint_sequence_many}}};

fn step(x: &Tensor, state: &[Tensor], p: &[Tensor]) -> Result<(Tensor, Vec<Tensor>)> {
    let mut v = state[0].clone();
    let mut w = state[1].clone();
    let y = multi_step_forward(x, |frame| {
        v = v.mul(&p[0])?.add(frame)?.sub(&w)?.tanh()?;
        w = w.scale(0.6)?.add(&v.scale(0.1)?)?;
        Ok(v.clone())
    })?;
    Ok((y, vec![v, w]))
}

fn main() -> Result<()> {
    let x = Tensor::ones(&[32, 2])?;
    let states = [Tensor::zeros(&[2])?, Tensor::zeros(&[2])?];
    let params = [Tensor::parameter(vec![0.4, 0.5], [2])?];
    let plan = CheckpointEstimate::probe(&x, &states, &params, step)?.plan(None)?;
    let (y, last) = checkpoint_sequence_many(&x, &states, &params, plan.chunk, step)?;
    y.mean()?.add(&last[1].mean()?)?.backward()?;
    assert!(params[0].grad().is_some());
    Ok(())
}
```

The estimate covers retained tensor storage, dense verification snapshots and one replay chunk. It excludes gradients, kernel scratch space and process overhead. Probe on a thread with an idle profiler. The step must preserve the time axis, dtype and each state shape.

## 网络交换 · Network exchange

`exchange::NirGraph` 支持命名输入输出、无环图和带反馈的循环图。帧形状不含批次和时间维。导入与导出使用相同的时间步长。下面用内存字节进行往返校验，文件接口为 `save` 和 `load`。

```rust
use xiyiml::{Result, Tensor, nn::{Linear, Module, Sequential},
    random::Rng, snn::exchange::NirGraph};

fn main() -> Result<()> {
    let layer = Linear::new(3, 2, true, &mut Rng::new(11))?;
    let model = Sequential::new().add(layer);
    let graph = NirGraph::from_sequential(&model, &[3], 0.001)?;
    let restored = NirGraph::decode(&graph.encode()?, 0.001)?;
    let x = Tensor::ones(&[1, 4, 3])?;
    assert_eq!(restored.forward(&x)?.data(), graph.forward(&x)?.data());
    Ok(())
}
```

NIR exchange supports a subset of HDF5 v0 layouts for F32 and F64 networks. Exporting a PLIF neuron freezes its current time constant. Save trainable checkpoints with SafeTensors. `exchange::lava` runs CPU numerical operations locally.

Use `NirGraph::new_recurrent` for feedback. Pass a `NirPorts` map to `forward_named_chunk` and feed the returned state into the next chunk. [Examples](../tests/snn_graph.rs) cover per-feature delays, scaling, sum pooling and gradients. [Nested graphs](../tests/snn_nested_nir.rs) support up to eight levels with a single input and output at each nested boundary. Top-level graphs can have multiple named ports.

`NirNode::Graph` 可嵌套带反馈的子图。用 `paths()` 和 `depth()` 检查层级，参数与流式状态通过点分路径区分。顶层允许多个命名端口，嵌套边界仅支持单入单出。

逐通道转换可用 [`Converted::calibrator`](../tests/snn_converter.rs) 配合 `Calibration::LocalThresholdBalancing`，逐批调用 `observe` 后用 `finish` 构建模型。`estimate_delay_start` 估计读出起始帧，`rate_after` 跳过初始延迟。Use an explicit Rust model or conversion graph for calibration. Inspect the learned scales with `channel_scales`.

## 工具与模型 · Tools and models

| 模块 · Module | 用途 · Use |
| --- | --- |
| `events` | N-Caltech101、ATIS、NavGesture，按时长分帧、变长批次与掩码 · Duration bins, padded batches and masks |
| `plasticity` | 单步与序列 STDP、MSTDP、MSTDPET 和奖励更新 · Step and sequence updates with reward |
| `models` | MS/Max/AttMS ResNet、MASNN、QKFormer、MaxFormer、SpikeDrivenTransformer、SNASNet、SpikeDHS |
| `visualizing` | 脉冲栅格、膜电位、热图、特征图、柱状图与事件帧 · Save static or animated SVG |
| `stats::spikesim`、`stats::neuromc` | 显式输入层参数与活动量，估算硬件能耗 · Hardware model estimates using explicit stages, separate from measured CPU time |

已有 SpikingJelly 预处理数据时，可使用 `EventFormat::Npz { width, height }` 读取包含 `t/x/y/p` 的事件文件，或用 `events::load_npz_frames` 读取帧。压缩输出通过 `events::save_npz_frames(path, &frames, true)` 启用。支持 ES-ImageNet、DVS Lip 与预处理后的 ASL-DVS。每个文件和解压总量上限为 128 MiB，最多 64 个成员。

NPZ support covers numeric event and frame arrays, including DEFLATE compression. ASL-DVS also accepts MATLAB v5 recordings. HARDVS and Bullying10K support numeric arrays. MATLAB v7.3 and object arrays requiring pickle are unsupported. For surrogate inspection, use `snn::check_manual_grad` to compare two derivatives and `visualizing::plot_surrogate_function` to export all three curves as SVG.

### 听觉事件 · Auditory events

本地 SHD 和 SSC 文件使用 `AuditoryDataset::open(path, format)` 读取。支持 HDF5 v0 中的可变长脉冲记录。`batches` 返回补齐的 `[batch, time, 700]` 帧、标签和有效长度。训练时按长度屏蔽填充帧。用 `cache_frames` 可复用预处理结果。

```rust
use xiyiml::{DType, Result, snn::events::{AuditoryBinning, AuditorySample}};

fn main() -> Result<()> {
    let sample = AuditorySample::new(vec![0.0, 0.001, 0.004], vec![1, 1, 699])?;
    let frames = sample.frames(AuditoryBinning::DurationMs(2), DType::F32)?;
    assert_eq!(frames.shape(), [2, 700]);
    assert_eq!(frames.data()[700 + 699], 1.0);
    assert_eq!(frames.sum()?.item()?, 3.0);
    Ok(())
}
```

Supply times in seconds and zero-based unit IDs. Select `AuditoryFormat::SpikingHeidelbergDigits` for SHD or `SpikingSpeechCommands` for SSC. See [dataset tests](../tests/snn_datasets.rs) for fixed time bins, event counts, variable lengths and caching.


## CPU 并行与精度 · CPU parallelism and precision

`distributed::pack_time_batch` 将时间与批次折叠成一个轴，`unpack_time_batch` 恢复原始布局。需要按时间或通道分配工作时，可用 `parallel_sequence`、`ChannelShardConv` 和 `ChannelShardBatchNorm`。参与进程组的各方必须按相同顺序调用集合通信，反传也遵循此约定。[本地双端示例](../tests/snn_distributed.rs)

```rust
use xiyiml::{Result, Tensor, snn::distributed::{pack_time_batch, unpack_time_batch}};

fn main() -> Result<()> {
    let x = Tensor::parameter((0..48).map(f64::from).collect(), [2, 3, 4, 2])?;
    let packed = pack_time_batch(&x)?;
    assert_eq!(packed.shape(), [4, 6, 2]);
    let y = unpack_time_batch(&packed, 2)?;
    assert_eq!(x.data(), y.data());
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), vec![1.; 48]);
    Ok(())
}
```

Use `distributed::plan_training` for static estimates. The local CPU tests cover two ranks over loopback TCP. `stats::Profile::forward_sequential` records supported layers by path. It runs layers individually, so its timings exclude cross-layer fusion.

[FP8 注意力](../tests/snn_fp8_attention.rs) 用软件模拟 E4M3FN 或 E5M2 量化，注意力计算使用 F32，可训练主参数。支持分组查询、不同长度的交叉注意力、因果掩码和随机丢弃。The CPU implementation simulates FP8 numerics and straight-through gradients. It does not require FP8 hardware.

## 数值对照 · Numerical reference

离散神经元、群体编码和时间投影的对照见 [SpikingJelly 2.1.0](https://spikingjelly.readthedocs.io/zh-cn/latest/changelog.html) 与[离线参考值生成器](../tools/generate_snn_discrete.py)。The generator uses SpikingJelly CPU transitions and an independent PyTorch recurrence for ALIF. Existing source code matching every variant of `Surrogate` needs branches for `SuperSpike`, `Rect` and `DeterministicPass`.

离线 Rust 测试读取随源码提供的 CPU 参考值。更新参考值时才需要 Python、PyTorch 和 SpikingJelly。SpikingJelly supplies reference cases for IF, LIF, PLIF, QIF, EIF and the sequential Euler variant of Izhikevich. Other cases use independent PyTorch equations for trajectories, surrogate gradients and updates. [SpikingJelly neuron reference](https://spikingjelly.readthedocs.io/zh-cn/0.0.0.0.14/sub_module/spikingjelly.activation_based.neuron.html)

本框架在训练和推理中采用相同的充电与复位算式。SpikingJelly 0.0.0.0.14 的固定 LIF 在 `decay_input=false`、零电位硬复位时，训练与评估的运算顺序可能在阈值附近产生一个浮点间隔的差异，进而改变脉冲。此处采用该版本训练模式的算式。

XiyiML uses the same recurrence with and without gradients. For fixed LIF with unscaled input and a hard reset to zero, the reference library's training and evaluation kernels can round differently at the firing threshold. XiyiML follows the training recurrence for these boundary cases.

```sh
cargo test --locked --offline --test 'snn_*' --example spiking_classifier
```

## 本地并行与微批次 · Local ranks and microbatches

`local_ranks` 以本机临时端口启动多个工作线程。每个线程在本地创建模型、张量及优化器。所有参与方需以相同顺序进入集合通信。独立时间窗口可用 `parallel_sequence`，依赖前一帧膜电位的序列应使用携带状态的 `chunk_forward`。

```rust
use std::time::Duration;
use xiyiml::{Result, snn::distributed::local_ranks};

fn main() -> Result<()> {
    let counts = local_ranks(2, Duration::from_secs(10), |group| {
        group.all_reduce_sum(&[(group.rank() + 1) as f64])
    })?;
    assert_eq!(counts, [vec![3.0], vec![3.0]]);
    Ok(())
}
```

`run_schedule` 逐微批次调用回调，传入层、头、样本和 token 的划分，汇总各参与方的错误。回调负责分片模型的前向、反向和优化器更新。跨进程可用 `CpuProcessGroup::connect` 加入本机组。已有可信 TCP 连接可分别交给 `from_workers` 和 `from_coordinator`，传输认证和网络隔离由宿主负责。

Each local worker creates its own tensors and model. Use `run_schedule` to visit microbatch assignments in order. Your callback runs the model on the assigned shards. All ranks must execute collectives in the same order. Use `chunk_forward` for recurrent state across windows. The normal address-based constructor uses loopback. Caller-supplied streams require a trusted transport.
