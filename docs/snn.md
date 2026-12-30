# CPU 与 GPU 脉冲神经网络 · Spiking neural networks

[GPU 特殊神经元](snn-pointwise-cells.md) · [自定义神经元](snn-flex-gpu.md) · [跨调用反传](snn-spike-tape.md) · [显存规划](snn-network-memory.md) · [GPU 监控](snn-monitor-tree.md)

[事件与语音 · Events](snn-events.md) · [Transformer 转换 · Conversion](snn-conversion.md) · [监测与算量 · Monitoring](snn-stats.md) · [复现 SpikingJelly 对照](snn-comparison.md)

`xiyiml::snn` 与框架的张量、自动微分、优化器和 SafeTensors 共用一套接口。神经元可接入 `SpikingLayer`，通过内置或自定义替代梯度跨时间步训练输入连接。连续模型保留完整动作电位，复位模型在发放时重置指定状态。

Backpropagation through time (BPTT) uses hard firing events and built-in and user-defined surrogate derivatives. You can differentiate currents, floating initial states and synaptic weights. KLIF, PLIF, parametric IF, SRM and `TrainableHh` also expose trainable internal parameters.

## 如何选用训练接口

| 任务 | 入口 | 注意事项 |
| --- | --- | --- |
| 让分块序列接续上次电压 | [CPU 续态与模型工厂](snn-custom-cells.md) · [GPU 序列会话](snn-gpu-graphs.md) | 推理用 `spike_stream`，训练用 [GPU 跨调用反传](snn-spike-tape.md) |
| 让自定义递推同时在 CPU 和 Vulkan 上训练 | [FlexSn 表达式](snn-flex-gpu.md) · [逐点 Rust 回调](snn-flex-callback.md) | F32 和 [F64](snn-f64.md) 均支持整图 JVP 与 HVP。F64 跨调用轨迹 HVP 支持直接绑定的单个脉冲层 |
| 混合精度、膜轨迹、时序软标签和在线优化 | [GPU 脉冲训练](snn-spike-precision.md) | 轨迹记录复位后的电压，OTTT 可在序列中途恢复 |
| 在训练和评估之间切换脉冲转码 | [F32 设备模型的 `eval()?` 和 `train()?`](snn-gpu-graphs.md#切换训练与评估) | `SpikeCountToBinary` 与 `TemporalBinSum` 默认训练直通，训练时也要转换可用 `always_convert(true)` |
| 训练紧凑权重或记录低精度状态 | [低精度接口](snn-spike-precision.md) | `spike_linear16` 支持 F16/BF16 位流和事件投影，`multi_step_trace8` 保存 E4M3FN 轨迹 |
| 处理不同长度的序列或压缩卷积 | [GPU 图与变长训练](snn-gpu-graphs.md) | 逐帧归一化支持变长，稀疏输入可直接传事件索引 |
| 按内存预算分块反传 | [CPU 和 GPU 分块](snn-auto-checkpoint.md) | [GPU 整网重算](snn-network-memory.md) 支持逻辑估算、设备试算与本机多卡共同规划 |
| 排查激活和反向梯度 | [模型树和设备图监控](snn-monitor-tree.md) | `monitor` 保留张量，`profile_layers` 采集时间戳与分配器读数 |
| 迁移已有模型 | [从 PyTorch 导入](snn-conversion.md) · [Qwen2、ViT 与 RoBERTa](snn-conversion.md#导入本地-hugging-face-模型) · [NIR 设备转换](snn-hardware.md) | 先核对转换前输出，再校准或编译 |
| 从同步训练切换到逐词推理 | [脉冲语言模型](snn-language.md) | PLIF 支持数据并行和隐藏通道分片，归约经过主机 |

### 选择计算精度和替代梯度

在具备 `SHADER_F16` 的 Vulkan 设备上，可选 [原生 FP16 神经元](snn-native-f16.md)。针对阈值附近的输入，先用 F32 做短序列对照，检查脉冲、末态和梯度，再决定是否切换精度。

从 SpikingJelly 2.1 迁移时，`PiecewiseLeakyReLU(w, c)` 对应 `Surrogate::NormalizedPiecewiseLeakyRelu { width: w, leak: c }`。在 `|x| < w` 时斜率是 `0.5 / w`，恰好在边界上时取 `c`。原有 `Surrogate::PiecewiseLeakyRelu` 保留旧的窗内斜率 `1 / w`。对于 `SquarewaveFourierSeries(n, T_period)`，用 `Surrogate::squarewave_fourier_series(n, period)?` 自动换算谐波数量。显式构造 `SquarewaveFourier` 时，`terms` 表示实际项数，等于 `n - 1`。

### 给所有时间步共享同一组软标签

训练分类头时可直接把 MixUp 或教师概率传给 `TemporalCrossEntropy`。输入已做时间平均时请使用普通交叉熵。输出仍有时间轴时，硬标签的形状为 `[B, ...]`，浮点概率为 `[B, C, ...]`，均省略时间轴。教师端可求导，固定教师时先调用 `detach()`。软标签应由调用方归一化，忽略索引仅对 I64 标签生效。

```rust
use xiyiml::{Result, Tensor, nn::Criterion, snn::TemporalCrossEntropy};

fn distill(logits: &Tensor, probabilities: &Tensor) -> Result<Tensor> {
    // logits [B,T,C]，probabilities [B,C]
    TemporalCrossEntropy::BatchFirst.forward(logits, probabilities)
}
```

对 `[T,B,C,...]` 使用 `TemporalCrossEntropy::TimeFirst`。需要多维重复独热编码时可通过 `snn::functional::redundant_one_hot_with_dtype` 指定输出精度，它在原标签形状后追加 `classes * repeats` 维。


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

## HH 电导拟合 · Learning channel conductances

`TrainableHh` 可直接放进 `SpikingLayer`、`Sequential` 和 `ForwardGraph`。它从 `HhConfig` 初始化，每次前向都使用新初态。唯一的可学习张量 `log_gains` 形状为 `[3]`，顺序为钠、钾、漏电导。每路电导等于基础值乘以对应参数的指数，三个参数初值均为 0。所有样本、神经元和时间步共享这组参数。基础电导为 0 的通道始终关闭。膜电容、反转电位、门速率、阈值和时间步由配置指定。

```rust
use xiyiml::{
    DType, Result, Tensor, loss, nn::Module,
    optim::{Adam, Optimizer},
    snn::{HhConfig, HhReadout, Neuron, SpikingLayer, TrainableHh},
};

fn fit(current: &Tensor, target_mv: &Tensor) -> Result<Tensor> {
    let cell = Neuron::hodgkin_huxley(HhConfig::default())?;
    let model = SpikingLayer::sequence(
        TrainableHh::new(cell, HhReadout::Voltage, DType::F32)?
    );
    let mut opt = Adam::with_config(model.trainable_parameters()?, Default::default())?;
    for _ in 0..20 {
        opt.zero_grad();
        loss::mse(&model.forward(current)?, target_mv)?.backward()?;
        opt.step()?;
    }
    Ok(model.cell().log_gains().clone())
}
```

上例的电流和目标均为 F32，默认布局为 `[batch, time, ...]`。电流密度用 µA/cm²，电导密度用 mS/cm²，电压用 mV，时间用 ms。第一个电压样本对应第一帧积分结束的时刻。拟合电压用 `HhReadout::Voltage`，对积分步骤直接求导。训练发放行为用 `HhReadout::Spikes`，对向上越阈事件使用替代梯度。`SpikingLayer::rate` 沿时间取均值，分别得到平均电压或每帧平均发放次数。

需要连接多个时间窗口时，用 `cell.hh_with_log_gains(input, initial, log_gains)` 返回脉冲和四个末态张量，或用 `hh_trace_with_log_gains` 取四条完整轨迹。输入为 `[time, ...]`，初态和末态按 `[v, m, h, n]` 排列。将上一个窗口的末态传给下一个窗口可以跨窗口求导。CPU 支持一阶反传和高阶求导，单输出层只生成所选读出。多种刺激可能产生相近的电压轨迹，拟合误差下降不能证明三个电导都已被唯一确定。

Use `HhReadout::Voltage` for post-frame voltage regression and `HhReadout::Spikes` for surrogate gradients. The shared log gains multiply the configured Na, K and leak conductances by their exponentials. The CPU layer accepts F32 or F64. The [Vulkan training guide](gpu.md#hh-training) includes a runnable example for both devices.

## HH cable

多区室模型使用 `HhCable`。下面构造两个神经元。在第一个细胞的分叉处接出两条树突，向第二个胞体添加兴奋性连接，再从第二个胞体接回抑制性连接。使用完整源码中的示例可在 [CPU 或 GPU 上拟合电压记录](gpu.md#hh-cable-training)。

```rust
use xiyiml::{
    DType, Result, Tensor,
    snn::{HhCable, HhConfig, HhMorphology, HhSolver, HhSynapse},
};

fn circuit() -> Result<HhCable> {
    let mut tree = HhMorphology::new();
    let soma = tree.soma(18.)?;
    let trunk = tree.dendrite(soma, 40., 2., 120.)?;
    let left = tree.branch(trunk, 90., 1.5, 120., 3)?;
    let tip = tree.dendrite(trunk, 60., 1.2, 120.)?;
    let post = tree.soma(16.)?;
    let cell = HhCable::new(tree, HhConfig::default(), DType::F32)?
        .with_solver(HhSolver::RushLarsen, 2)?
        .with_synapses(vec![
            HhSynapse::excitatory(soma, post, 0.15),
            HhSynapse::inhibitory(post, tip, 0.05),
        ])?;
    cell.edit_membranes(|i, m| {
        if left.contains(&i) {
            m.g_na *= 0.8;
            m.capacitance *= 1.1;
        }
        if i == post {
            m.e_k = -78.;
            m.rate_h *= 0.9;
        }
    })?;
    Ok(cell)
}

fn simulate() -> Result<(Tensor, Tensor)> {
    let cell = circuit()?;
    let n = cell.morphology().len();
    let drive = Tensor::full(&[32, 4, n], 8., DType::F32)?;
    let (_, state) = cell.multi_step_with_state(&drive, None)?;
    cell.multi_step_with_state(&drive, Some(&state))
}
```

### 形态、电流与状态

- 在线推理时，CPU 的 `HhCable` 和 GPU 的 `GpuHhCable` 都提供 `single_step_with_state(&frame, previous.as_ref())`。输入单帧 `[..., N]`，返回同形状读出和下一帧需要的状态。首帧可传 `None`，此后将返回的状态保存到 `Some(state)`。每个流单独保存状态，开始新样本时清空。
- `soma(diameter)` 创建一个等电位球形胞体。每个胞体都是一棵新树的根。`dendrite(parent, length, diameter, resistivity)` 添加一个圆柱区室。`branch` 的最后一个参数将总长等分，返回新建区室的索引范围。长和直径用 µm，电阻率用 Ω·cm。圆柱面积不计端面，相邻中心之间累加两侧半段电阻，胞体串联电阻取零。几何约定参考 [NEURON 的区室几何](https://www.neuronsimulator.org/en/latest/progref/modelspec/programmatic/topology/geometry.html)。
- 已有离散模型可用 `add_compartment(parent, area_cm2, axial_ms)`，面积用 cm²，连接到父区室的总电导用 mS。父节点必须先创建，根节点传 `None` 和零电导。多个独立单区室细胞可直接用 `HhCable::population(count, config, dtype)`。
- 设有 N 个区室和 S 条突触。直接调用时电流密度为 `[时间, ..., N]`，单位 µA/cm²，最后一维按区室添加顺序排列。默认逐帧输出同形状的电压（mV）。显式状态为 `[..., 4*N+S]`，依次存放每个区室的 `(v,m,h,n)`，再按连接顺序存放 S 个突触开放比例。缺省初态使用 `v_init`、平衡门控和关闭的突触。可用 `initial_state(&[batch])` 显式构造。
- 上例的第二个窗口会向第一个窗口传递一阶梯度。截断反传时传入 `state.detach()` 得到的状态。常规训练可用 `SpikingLayer::sequence(cell)`，其默认输入是 `[批次, 时间, N]`。`SpikingLayer::rate` 取时间平均。需要脉冲时调用 `with_readout(HhReadout::Spikes)`，向上越过阈值时发放，使用 ATan 替代梯度。

### 参数与求解

`membranes()` 按区室返回物理量。`edit_membranes` 校验所有修改后一次性写入。请在绑定设备前编辑，训练后先同步回 CPU。每个区室的参数仅跨批次和时间共享。优化器看到的 `channels()` 形状为 `[N, 10]`。

| 列（从 0 开始） | 物理量 | 优化变量 |
| --- | --- | --- |
| 0–2 | Na、K、漏电导密度（mS/cm²） | 相对基础值的对数增益 |
| 3–5 | Na、K、漏反转电位（mV） | 电位本身 |
| 6 | 膜电容密度（µF/cm²） | 相对基础值的对数增益 |
| 7–9 | m、h、n 的速率倍率 | 相对 `rate_scale` 的对数增益 |

基础值为零的通道保持关闭。速率倍率同时缩放对应门的开关速率，保留原 HH 电压依赖曲线。每条突触通过 `synapse_log_gains()` 训练峰值电导密度相对 `g_max` 的对数增益。突触的 `e_rev`、`v_half`、`slope` 分别使用 mV，时间常数 `tau` 使用 ms。

### 训练形态与突触时间常数

默认保留固定形态和原有参数布局。在上面的 `circuit()` 基础上，使用 `with_trainable_geometry()` 注册一个额外的参数张量。建议在绑定优化器前设置几何参数。

```rust
fn fitted_tree() -> Result<HhCable> {
    let cell = circuit()?
        .with_trainable_geometry()?
        .with_solver(HhSolver::Implicit, 2)?
        .with_iterations(32, 1e-5)?;
    cell.set_compartment_scale(1, 1.08, 0.94, 1.03)?;
    cell.set_synapse_tau(0, 2.5)?;
    Ok(cell)
}
```

- `set_compartment_scale(i, diameter, length, axial)` 接收相对原始形态的三个正倍率。示例把第 1 号区室的直径改为原来的 1.08 倍、长度改为 0.94 倍，再把由新尺寸算出的轴向电导乘以 1.03。`set_synapse_tau` 接收绝对时间常数。训练后可从 `effective_geometry()?` 读取各区室的面积和连接电导，用 `synapse_time_constants()?` 读取时间常数。
- `geometry_log_gains()` 为长度 `3*N+S` 的一维张量。前面按区室交错存放直径、长度、轴向电导的对数倍率，末尾按突触顺序存放时间常数的对数倍率。圆柱面积正比于直径与长度的乘积，半段电阻正比于长度除以直径平方。相邻树突会共享几何变化引起的电阻梯度。
- 胞体和手工指定的区室按直径倍率平方缩放面积，长度倍率须为 1。根节点的轴向倍率须为 1。这些无效槽位梯度为零。完全独立的等电位细胞在电流密度驱动下，面积会从方程中约掉。一次前向和反向期间，树的父子关系、区室数量和突触端点保持固定。重新调用 `with_synapses` 会重置边上的电导与时间倍率。

### 在训练步骤之间搜索树突连接

`cell.reparent(branch, Some(parent))?` 将一段圆柱树突和所有后代移接到编号更小的父区室。`None` 让这段树突成为独立树的根，原有化学突触仍保留。重新连接时按两端的半段电阻重算轴向电导，继续应用已有的几何倍率。移动操作不会重编号，输入、状态和优化器中的权重位置均可沿用。已经绑定到 GPU 的模型需要先同步权重，修改后重新绑定。

`select_parent` 可以根据验证损失挑选连接。它同时评估当前连接，损失相同时保留原连接，发生错误时保留原拓扑。下例在上面的七区室模型上尝试改接 2 号区室。评分期间不要更新参数。这里做离散搜索，梯度用于优化每种拓扑下的连续参数。

```rust
fn choose_branch(cell: &mut HhCable, x: &Tensor, target: &Tensor) -> Result<Option<usize>> {
    cell.select_parent(2, &[Some(0), Some(1), None], |candidate| {
        xiyiml::no_grad(|| {
            let (y, _) = candidate.multi_step_with_state(x, None)?;
            let diff = y.sub(target)?;
            diff.mul(&diff)?.mean()?.item()
        })
    })
}
```

### 调整区室数量

在两次训练更新之间用 `edit_topology` 增删区室、子树和突触。闭包中的索引随删除立即更新。整个编辑成功后才会替换原模型。下面假设 `cell` 是前文的七区室模型，`state` 和 `input` 对应编辑前的一段序列边界和下一段电流。

```rust
let mapping = cell.edit_topology(|tree| {
    tree.remove_subtree(2)?;
    tree.dendrite(0, 80., 1.8, 100.)?;
    Ok(())
})?;
let state = mapping.remap_state(&state)?;
let input = mapping.remap_input(&input)?;
let (output, next) = cell.multi_step_with_state(&input, Some(&state))?;
```

`mapping.compartments()` 和 `mapping.synapses()` 给出新位置对应的旧索引。保留的行沿用已有权重及可训练标记。新增区室按静息状态初始化，新增电流和突触状态为零。直接调用 `edit_topology` 会产生新的叶张量，原优化器不能继续引用旧张量。正在训练的模型可以保留优化历史。

- CPU 使用 `cell.edit_with_adam(&mut adam, edit)?` 或 `cell.edit_with_sgd(&mut sgd, edit)?`。编辑闭包与上例相同。几何增益、通道参数和突触的保留坐标沿用原有历史。新增坐标以零矩或零动量开始。若出现全新的突触参数张量，它加入首个可训练区室参数的参数组，步数从零开始。编辑失败时保留原模型和优化器。
- GPU 可用[持续编辑会话](gpu.md#编辑后延续-adam)直接调用 `edit_topology`、`edit_batch` 或 `edit_window`，会话负责更新形状和迁移优化器历史。

### 训练树突连接概率

`HhTopology` 让梯度参与父节点选择。例如给 2 号区室提供三个候选连接，训练时同时优化 `logits()` 和所有候选树共享的通道、突触及几何参数。

```rust
use xiyiml::snn::HhTopology;

let search = HhTopology::from_parents(cell, 2, &[Some(0), Some(1), None])?
    .with_temperature(0.8)?;
let (readout, state) = search.multi_step_with_state(&input, None)?;
readout.sub(&target)?.square()?.mean()?.backward()?;
let probabilities = search.probabilities()?;
```

每棵候选树独立积分，按 `softmax(logits / temperature)` 混合读出。候选树的区室数和编号必须一致，状态首轴为候选编号。脉冲读出得到加权计数。计算和历史内存随候选数量增长。也可将模型传给 `SpikingLayer::sequence` 或 `SpikingLayer::rate`，在 CPU 或 F32 GPU 上训练。训练后先同步权重，调用 `search.into_hard()?` 选出单棵树，再用验证集复核。区室增删仍属于离散编辑。

### 学习已有树上的连接强度

如果目标是筛选现有轴向连接，可用 `HhGatedTree` 同时学习多条边。每条父子连接的有效电导乘以 `sigmoid(logit)`，每个样本只需积分一棵树。状态、区室编号和化学突触端点保持原布局。下面的正则项惩罚预期保留边数。

```rust
use xiyiml::snn::HhGatedTree;
let tree = HhGatedTree::new(cell, 0.8)?;
let (voltage, _) = tree.multi_step_with_state(&input, None)?;
let penalty = tree.probabilities()?.sum()?.scale(1e-4)?;
voltage.sub(&target)?.square()?.mean()?.add(&penalty)?.backward()?;
```

初始概率须在 0 和 1 之间，根节点的保留概率为零。CPU 支持 F32 和 F64，GPU 可将该模型封装为 F32 的 `SpikingLayer::sequence` 或 `SpikingLayer::rate`。示例中的显式正则项由 CPU 计算图构造。训练结束后同步权重，调用 `tree.into_hard(0.5)?` 断开低概率连接。断开后的子树成为独立的根，保留边恢复到未乘门控的物理电导。建议在验证集复核。需要变更父节点时可用前面的候选树学习或离散编辑。

#### 编辑多层模型

当区室数决定相邻投影的宽度时，用一个 `snn::HhModelEdit` 描述整次编辑。`change.cable(&layer, |tree| ...)` 生成新层和区室映射。用 `change.linear(&bridge, Some(&left), Some(&right))?` 分别迁移输入列和输出行。未变化的轴传 `None`，新增坐标默认补零。若新增连接需要参与信号传播，按模型需要设置初值。自定义参数可用 `change.parameter(&weight, &[Some(&right), Some(&left)], 0.)?` 按张量轴的顺序迁移。

```rust
let mut change = xiyiml::snn::HhModelEdit::new();
let candidate = model.grow(&mut change)?;
let next_optimizer = change.adam(&model, &candidate, &optimizer)?;
model = candidate;
optimizer = next_optimizer;
```

CPU 可用 `change.adam` 或 `change.sgd` 保留未删除位置的优化器历史。原优化器应包含模型的全部可训练叶子。GPU 训练使用[多层编辑会话](gpu.md#多层-hh-和相邻投影)。[CPU 形状与历史测试](../tests/snn_cable_edit.rs)和[多层网络完整用例](../crates/xiyiml-gpu/tests/cable_model_edit.rs)给出了模型构造方法。

### 选择积分器

每个子步时长为 `dt / substeps`（ms）。三种积分器都通过 [Hines 树形消元](https://pubmed.ncbi.nlm.nih.gov/6698635/) 求解膜电压，突触释放为 `sigmoid((V_pre - v_half) / slope)`，允许双向反馈与自连接。

| `HhSolver` | 门控和突触 | 电压 |
| --- | --- | --- |
| `RushLarsen`（默认） | 按起点电压进行 [指数门控更新](https://finsberg.github.io/gotranx/docs/schemes/rush_larsen.html)，突触指数松弛 | 用新电导做一次隐式求解 |
| `BackwardEuler` | 按起点电压进行后向欧拉门控更新，突触指数松弛 | 用新电导做一次隐式求解 |
| `Implicit` | 在子步终点电压上对门控和突触同时使用后向欧拉 | 迭代更新电压、门控、突触，直到耦合方程收敛 |

`Implicit` 首先使用不动点迭代。CPU 在迭代停滞时，对独立区室使用带区间保护的牛顿步，对耦合系统尝试阻尼牛顿法。满足直接消元条件的树形伴随方程用 Hines 求解，复杂反馈等情形使用重启 GMRES。奇异雅可比和极端步长仍可能导致失败。GPU 对独立细胞使用带区间保护的标量牛顿迭代及解析伴随。耦合网络按残差调整松弛系数，把局部自反馈计入对角项，并按未松弛的原方程残差判定收敛。强反馈可能产生多个满足容差的根。此时要减小时间步复核轨迹，单次残差很小也无法保证解唯一。训练历史只保存子步端点。`with_iterations(max, tolerance)` 默认取 32 次和 1e-6，前向容差单位为 mV，反向使用相对容差。CPU 在正向或伴随未收敛时返回错误。请适当减小 `dt`、增加子步数，或增加迭代上限。F32 计算可先试 1e-5 mV。[GPU 误差检查和精度选择](gpu.md#hh-cable-training)也适用于训练。

#### 检查隐式方程的奇异性

对 `HhSolver::Implicit`，可在 CPU 上调用 `cell.check_implicit_jacobian(&input, initial.as_ref())?`。没有初态时传 `None`。该函数沿时间优先输入逐子步检查约化电压雅可比，无需构建损失。发生错误时可按样本、时间步、子步和主元区室定位。主元编号只表明消元中断的位置。输入、参数、拓扑或初态改变后需重新检查。

CPU 首先用行占优等条件确认可逆性，必要时对稀疏系统做行缩放和部分选主元消元，可以检测与损失种子正交的奇异方向。高连通图可能产生较多额外非零元。GPU 一阶反传对纯树与局部自反馈使用树形检查。存在跨区室定向反馈时，在缓冲区容量允许的情况下，对每个不超过 64 个区室的弱连通分量进行附加秩检查。较大分量、存储受限的设备和独立 GPU 高阶路径建议先做 CPU 预检。有限精度的秩判定受容差影响，局部可逆也不能保证全局解唯一。

#### 检查隐式解的连续性

在有强反馈的模型中，先用代表性的时间优先电流和初态检查步长。下面的 `cell` 使用 `HhSolver::Implicit`，`input` 形状为 `[time, batch, compartments]`。

```rust
let report = cell.implicit_diagnostics(&input, None)?;
let (refined, accepted) = cell.calibrate_implicit(
    &input, None, xiyiml::snn::HhRefinement::default(),
)?;
```

`implicit_diagnostics` 比较当前网格与子步数翻倍的网格。报告包括对齐端点的电压误差、门控与突触状态误差、最大单步电压变化、雅可比矩阵的最小对角占优裕度，以及脉冲读出时逐帧计数的差异。非正裕度表示这项判据无法确认局部可逆性。

`calibrate_implicit` 在 CPU 上用双精度反复细化，要求连续两轮比较通过，超过 `max_substeps` 仍不满足时返回错误。返回的 `refined` 与原模型共享参数，训练或绑定 GPU 时使用选定的固定子步数。求导针对细化后的离散方程。这个检查只覆盖给定轨迹，不能证明全局唯一性，也不能给奇异方程定义梯度。电流、参数或拓扑变化较大时请重新检查，并在目标设备上复核轨迹。

### 二阶导数与 Hessian 向量积

CPU 支持 F32 和 F64，区室求解内部用 F64。两端默认使用一阶求导。调用 `with_higher_order(true)` 启用 CPU 可微分重放。下面以全 1 方向计算损失对几何参数的 Hessian 向量积。

```rust
fn geometry_hvp() -> Result<Tensor> {
    let cell = fitted_tree()?.with_higher_order(true);
    let params = cell.geometry_log_gains().unwrap().clone();
    let x = Tensor::full(&[3, cell.morphology().len()], 8., DType::F32)?;
    let y = cell.multi_step_with_state(&x, None)?.0;
    let parents = [params];
    let grad = y.sum()?.gradients(&parents, None, true)?.remove(0);
    grad.sum()?.gradients(&parents, None, false).map(|mut h| h.remove(0))
}
```

重放会增加计算图和内存开销。全隐式模式的导数保证到二阶，有耦合时会构造局部稠密电压雅可比矩阵，适合小网络与短窗口。精密二阶分析建议从建模开始使用 F64。CPU 脉冲读出沿用替代梯度。GPU 的电压和脉冲读出都可直接调用[设备端 Hessian 向量积](gpu.md#hh-cable-training)。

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

训练与评估控制转码、随机采样和归一化统计。在 CPU 模型上使用 `net.eval()` 和 `net.train()`，在已绑定的 F32 [GPU 模型](snn-gpu-graphs.md#切换训练与评估)上使用 `model.eval()?` 和 `model.train()?`。切换训练与评估会保留时间布局和设备权重。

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

### 转码模式、随机流与可塑性

- `layer::SpikeCountToBinary::new(slots)?` 与 `layer::TemporalBinSum::new(slots)?` 默认在训练中原样传递输入，评估时转换。`always_convert(true)` 可让两个模式都转换。`functional::SpikeCoding` 和函数式调用始终转换。层默认采用时间优先布局，也可在绑定前设置 `BatchFirst` 或 `TimeLast`。已绑定的 F32 GPU 模型可[原地切换模式](snn-gpu-graphs.md#切换训练与评估)，请按输出时间长度调整时序标签和外部梯度。
- GPU `PopulationMode::Poisson` 按 CPU 时间优先次序分配随机数，输出保持批量优先。反向沿高斯发放概率使用直通梯度。调用 `sync_to_cpu()` 可将更新后的随机流同步到源模型，从而继续在 CPU 采样。不同设备的浮点运算若令概率跨过采样阈值，个别脉冲可能不同。
- `Stdp` 和 `GpuStdp` 的 `with_modulation` 接收返回 `(f_pre, f_post)` 的张量函数。返回值需可广播至权重形状，调用一次更新时只按当前权重计算一次，覆盖内置权重调制。GPU 回调使用同一设备的 F32 张量。示例见 [CPU](../tests/snn_plasticity.rs) 与 [GPU](../crates/xiyiml-gpu/tests/plasticity.rs)。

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

IF、LIF 与 PLIF 的[标准回归](../tools/generate_snn_reference.py)和[跨调用轨迹](../tools/generate_snn_stream.py)使用 SpikingJelly 2.1.0。关闭输入衰减时，固定 LIF 先计算 `v - (v - rest) / tau`，再加上输入。旧版在零复位时先乘留存系数，靠近阈值时一个浮点间隔就可能改变脉冲。

XiyiML follows SpikingJelly 2.1.0 in both training and evaluation. With input decay disabled, subtract leak before adding the input. Rounding at threshold may change spikes compared to earlier releases.

### 膜轨迹与梯度 · Voltage trajectories

```rust
use xiyiml::{DType, Result, Tensor, snn::Neuron};

fn main() -> Result<()> {
    let mut cell = Neuron::lif(3., false, Default::default())?;
    cell.store_v_seq(true);
    let x = Tensor::full(&[4, 2], 0.5, DType::F32)?;
    x.set_requires_grad(true)?;
    let spikes = cell.multi_step(&x)?;
    let voltage = cell.v_seq()?.unwrap();
    spikes.sum()?.add(&voltage.sum()?.scale(0.1)?)?.backward()?;
    cell.detach_state();
    Ok(())
}
```

`single_step` 追加复位后的电压，`multi_step` 将历史替换为本次调用的 `[T, ..单帧形状]`，下一次调用仍从末态继续。`store_v_seq(false)` 只释放轨迹，`reset` 同时清除膜状态。若希望显式指定初态且不改内部历史，使用 `multi_step_trace(&x, initial)`。`SpikingLayer` 的多步批次默认独立，调用 `.streaming()?` 切换为连续输入。

Use `store_v_seq(true)` to record post-reset states. Single steps append and a new sequence replaces the history. `detach_state` keeps values and truncates gradients. See [GPU trace losses and cross-call gradients](snn-spike-tape.md).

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
