# 脉冲网络监测与工作量统计 / Monitoring and workload counts

下例在一次前向执行中同时采集两个脉冲层的输入、输出、末态电压、梯度和逐帧发放数。批量在前，发放率层的统计取池化前的脉冲。点分路径与模型子层命名一致。空列表监测所有叶层。

This example records two spiking layers in one batch-first forward. Each record includes input, output, final voltage, gradients and per-frame spike counts. Rate readouts count spikes before pooling. Dotted paths match registered layer names. An empty path list watches every leaf.

```rust
use xiyiml::{
    Result, Tensor,
    nn::Sequential,
    snn::{
        Neuron, SpikingLayer,
        monitor::{Capture, Monitor},
        stats::{Inspector, Profile},
    },
};

fn main() -> Result<()> {
    let head = Sequential::new().add_named("rate", SpikingLayer::rate(
        Neuron::lif(2., false, Default::default())?,
    ))?;
    let model = Sequential::new()
        .add_named("cell", SpikingLayer::sequence(
            Neuron::integrate_and_fire(Default::default())?,
        ))?
        .add_named("head", head)?;
    let x = Tensor::parameter(vec![1., 0., 0., 1., 1., 0.], [2, 3, 1])?;
    let log = Monitor::with_spike_statistics(8, Capture::default(), 1)?;
    let mut profile = Profile::default();
    let y = Inspector::new()
        .strict(true)
        .watch(&log, &["cell", "head.rate"])?
        .forward_sequential(&model, &x, &[], &mut profile)?;
    y.sum()?.backward()?;
    assert_eq!(profile.total().neuron_updates, 12);
    assert!(log.named("head.rate")[0].grad_input.is_some());
    assert_eq!(log.get(0).unwrap().statistics.unwrap().per_frame, [2., 1., 0.]);
    Ok(())
}
```

## 接口 / API

| 方法 / Method | 用途 | Behavior |
|---|---|---|
| `Monitor::forward_sequential` | 只监测选中路径 | Observe selected paths without profiling |
| `Monitor::forward_type::<M>` | 只监测确切类型匹配的叶层 | Observe every leaf whose concrete type is M |
| `Monitor::disable`、`enable`、`clear`、`close` | 暂停、恢复、清空、永久停止。克隆共享历史 | Pause, resume, clear or permanently stop recording across clones |
| `Inspector::attribute::<M>` | 在 `When::Before` 或 `When::After` 调用读取器，将可选张量的独立副本写入 `Record::attributes` | Snapshot an optional tensor before or after a watched forward |
| `Inspector::counter::<M>` | 用自定义规则补充或覆盖同类型层的计数 | Supply or replace counting rules for a concrete type |
| `Inspector::strict(true)` | 遇到未配置统计的叶层时，在执行前拒绝该请求 | Reject uncounted leaves before running any layer |
| `Operations` | 显式计算矩阵乘法、加偏置、批归一化、注意力、池化的逻辑操作量 | Explicit arithmetic counts for matrix products, bias, batch norm, attention and pooling |
| `xiyiml::register_step_children!(first, second)` | 在自定义 `Module` 实现中按字段名注册子层和步进模式传播 | Register fields by name and propagate step mode inside a custom Module implementation |

```rust
use xiyiml::{
    Result, Tensor,
    nn::{Linear, Sequential},
    random::Rng,
    snn::{monitor::Monitor, stats::{Inspector, LayerStats, Profile, When}},
};

fn main() -> Result<()> {
    let model = Sequential::new().add(Linear::new(2, 3, true, &mut Rng::new(7))?);
    let log = Monitor::new(1)?;
    let mut inspect = Inspector::new();
    inspect.watch_type::<Linear>(&log)
        .attribute::<Linear>("w", When::Before, |m| Ok(Some(m.weight.clone())))?
        .counter::<Linear>(|m, input, _, signal| LayerStats::linear(input, m, signal));
    let mut profile = Profile::default();
    let _ = inspect.forward_sequential(
        &model, &Tensor::ones(&[1, 2])?, &["0"], &mut profile,
    )?;
    assert_eq!(log.get(0).unwrap().attributes["w"].shape(), [3, 2]);
    assert_eq!(profile.total().dense_flops()?, 15);
    Ok(())
}
```

## 计数口径 / Interpretation

- 自动遍历支持嵌套 `Sequential`，覆盖线性、常规卷积、转置卷积、对应帧容器及常见 `SpikingLayer`。自定义分支整体视为一个叶层。普通前向调用不安装全局钩子。
- `spike_inputs` 列出接收整数事件的突触路径，其他路径按模拟量统计。正负脉冲按绝对次数计数。连续神经元按实际状态精度和子步数计算。能耗为逻辑估计。
- `Operations::matmul` 和 `addmm` 接受批次维度一致的矩阵，自动区分二值操作数和模拟量。注意力只统计矩阵积。池化按每个输出窗口计量。详细示例和独立参考值见 [测试](../tests/snn_stats_inspection.rs)。
- 路径和规则检查发生在执行前。后续失败会丢弃当次统计与记录，已执行层的在线状态仍会变化。监测连续值时使用 `Monitor::new`，脉冲专用统计只适用于事件值。
- 多副本 `DataParallel` 按第 0 轴切分。多步网络使用 `BatchFirst` 或 `TimeLast`。需要保留单步流时使用独立模型或单个副本。

Nested Sequential networks support linear layers, ordinary and transposed convolutions, their frame wrappers and common SpikingLayer cells. Custom branches count as single leaves. No global hooks are installed. List integer-event synapse paths in `spike_inputs`. Signed events contribute their magnitude. Continuous cells use actual state precision and substeps. Energy is an estimate.

Explicit matrix counts classify binary inputs and require matching batch axes. Attention counts dot products only. Failed passes discard observations and totals. Already executed layers can still update their state. Use `Monitor::new` for analog outputs. Multiple DataParallel replicas split axis zero and need batch-first or time-last layouts. For stateful single-step inference use a single replica.
