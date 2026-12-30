# 监控自定义网络与设备执行

## 在 CPU 上挂载多层观测

`Monitor::attach` 按 `Sequential` 的子层名和 `ForwardGraph` 的层名解析路径。没有显式图层名时使用从 1 开始的图操作编号。嵌套层用点号连接。空路径列表选取全部可见叶层。已借用其他模块的图可直接传给 `attach_graph`。

```rust
use xiyiml::{Result, Tensor, nn::{self, ForwardGraph}, snn::monitor::Monitor};

fn main() -> Result<()> {
    let encoder = nn::Sequential::new().add_named("relu", nn::Relu)?;
    let graph = ForwardGraph::build(|g, x| {
        let y = g.apply_named(x, "encoder", &encoder)?;
        g.add(x, y)
    })?;
    let monitor = Monitor::new(16)?;
    let observed = monitor.attach_graph(&graph, &["encoder.relu"])?;
    let x = Tensor::parameter(vec![1., -1.], [1, 2])?;
    observed.forward(&x)?.sum()?.backward()?;
    let record = monitor.get(0).unwrap();
    assert_eq!(record.grad_input.unwrap().data(), [1., 0.]);
    Ok(())
}
```

重复使用同一个会话即可连续采集，多个端口用 `observed.forward_multi(&[...])`。监控执行只捕获实际的图层调用，保留残差边和多端口连接。为了获得中间值，观察执行不合并相邻图层。失败调用不会向日志追加部分记录，已运行层内部的状态变化仍然有效。直接使用原模型前向不会生成这些记录。

自定义模型只实现了 `forward` 时，监控会把它当作一个叶层。若需观察内部激活，可用 `monitor.wrap` 包装具体字段，或实现等价的 `forward_graph`。不要根据 `named_children` 的顺序猜测残差、递归或分支的执行顺序。

## 监控任意模型的可训练参数

`let hooks = monitor.watch_parameters(&model, &[])?;` 可持续观测普通 `backward`，无需改写前向。参数名按 `named_parameters` 解析，重复的共享参数只记录一次。记录中 `output` 为可选的参数快照，`grad_output` 为本次成功反向后的累计梯度。通过 `drop(hooks)` 移除钩子。使用此接口须开启 `Capture.grad_outputs`。函数式求导和手工设置梯度不会触发该钩子。

## 在 GPU 上保留激活和梯度

```rust
use xiyiml::{DType, Result, Tensor, snn::flex::FlexSn};
use xiyiml_gpu::Gpu;

fn main() -> Result<()> {
    let cell = FlexSn::portable([0.], [], |x, [v], []| {
        let y = x + v * 0.5;
        (y, [y])
    })?;
    let gpu = Gpu::new()?;
    let model = gpu.accelerate(&cell)?;
    let mut observed = model.monitor(8, &[])?;
    let x = gpu.upload(&Tensor::full(&[2, 4], 1., DType::F32)?)?;
    let _ = observed.vjp(&[&x], &[&x])?;
    let record = observed.records().back().unwrap();
    let result = record.output.to_cpu()?;
    assert_eq!(result.shape(), [2, 4]);
    Ok(())
}
```

- `observed.slots()` 列出当前选择的执行槽。可在新会话中传入指定槽号，例如 `model.monitor(8, &[1])`。执行槽从 1 开始，按 GPU 实际编译结果编号。融合前的多个逻辑层可能只产生一个槽，输入占位和内部别名无法单独观察。
- `forward` 和 `forward_multi` 采集主输入和输出。使用 `vjp` 可在同一轮执行中采集连接到损失的节点输出梯度，包括多条分支汇合的梯度。记录中的 `layer` 表示可复用的内核编号，函数节点为 `None`。
- 容量按记录数计算。激活与梯度在设备上独立复制，只有显式下载时才传回 CPU。用 `set_enabled(false)` 暂停，用 `clear()` 释放日志持有的快照。采集会增加显存用量和设备复制开销。
- 设备时序会话当前面向全 GPU 的 F32 执行图，不能挂载到混合 CPU 回退路径、F64 或紧凑半精度模型。常规训练步骤需显式改为该会话的 VJP 才能观察内部梯度。

```powershell
cargo test --test snn_monitor_tree
cargo test --manifest-path crates/xiyiml-gpu/Cargo.toml --test snn_monitor_gpu -- --ignored
```

## 各执行槽的耗时与内存

`model.profile_layers(&[&x], Some(&[&dy]))?` 返回同一轮执行的 `(GraphGradients, Vec<GpuLayerSample>)`。将第二个参数设为 `None` 只执行前向。每个样本标注执行槽、内核编号和前反向方向，跳过内部别名。融合层按实际执行槽统计。只有参与反传的槽才会有反向记录。

启用分析后会在槽之间结束计算通道并读回时间戳，适合定位热点。时间包含通道边界开销。设备不支持时间戳、计数器逆序或单次记录超过查询上限时，相应的 `elapsed_ns` 为空。普通执行不插入计时点。

`before` 和 `after` 是编码各槽命令时的设备分配器快照，包含本上下文在用的其他资源。可随时调用 `gpu.memory_snapshot()` 查看分配和预留字节。没有可用的分配器报告时返回 `None`。快照差额不能直接当作该层的独占显存。
