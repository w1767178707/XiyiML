# 按训练预算自动选择时间分块

另见[GPU 整网显存规划与重算](snn-network-memory.md)。

`snn::memopt::AutoCheckpoint` 适用于可用显式状态描述的 CPU 时序网络。把整网的一段计算放进 `step`，显式传入每个初态和可训练参数，使用 `run` 一次完成采样、选择分块并执行。每一块的输出和末态都可参与损失，反向重算时梯度能穿过块边界。

```rust
use xiyiml::{
    Result, Tensor,
    snn::{Neuron, functional::multi_step_forward, memopt::AutoCheckpoint},
};

fn main() -> Result<()> {
    let x = Tensor::ones(&[64, 4])?;
    let init = [Tensor::zeros(&[4])?, Tensor::zeros(&[4])?];
    let params = [Tensor::parameter(vec![0.8; 4], [4])?];
    let first = Neuron::lif(2., true, Default::default())?;
    let second = Neuron::integrate_and_fire(Default::default())?;

    let mut scan = AutoCheckpoint::new(move |chunk, state, p| {
        let mut v = state[0].clone();
        let mut u = state[1].clone();
        let y = multi_step_forward(chunk, |x| {
            let (s, v_next) = first.single_step_with_state(x, Some(&v))?;
            let (z, u_next) = second.single_step_with_state(&s.mul(&p[0])?, Some(&u))?;
            v = v_next;
            u = u_next;
            Ok(z)
        })?;
        Ok((y, vec![v, u]))
    });
    let result = scan.run(&x, &init, &params, Some(64 * 1024))?;
    let loss = result.output.mean()?.add(&result.states[1].mean()?)?;
    loss.backward()?;
    assert!(params[0].grad().is_some());
    println!("块长 {}，估计峰值 {} 字节", result.plan.chunk, result.plan.estimated_peak_bytes);
    Ok(())
}
```

- 输入为时间优先布局 `[time, ...]`。传入 `None` 选择最低估算峰值，传入 `Some(bytes)` 在满足预算的方案中优先减少分块。预算不足时，返回可行方案所需的最低估算字节数。
- 首次采样用输入、状态与参数的私有副本执行一帧，并开启梯度记录。采样要求当前线程没有活动的 profiler。可先调用 `scan.plan(&x, &init, &params, None)?` 预热，再开启外层 profiler。
- 同一实例保留最近一份剖析数据。只改变序列长度或预算时复用每帧成本。帧形状、状态和参数的数量、形状、类型、梯度需求或自动混合精度设置改变时重新采样。模型计算内容改变而张量规格不变时调用 `scan.clear_profile()`。
- 回调须确定、无副作用，状态的数量、形状和数据类型在各块之间保持一致。所有需要梯度的模型参数均通过参数切片显式传入。不要在回调里隐式续态、更新运行统计或使用未受控的随机数。
- 估算包括保留的张量、稠密回放校验快照与一个重算块，按单帧采样外推。梯度、分配器开销、计算内核临时区、已有输入和进程的其他存储不在预算内。数据相关的分支、每步开销变化较大的模型可改用手动 `CheckpointEstimate::new`。该估算不能限制设备显存或进程实际占用。

运行 `cargo test --test snn_auto_checkpoint --test snn_checkpoint_plan` 可验证整段梯度、预算边界、缓存和回放约束。

## GPU 神经元反向

`xiyiml_gpu::GpuNeuron` 的 `backward_with_budget` 适用于只需要输入、初态和可训练标量梯度的情况。输入为时间优先的 `GpuTensor`，上游梯度与输入同形时对脉冲序列求导，与单帧同形时对时间平均发放率求导。

```rust
use xiyiml::Result;
use xiyiml_gpu::{GpuNeuron, GpuTensor, SpikeGradients};

fn backward(
    neuron: &GpuNeuron,
    x: &GpuTensor,
    seed: &GpuTensor,
) -> Result<SpikeGradients> {
    let bytes = 64 * 1024 * 1024;
    let plan = neuron.backward_plan(x, seed, Some(bytes))?;
    println!("块数 {}，估计附加显存 {} 字节", plan.chunks, plan.estimated_peak_bytes);
    neuron.backward_with_budget(x, None, seed, None, Some(bytes))
}
```

传入 `Some(bytes)` 时优先选满足预算且分块最少的方案。完整反向符合预算时直接复用单次扫描。传入 `None` 时选择估计峰值最低的方案。分块执行保留各块的起始电压，反向按相反顺序重算，把后一块的初态梯度传给前一块，同时累加标量权重梯度。输出保留 `grad_input`、`grad_initial`、可选的 `grad_w` 和实际使用的计划 `plan`。需要整段脉冲和电压输出时使用原有 `spikes_vjp` 或 `spike_rate_vjp`。

该估计只覆盖单个神经元层一次反传新增的设备张量，不包含输入、种子、权重、设备分配器、驱动开销及其他已提交任务。全长输入梯度仍需放入一个缓冲区。分块执行会在各段间等待以缩短临时缓冲区的生命周期，计算过程无需把张量读回 CPU，不能嵌套在批录制或回放中。改变分块会改变标量归约和发放率梯度缩放的浮点舍入。

使用支持 Vulkan 计算的硬件运行 `cargo test --manifest-path crates/xiyiml-gpu/Cargo.toml --test spike_memory -- --ignored`。
