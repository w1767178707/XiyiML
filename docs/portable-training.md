# 在 CPU 与 Vulkan 上使用同一个训练入口

`0.1.5-alpha` 中，CPU 库提供 `autograd::module_vjp`。完整源码的 `xiyiml-gpu` 扩展提供 `Device`，可让同一段模型代码显式选择 CPU 或 GPU。使用 CPU 核心库时无需安装 GPU 依赖。

## 标量目标和外部梯度

下面的训练函数接受两个形状分别为 `[B,32]`、`[B,8]` 的 F32 张量。用 `Device::Cpu` 或 `Device::Gpu(&gpu)` 选择执行位置。若模型已持有 `ForwardGraph`，调用 `bind_graph`。普通层或实现 `Module` 的自定义网络使用 `bind`。

```rust
use xiyiml::{
    DType, Result, Tensor, nn::{ForwardGraph, Linear, Module, RegressionLoss},
    random::Rng,
};
use xiyiml_gpu::Device;

fn train(device: Device<'_>, x: &Tensor, target: &Tensor) -> Result<Linear> {
    let layer = Linear::new(32, 8, true, &mut Rng::new(71))?;
    layer.to_dtype(DType::F32)?;
    {
        let graph = ForwardGraph::build_multi(2, |g, inputs| {
            let y = g.apply(inputs[0], &layer)?;
            let loss = g.regression_loss(y, inputs[1], RegressionLoss::Huber(1.0))?;
            Ok(vec![loss])
        })?;
        let mut runner = device.bind_graph(&graph)?;
        let batch = [x, target];
        let seed = Tensor::full(&[], 1., DType::F32)?;
        let vjp = runner.vjp(&batch, &[&seed])?;
        assert!(vjp.parameters[&layer.weight.id()].is_some());
        assert!(vjp.inputs[1].is_some());

        let loss = runner.step_objective(&batch, 0.01)?;
        println!("SGD 前的损失 {loss}");
        {
            let mut adam = runner.adam(Default::default())?;
            adam.step_objective(&batch)?;
            adam.step_gradients(&batch, &[&seed])?;
        }
        runner.sync_to_cpu()?;
    }
    Ok(layer)
}
```

示例依次演示两个优化器。持续训练时一般只选择一个，并在批次循环外构造。每次 `step_objective` 都对唯一的标量输出应用单位梯度，返回本次更新前的损失。`step_gradients` 接受每个输出的梯度，形状必须完全匹配，不额外按批量取平均。标量种子的形状是 `[]`。多任务训练可给不同输出传入不同的权重，重复输出会把种子相加。

四种 `RegressionLoss` 在预测和目标间逐元素计算并取全体均值。输入形状必须相同且非空，训练时请使用有限浮点数。Huber 的 delta 必须大于零，Smooth L1 的 beta 等于零时使用 MAE。两侧均有梯度。已有图中的 `sub → square → reshape([-1]) → mean_dim(0,false)` 可自动合并。若残差或平方值仍需传给其他输出，原有计算会保留。广播减法仍按广播维度归并梯度。

## 端口与状态

- `forward_multi` 返回按图输出顺序排列的主机张量。`vjp` 在一次前向后联合反传，返回 `ModelGradients`。输入按端口排列。同一张量传给两个端口时，每个端口独立求导。参数按原 CPU 张量的 `id()` 查询，共享层的多次贡献合并到同一项。冻结、无连接和离散输入的梯度为 `None`。
- `vjp` 保留已有叶梯度，不把输入接回上游计算图。CPU 支持高阶导数的算子仍可通过 `autograd::gradients(..., true)` 继续求导。GPU 通用接口仅支持可编译设备图的一阶反传。训练数据、权重及种子使用 F32，嵌入索引使用 I64，输出使用浮点类型。
- 一次成功的训练态前向会推进 BatchNorm 统计和随机流。失败的 CPU 训练调用会恢复已注册缓冲区和随机流，自定义模块需正确注册状态。任意外部副作用无法自动回滚。随机模型不要先运行一次 `vjp` 再把对应种子用于新一次前向。需要同一份随机输出时，可把目标接入图或使用设备端 `step_with_loss`。
- 便携接口以主机张量为边界。切换 GPU 后会显式上传输入并取回结果。训练循环需要数据常驻设备时，在循环外调用 `gpu.accelerate_graph`，使用 `GpuTensor` 版本的 `forward_multi`、`vjp`、`step_objective` 和 `step_gradients`。参数同步、[断点续训](gpu-resume.md)和[分布式更新](distributed-training.md)分别由训练器控制。

## 验证

```sh
cargo test --offline --locked --test model_vjp
cargo test --offline --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --test portable_autograd -- --include-ignored --test-threads=1
cargo run --offline --locked --release --manifest-path crates/xiyiml-gpu/Cargo.toml --example train_regression
```

最后一条运行[训练步对照程序](../crates/xiyiml-gpu/examples/train_regression.rs)。两组输入依次为批量 128、32 到 256 维，以及批量 16、32 到 4096 维。每组固定权重种子 71、学习率 0.01，预热 6 步，再取 9 个窗口的每步中位耗时。每个 CPU 窗口 8 步，每个 GPU 窗口 48 步。GPU 数据已驻留显卡，在计时前及每个窗口末端等待完成。要对照不同修订，请在相同编译选项、硬件和电源模式下用同一程序交替运行，避免后台编译。
