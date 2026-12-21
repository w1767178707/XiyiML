# 在 CPU 与 Vulkan 上使用同一个训练入口

`0.1.6-alpha` 中，CPU 库提供 `autograd::module_vjp`。完整源码的 `xiyiml-gpu` 扩展提供 `Device`，可让同一段模型代码显式选择 CPU 或 GPU。使用 CPU 核心库时无需安装 GPU 依赖。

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

## 逐帧回归

[多区室 HH 训练](gpu.md#hh-cable-training)使用 `let mut runner = device.bind(&model)?;`，通过 `let batch = runner.prepare_mse(&input, &target)?;` 预备批次，再调用 `runner.adam(config)?.train_prepared(&batch, steps)?;`。序列回归可直接传入与输出形状完全一致的 `[批次, 时间, 特征]` 目标。MSE 对全部元素取平均，梯度保留模型的输出形状。目标即使元素总数相同，交换时间轴和特征轴也会触发形状错误。分类接口仍使用二维 logits。

当模型参数为 F64 时，`Device::Gpu` 的 `bind` 和 `bind_graph` 会选择[完整双精度后端](gpu.md#双精度训练和二阶求导)。可用 `runner.is_gpu_f64()` 确认。输入和回归目标也须为 F64。无参数的层和图可分别使用 `bind_f64`、`bind_graph_f64`。支持线性层、1D 到 3D 卷积与转置卷积、Dropout 系列、RReLU、部分激活、广播、向量与批量矩阵乘、拆分与合并注意力头、简单归约、固定树 HH 层以及[显式状态循环](gpu.md#带显式状态的-f64-循环)。可用 `prepare_mse`、外部梯度、标量目标及单输入单输出的二维 logits 分类训练。混合权重类型、未支持的节点或缺少硬件双精度能力会返回错误。候选树和门控树的 GPU 训练使用 F32。

## 自定义模型和二阶导数

优先将网络写为 `ForwardGraph` 或在 `Module::forward_graph` 返回计算图。图可以借用外部层，共享同一个参数或返回多个结果。实现了图接口的借用模型可传给 `device.bind_module(&model)?`，无需把外层模型改成 `'static`。用 `g.call_graph(&child, &ports)?` 或 `g.call_module(&block, &ports)?` 组合多端口子图。请在组合完成后对单步图做序列展开。

已有的 CPU 层也能为 GPU 声明运算。下面的层用可训练向量逐通道缩放输入。注册一次即可在支持乘法的 F32 与 F64 图上使用反向传播、Jacobian 向量积和 Hessian 向量积。

```rust
use xiyiml::{Result, Tensor, nn::Module};
use xiyiml_gpu::{Device, GpuRegistry, ModelDirection, ModelGradients};

#[derive(Debug)]
struct Gain(Tensor);

impl Module for Gain {
    fn parameters(&self) -> Vec<Tensor> { vec![self.0.clone()] }
    fn forward(&self, x: &Tensor) -> Result<Tensor> { x.mul(&self.0) }
}

fn curvature(device: Device<'_>, gain: &Gain, x: &Tensor,
             dx: &Tensor, target: &Tensor) -> Result<ModelGradients> {
    let mut registry = GpuRegistry::default();
    registry.register_graph::<Gain>(|_, g, x, p| g.mul(x, p[0]))?;
    let runner = device.bind_with(gain, &registry)?;
    let d = ModelDirection { inputs: &[Some(dx)], parameters: &[] };
    runner.mse_hessian_vector_product(&[x], &d, target)
}
```

- CPU 执行原始的 `forward`，GPU 使用图中的表达式。两者的含义应当一致。权重句柄按该层的 `parameters()` 顺序传入。需要训练的叶子应启用 `requires_grad`。原生内置层优先。原始设备回调 `GpuOperator` 的内部逻辑对框架不可见，仍须为高阶求导提供规则。
- 已有图用 `bind_graph_with`，借用模型用 `bind_module_with`。无权重图或模块可以用 `bind_graph_f64_with`、`bind_f64_with` 明确要求双精度。F32 和 F64 编译器都用显式栈检查递归嵌套。用户在 `parameters()` 等方法中自行编写的递归仍受线程栈限制。
- `runner.jvp(&[x], &d)?` 返回每个输出端口的方向导数。固定上游种子可用 `runner.hessian_vector_product(&[x], &d, &[seed])?`。示例中的 MSE 接口还会计入损失自身的曲率。返回的 `outputs` 是前向值，`inputs` 和 `parameters` 是乘积结果。每次独立调用都会执行一次前向。随机模型要注意抽样顺序。
- 空方向切片表示整组置零，非空切片按输入顺序或当前 `runner.parameter_ids()` 的唯一参数顺序填写。未指定方向和被冻结的参数填 `None`。不同后端的绑定顺序可能不同，请按 ID 匹配。参数方向为零时，输入和参数的混合二阶项仍可能非零。F64 会比对模型声明和图中使用的参数 ID。需要共享时复用同一个张量。不同的参数对象不可指向同一块存储，避免同步时覆盖更新。
- 仅使用 CPU 时可直接调用 `autograd::module_jvp`、`module_hessian_vector_product` 和 `module_mse_hessian_vector_product`。CPU 需要算子可构建导数图，HH 需启用 `with_higher_order(true)`。GPU 支持的节点见[覆盖表](gpu-coverage.md)。

[CPU 联合求导](../tests/module_higher.rs) · [自定义算子与深层网络](../crates/xiyiml-gpu/tests/registered.rs) · [F64 联合求导、变长循环与梯度对照](../crates/xiyiml-gpu/tests/graph64/higher.rs)

## 端口与状态

- `forward_multi` 返回按图输出顺序排列的主机张量。`vjp` 在一次前向后联合反传，返回 `ModelGradients`。输入按端口排列。同一张量传给两个端口时，每个端口独立求导。参数按原 CPU 张量的 `id()` 查询，共享层的多次贡献合并到同一项。冻结、无连接和离散输入的梯度为 `None`。
- `vjp` 保留已有叶梯度，不把输入接回上游计算图。CPU 支持高阶导数的算子仍可通过 `autograd::gradients(..., true)` 继续求导。GPU 根据图中算子的导数支持情况提供一阶反传和二阶向量积。浮点输入、方向、种子和权重使用对应后端的精度。F32 后端的嵌入索引使用 I64。
- 一次成功的训练态前向会推进 BatchNorm 统计和随机流。失败的 CPU 训练调用会恢复已注册缓冲区和随机流，自定义模块需正确注册状态。任意外部副作用无法自动回滚。随机模型不要先运行一次 `vjp` 再把对应种子用于新一次前向。需要同一份随机输出时，可把目标接入图或使用设备端 `step_with_loss`。
- 便携接口以主机张量为边界。切换 GPU 后会显式上传输入并取回结果。训练循环需要数据常驻设备时，在循环外调用 `gpu.accelerate_graph`，使用 `GpuTensor` 版本的 `forward_multi`、`vjp`、`step_objective` 和 `step_gradients`。参数同步、[断点续训](gpu-resume.md)和[分布式更新](distributed-training.md)分别由训练器控制。

## 验证

```sh
cargo test --offline --locked --test model_vjp
cargo test --offline --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --test portable_autograd -- --include-ignored --test-threads=1
cargo run --offline --locked --release --manifest-path crates/xiyiml-gpu/Cargo.toml --example train_regression
```

最后一条运行[训练步对照程序](../crates/xiyiml-gpu/examples/train_regression.rs)。两组输入依次为批量 128、32 到 256 维，以及批量 16、32 到 4096 维。每组固定权重种子 71、学习率 0.01，预热 6 步，再取 9 个窗口的每步中位耗时。每个 CPU 窗口 8 步，每个 GPU 窗口 48 步。GPU 数据已驻留显卡，在计时前及每个窗口末端等待完成。要对照不同修订，请在相同编译选项、硬件和电源模式下用同一程序交替运行，避免后台编译。
