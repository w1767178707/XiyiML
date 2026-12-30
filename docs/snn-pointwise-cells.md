# 内置脉冲神经元的 GPU 训练

将神经元包装成 `SpikingLayer` 后调用 `accelerate`，即可在 GPU 上运行逐时间步的状态更新和一阶反向传播。下面用每个通道独立的阈值和共享偏移量训练一个 ActivationAwareIF 层。

```rust
use xiyiml::{
    DType, Result, Tensor,
    snn::{Neuron, Reset, SpikingLayer, Surrogate},
};
use xiyiml_gpu::{Accelerate, Gpu};

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    let threshold = Tensor::from_f32_values(vec![0.75, 1., 1.25], vec![3])?;
    threshold.set_requires_grad(true)?;
    let offset = Tensor::full(&[], 0.125, DType::F32)?;
    offset.set_requires_grad(true)?;
    let cell = Neuron::activation_aware_if(
        threshold, offset, 1, Reset::Soft, Surrogate::Sigmoid { alpha: 4. }, false,
    )?;
    let layer = SpikingLayer::sequence(cell);
    let mut model = layer.accelerate(&gpu)?;
    assert!(model.cpu_layers().is_empty());

    let x = gpu.upload(&Tensor::full(&[2, 8, 3, 4, 4], 0.375, DType::F32)?)?;
    let y = model.forward(&x)?;
    // 对所有输出的均值求导，再用 SGD 更新参数。
    let dy = gpu.upload(&Tensor::full(y.shape(), 1. / y.numel() as f64, DType::F32)?)?;
    model.step_gradients(&[&x], &[&dy], 0.001)?;
    model.sync_to_cpu()?;
    Ok(())
}
```

若只需要梯度，使用 `model.vjp(&[&x], &[&dy])?`。返回值中的 `inputs` 与 `parameters` 分别对应输入和模型参数。参数沿用原模型张量，绑定前可用 `set_requires_grad(false)` 冻结偏移量等参数。只需在 CPU 要读取训练后的权重时调用 `sync_to_cpu`。

## 布局与状态

- `SpikingLayer::sequence` 返回各步输出，`SpikingLayer::rate` 沿时间求平均。用 `nn::Module::set_step_mode` 选择 `BatchFirst`、`TimeMajor`、`TimeLast` 或 `Single`。
- `activation_aware_if` 的通道轴按去掉时间维的单帧计数，保留批次维。对于 `[B,T,C,H,W]`，单帧是 `[B,C,H,W]`，因此 `1` 和 `-3` 都指向 C。阈值与偏移量各自可以是标量或长度等于 C 的向量。训练时应保持阈值为正。
- 一次普通的 `forward` 从初始状态开始。CUBA 和 CLIF 除电压外还分别保留突触电流和互补状态，沿整条输入序列反传。

## 训练与评估

在已绑定的 F32 `Accelerated` 上调用 `model.eval()?` 验证，再调用 `model.train()?` 继续训练。内置 CLIF 和可移植 FlexSn 都支持这一用法。设备权重保持不变，`model.vjp(...)` 在评估模式下仍可使用。模式切换保留时间布局。需要更换时间轴时，在 CPU 层上设置 `set_step_mode` 后重新绑定。

若模型还包括转码、Dropout 或归一化层，第一次显式切换会统一各层的模式。参见[训练与评估切换示例](snn-gpu-graphs.md#切换训练与评估)。

## 直接支持的构造方法

| `Neuron` 方法 | 说明 |
| --- | --- |
| `ilif` | 多级输出先限幅，再舍入到最近整数，平局取偶数。默认替代梯度区间包含两个端点，也可以显式指定区间。 |
| `activation_aware_if` | 逐通道或共享阈值、偏移量，支持软复位与硬复位。 |
| `clif`、`cuba_lif`、`alif`、`raf` | 双状态递推。 |
| `ternary_if`、`ternary_lif` | 保留正、负两种放电方向。 |
| `half_threshold_if`、`non_spiking_if`、`non_spiking_lif` | 半阈值初态或连续电压读出。 |
| `klif` | 可训练增益 k。开启缩放复位时需保持 k 非零。 |
| `liaf` | 支持 `AnalogActivation::{Identity, Relu, Sigmoid, Tanh}`。 |

这些路径通过 `PortableFlex` 生成 GPU 内核，使用 F32 计算，支持一阶求导。F32 能精确表示的连续非负整数最大为 2²⁴，ILIF 的最大级数受此限制。自定义 Rust 激活回调无法直接编译为 GPU 表达式，可改用可移植表达式或另行注册 GPU 算子。

## 复现

```sh
cargo test --locked --test snn_flex_portable
cargo test --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --test spiking_cells_gpu -- --include-ignored --test-threads=1
```

第二条命令需要 Vulkan 设备，测试逐项对照 CPU 的输出、输入梯度、可训练参数梯度和更新结果。
