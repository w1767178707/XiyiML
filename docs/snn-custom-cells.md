# 跨调用续态、自定义替代梯度与模型装配

## 分块输入同一条序列

`SpikingLayer::sequence` 和 `SpikingLayer::rate` 默认在每次多步调用时从静息电位开始。对同一批流分块训练时，在组装模型前调用 `.streaming()?`。输入默认是 `[batch, time, ...]`。每一行在相邻调用间必须代表同一个样本，时间长度可以变化。单步模式仍自动续态。

```rust
use xiyiml::{
    Result, Tensor,
    nn::{Module, Sequential},
    snn::{Neuron, SpikingLayer, functional::{detach_net, reset_net}},
};

fn run() -> Result<()> {
    let cell = Neuron::integrate_and_fire(Default::default())?;
    let model = Sequential::new().add(SpikingLayer::sequence(cell).streaming()?);
    let a = Tensor::parameter(vec![0.6], [1, 1, 1])?;
    let b = Tensor::parameter(vec![0.6], [1, 1, 1])?;
    assert_eq!(model.forward(&a)?.data(), [0.]);
    let last = model.forward(&b)?;
    assert_eq!(last.data(), [1.]);
    last.sum()?.backward()?;
    assert!(a.grad().is_some());
    detach_net(&model)?;
    reset_net(&model);
    Ok(())
}
```

- 对完整序列做一次反传时，保留分块之间的计算图。分段反传时，在下一段开始前调用 `detach_net` 保留数值并截断梯度。处理新样本前调用 `reset_net`。
- `rate` 输出当前块的平均发放率。合并长度不同的块时按时间步数加权。切换时间布局会重置膜状态。
- `func::functional_call` 的参数替换调用独立计算，避免污染正在运行的流。需要交错多个流时使用 `snn::functional::extract_memories` 和 `to_functional_forward`。
- 续态要求细胞支持单步和时间状态。内置 `Neuron` 直接按序列推进。自定义 `SpikingCell` 可覆盖 `stream_sequence`，默认逐帧推进并使用 `TemporalMemory::memory_slots` 在出错时恢复该层。若后续层出错，已成功执行的层仍保留各自的结果。

## 将可训练替代函数接到标准神经元

实现 `SurrogateFunction::primitive_function` 提供可微原函数。默认前向仍是硬阈值，反向使用原函数的导数。以下示例故意采用线性原函数，便于核对梯度。

```rust
use xiyiml::{
    DType, Result, Tensor, func::FunctionalState, nn::Module,
    snn::{Neuron, SpikingLayer, SurrogateFunction},
};

#[derive(Debug)]
struct Slope(Tensor);

impl SurrogateFunction for Slope {
    fn primitive_function(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        x.mul(match state {
            Some(s) => s.get("slope")?,
            None => &self.0,
        })
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("slope".into(), self.0.clone())]
    }
}

fn run() -> Result<()> {
    let base = Neuron::parametric_lif(2., true, Default::default(), DType::F64)?;
    let slope = Slope(Tensor::parameter(vec![2.], [])?);
    let layer = SpikingLayer::sequence(base.with_surrogate(slope));
    let x = Tensor::parameter(vec![0.5, 3.], [1, 1, 2])?;
    layer.forward(&x)?.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [1., 1.]);
    Ok(())
}
```

`with_surrogate` 同样适用于 IF 和 LIF，沿用原始充电、重置和 `detach_reset` 配置。PLIF 保留参数 `w`，用户参数和缓冲区注册在 `surrogate.*` 下。重写 `spiking_function` 时输出必须保持输入形状和数据类型。自定义函数使用 CPU 张量计算图，内置枚举仍可走融合路径。

## 将自定义细胞注入预置模型

```rust
use xiyiml::{
    Result, nn::Sequential, random::Rng,
    snn::{Neuron, SpikingLayer, models::{Benchmark, VotingNetConfig}},
};

fn build(rng: &mut Rng) -> Result<Sequential> {
    let config = VotingNetConfig::new(Benchmark::Mnist, 8);
    config.build_with_neurons(rng, |_path, neuron| {
        let cell = Neuron::lif(2.5, false, neuron.config())?;
        SpikingLayer::sequence(cell).streaming()
    })
}
```

工厂获得完整注册路径和该位置原有的神经元，包含注意力层的独立阈值。直接返回 `Ok(SpikingLayer::sequence(my_cell))` 即可使用自己的 `SpikingCell`，也可对原有神经元调用 `with_surrogate`。工厂在预置初始化完成之后逐层调用，每次返回同一种 Rust 模块类型，模块须保持批优先序列的形状。

支持 VotingNet、VGG、ResNet、Spikformer、MS-ResNet、MASNN、SpikeDrivenTransformer、QkFormer 和 MaxFormer。OTTT、SNAS 和 SpikeDHS 含独立的在线或搜索逻辑，仍使用各自的构造入口。以上工厂及续态示例面向 CPU，任意 Rust 回调没有自动翻译为 GPU 着色器的保证。

本地运行 `cargo test --test snn_custom_cells` 验证分块反传、截断、参数覆盖与嵌套模型注册。
