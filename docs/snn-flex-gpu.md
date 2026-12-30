# 用一份表达式定义 CPU 和 GPU 自定义脉冲神经元

`FlexSn::portable` 在构造时运行一次表达式闭包。CPU 按张量运算建立自动求导图，`gpu.accelerate(&cell)` 从同一份表达式生成 Vulkan 前向与反向内核。把它放进 `Sequential`、`ForwardGraph` 或 `SpikingLayer::rate` 时也不需要单独注册。

已有使用 `Tensor` 方法编写的逐点函数时，可用 [`flex_callback!` 或 `FlexSn::callback`](snn-flex-callback.md) 复用函数体。

## 双状态自适应脉冲神经元

```rust
use xiyiml::{DType, Result, Tensor, nn::Module, snn::{Surrogate, flex::FlexSn}};
use xiyiml_gpu::Gpu;

fn main() -> Result<()> {
    let decay = Tensor::full(&[], 0.5, DType::F32)?;
    decay.set_requires_grad(true)?;
    let threshold = Tensor::full(&[], 0.75, DType::F32)?;
    let cell = FlexSn::portable(
        [0., 0.],
        [("decay", decay), ("threshold", threshold)],
        |x, [v, a], [decay, threshold]| {
            let drive = v * decay + x;
            let spike = (drive - (threshold + a)).spike(Surrogate::Sigmoid { alpha: 4. });
            (spike, [drive - spike, a * 0.5 + spike * 0.25])
        },
    )?;

    let x = Tensor::full(&[2, 8, 3], 0.375, DType::F32)?;
    let reference = cell.forward(&x)?;
    let gpu = Gpu::new()?;
    let mut model = gpu.accelerate(&cell)?;
    let gx = gpu.upload(&x)?;
    let y = model.forward(&gx)?;
    assert_eq!(y.shape(), reference.shape());

    // 对输出均值求导。真实训练可改用自己的损失梯度。
    let seed = Tensor::full(&reference.shape(), 1. / reference.numel() as f64, DType::F32)?;
    let dy = gpu.upload(&seed)?;
    let vjp = model.vjp(&[&gx], &[&dy])?;
    assert_eq!(vjp.parameters.len(), 1);
    model.step_gradients(&[&gx], &[&dy], 0.01)?;
    model.sync_to_cpu()?;
    Ok(())
}
```

- `[v, a]` 是上一步的两个状态，闭包返回当前输出和下一步的全部状态。标量初值会扩展为单帧形状。
- 张量按声明顺序进入闭包，需要梯度的叶张量是参数，其余是持久缓冲区。标量与连续尾维参数直接索引。GPU 还支持在单帧的末八维按轴广播。例如单帧为 `[B, C, H, W]` 时，可以给每个通道一个 `[C, 1, 1]` 的增益，或给每个空间位置一个 `[1, H, W]` 的偏移。反向按广播轴归约，参数形状保持不变。
- 支持表达式间的加减乘除、标量平移与缩放、负号、`square`、`relu`、`tanh`、`sigmoid`、`exp`、`detach` 和 `spike(Surrogate)`。只想在重置分支截断替代梯度时，可返回 `(spike, [drive - spike.detach(), ...])`。
- 多输入或多输出用 `FlexSn::portable_core([0.], [], |[x, y], [v], []| { let h = x + y * v; ([h, x - y], [h]) })`。输入和输出通道数大于一时增加通道维，默认布局为 `[B, T, ..., channels]`，时间末维模式为 `[B, ..., channels, T]`。
- 同一 GPU 绑定支持不同批量与时间长度。每个并行线程处理一条轨迹。反向在设备上重算时间序列，只将跨步状态写入临时缓冲区，参数梯度先沿时间累加再跨样本归约。显存规划需计入 `T × 每帧元素数 × 状态数 × 4` 字节的状态缓存以及参数梯度临时存储。

## 在标量参考实现、CPU 张量和 GPU 之间复用 Rust 函数

让逐点计算接受 `FlexValue`，同一个函数就可以先用普通 `f64` 验证单个神经元，再在 `portable` 内构建可训练的表达式。数值模式的 `spike_with` 只计算硬发放值，原函数用于可训练模式的反向传播。

```rust
use xiyiml::{Result, snn::flex::{FlexSn, FlexValue}};
use xiyiml_gpu::Gpu;

fn adaptive<V: FlexValue>(x: V, v: V) -> (V, [V; 1]) {
    let drive = x + v * 0.5;
    let gate = drive.where_positive(drive, drive * 0.125);
    let spike = (gate - 1.).spike_with(|z| z.atan() / std::f64::consts::PI + 0.5);
    (spike, [gate - spike.detach()])
}

fn main() -> Result<()> {
    let (spike, [v]) = adaptive(0.75, 0.5);
    assert_eq!((spike, v), (1., 0.));
    let cell = FlexSn::portable([0.], [], |x, [v], []| adaptive(x, v))?;
    let gpu = Gpu::new()?;
    let _model = gpu.accelerate(&cell)?;
    Ok(())
}
```

还可使用 `abs`、`ln`、`sqrt`、`atan`、`sin`、`cos`、`softplus`、`clamp`、`minimum` 和 `maximum`。标量除数要求有限且非零。极值相等时梯度平均分配，`clamp` 两个端点保留梯度。`mask.where_positive(a, b)` 在掩码大于零时选择 `a`，其余位置选择 `b`，梯度只流向选中的值。两个分支均会计算，涉及对数和平方根时需要保证各自输入满足定义域。

## 自定义替代梯度

表达式的 `spike_with` 接收一个同形状的可微原函数。硬发放仍按输入大于等于零判定。反向通过原函数传播，闭包里使用的可训练张量也能得到梯度。例如在上面的表达式里可以将发放一行改成

```rust
let spike = (drive - (threshold + a)).spike_with(|z| (z * 1.75).tanh() * 0.5 + 0.5);
```

`z`、`drive` 和原函数的结果都是表达式。需要调节斜率时，在静态张量列表中注册可训练的标量并将它用于乘法。普通 Rust 的 `SurrogateFunction` 可用于 [CPU 神经元](snn-custom-cells.md)。

## 适用范围

GPU 支持 F32 和 [F64 双精度整图与轨迹求导](snn-f64.md)，一阶反向可跨越本次调用的所有时间步。普通序列推理和训练每次都从声明的初值开始。CPU 提供显式的时间优先接口 `multi_step_with_state` 和 `multi_step_trace`，以及 `SpikingLayer::sequence(cell).streaming()?`。GPU 支持逐帧的 `StepMode::Single`。F32 跨调用推理用 `model.spike_stream()?`，跨调用训练用 [`model.spike_tape()?`](snn-spike-tape.md)，两个会话都按调用点保存全部状态。整段训练可用[预算分块](snn-network-memory.md)。

## 方向导数

F32 设备图使用 `GraphDirection` 指定输入与参数方向。`model.forward_jvp` 同时返回输出和雅可比矩阵向量积，`model.hessian_vector_product` 支持输出和固定种子的内积，`model.mse_hessian_vector_product` 包含均方误差自身的曲率。[跨调用 HVP](snn-spike-tape.md) 还可为轨迹和末态提供系数。硬发放使用替代梯度及其导数，`detach` 截断该路径。方向导数内核首次使用时才编译，不显式构造完整矩阵。

## 回调边界

`FlexSn::new` 和 `from_core` 仍接受普通 Rust 张量函数。运行期按数值分支、跨通道矩阵运算以及任意用户 Rust 代码无法由标量表达式编译。可将整层矩阵计算移到前后的 `Linear` 等模块，或通过 `ForwardGraph` 和 `GpuRegistry` 描述不同的设备实现。

## 回归测试

```powershell
cargo test --test snn_flex_portable
cargo test --manifest-path crates/xiyiml-gpu/Cargo.toml --test flex_gpu --test flex_callback --test flex_higher -- --ignored
```

GPU 测试要求可用的 Vulkan 计算设备，覆盖三种时间布局、多状态、参数梯度、SGD 更新、动态长度和多个静态张量的设备打包。
