# 紧凑卷积、池化、插值、填充、广播和归一化

已有 F32 模型可以直接交给 `gpu.accelerate16(&model, dtype)`。多输入输出模型使用 `gpu.accelerate_graph16(&graph, dtype)`。这两个入口根据图节点自动选择实现，`dtype` 可以是 `DType::F16` 或 `DType::BF16`。

| 模型 | 支持范围 |
| --- | --- |
| 卷积与转置卷积 | 一至三维，支持无批次输入、分组、逐通道卷积、步幅、零填充及显式的反射、复制、循环填充、膨胀、转置卷积输出填充、可选偏置和绑定器已合并的 ReLU |
| LayerNorm 与 RMSNorm | 归一化一个或多个连续的末尾维度。LayerNorm 可关闭偏置或全部仿射参数 |
| GroupNorm | 按样本和组归一化，仿射参数按通道共享 |
| InstanceNorm | 一至三维，可带或不带批次维度，可跟踪运行统计 |
| BatchNorm | 一至三维，支持固定动量、累计平均、关闭仿射参数及关闭运行统计 |
| 池化 | 一至三维最大、平均、自适应最大与平均、Lp 池化。按层配置支持步幅、填充、最大池化膨胀、向上取整、除数覆盖和保留部分自适应轴 |
| 分数最大池化 | 二维和三维，允许指定输出尺寸或比例，支持固定采样值及可恢复的设备端随机流 |
| 插值 | 最近邻、精确最近邻、线性、双线性、双三次、三线性、Area、InterArea 和 Lanczos，沿用 F32 的各模式维数与抗锯齿规则 |
| 填充 | 常量、反射、复制、循环与负值裁剪，支持独立图节点、空间填充层和配置式卷积 |
| 广播 | 最多八轴。四则运算、最小值、最大值、atan2、logaddexp、logaddexp2、hypot、expand 以及激活门控乘法和可选残差 |

## 示例

输入形状为 `[N, 3, H, W]`，目标形状为 `[N, 8, H, W]`。下面的模型对四组通道分别归一化，目标和损失使用 F32。

```rust
use xiyiml::{
    DType, Result, Tensor,
    amp::{GradScaler, GradScalerConfig, StepOutcome},
    nn::{Conv2d, Conv2dConfig, GroupNorm, Module, Relu, Sequential},
    random::Rng,
};
use xiyiml_gpu::{Gpu, Target};

fn train(gpu: &Gpu, x: &Tensor, y: &Tensor) -> Result<()> {
    let conv = Conv2d::new(
        Conv2dConfig {
            in_channels: 3,
            out_channels: 8,
            kernel_size: [3, 3],
            padding: [1, 1],
            ..Default::default()
        },
        &mut Rng::new(42),
    )?;
    let model = Sequential::new()
        .add(conv)
        .add(GroupNorm::new(4, 8, 1e-5)?)
        .add(Relu);
    model.to_dtype(DType::F32)?;
    let dtype = DType::BF16;
    let mut net = gpu.accelerate16(&model, dtype)?;
    let input = gpu.upload16(&x.to_dtype(dtype)?)?;
    let target = gpu.upload(&y.to_dtype(DType::F32)?)?;
    let mut scaler = GradScaler::new(GradScalerConfig::default())?;
    for _ in 0..10 {
        let (_, status) = net.step(&input, Target::Mse(&target), 0.01, &mut scaler)?;
        if status == StepOutcome::SkippedNonFinite {
            continue;
        }
        // 如使用调度器，在更新成功后推进。
    }
    net.sync_to_cpu()
}
```

## 广播与池化

同一设备上同精度的紧凑张量可直接调用 `x.add(&bias)?`、`x.mul(&scale)?`、`x.broadcast_to(&shape)?`。例如 `[B, C, H, W]` 的特征可加上 `[1, C, 1, 1]` 的偏置。使用 `ForwardGraph` 构建模型时，反向按原输入形状收集被广播的各项贡献，累加后写回 16 位。多轴广播不生成展开后的完整梯度。

可直接调用 `x.pool_nd(&pool)?` 或 `x.adaptive_pool_nd(&adaptive)?`，也可将现有池化模块放入模型。平均池化反向无需窗口缓存。最大池化反向为每个窗口记录一个 U32 索引，Lp 池化反向为每个窗口暂存一个 F32 幂和。

`FractionalMaxPool2d` 与 `FractionalMaxPool3d` 在模型中自动使用设备端随机流。训练和评估都会推进随机流，同一层被重复调用时依次取样，各调用保存自己的窗口索引。一次训练步跳过非有限更新时会保留原来的随机流。`net.sync_to_cpu()` 可把最新位置同步给原层，紧凑 Adam 断点也会保存该位置。

需要固定窗口时，可直接调用 `let pass = x.fractional_max_pool2d(&pool, &samples)?;`。CPU 张量 `samples` 使用 F32、形状 `[N, C, 2]`，每个通道依次提供宽、高方向的采样值，取值范围为 `[0, 1)`。三维接口 `fractional_max_pool3d` 使用 `[N, C, 3]`，依次对应深度、高度和宽度。结果位于 `pass.output`，`pass.backward(&dy)?` 直接复用 GPU 上的整数索引，`pass.indices()?` 可单独下载平面内的 I64 索引。窗口计算沿用 GPU F32 规则，临界位置可能与 CPU 半精度直接计算的区间不同。

## 插值和填充

`Upsample`、`InterpolationOptions`、`ForwardGraph::interpolate` 和 `ForwardGraph::interpolate_antialias` 均可自动绑定。直接使用紧凑张量时，以下操作对 NCHW 输入进行抗锯齿缩放并求一阶梯度，`dy` 的形状应与 `y` 一致。

```rust
use xiyiml::nn::InterpolationMode::Bilinear;
let y = x.interpolate_antialias([32, 48], Bilinear, false)?;
let dx = x.interpolate_antialias_vjp([32, 48], Bilinear, false, &dy)?;
```

首次使用对应尺寸与坐标映射时会上传各轴的 F32 系数表。反向使用按输入位置整理的系数，直接读取紧凑上游梯度。Area 复用自适应平均池化。

填充顺序从最后一维开始。比如 `x.pad(&[1, 2, -1, 0], PaddingMode::Reflect)?` 先指定左右各填充 1、2 列，再指定顶部裁掉一行。反向用 `x.pad_vjp(&[1, 2, -1, 0], PaddingMode::Reflect, &dy)?` 累加边缘位置的重复贡献。一次内核最多处理三个变化轴，更多轴分轮执行，中间张量仍保留 16 位存储。

## 跟踪运行统计

紧凑模型继承绑定时的归一化模式。验证时调用 `net.eval()`，继续训练调用 `net.train()`。Adam 借用模型时改用 `opt.set_training(false)` 和 `opt.set_training(true)`。未启用运行统计的层始终从当前输入计算均值和方差。

运行均值和无偏方差保留在设备端的 F32 通道缓冲区，BatchNorm 的批次计数器按整数无损保存。`net.running_bytes()` 返回这些缓冲区的总字节数。训练模式下，独立的 `forward`、`vjp` 各更新一次运行统计。SGD 和 Adam 的训练步使用临时统计副本，只有参数更新成功才提交。使用 `sync_to_cpu()` 同步权重与统计，或通过紧凑 Adam 断点直接持久化，恢复时保持相同的模式和模型结构。

## 存储和求导

- 输入、参数、输出及对应的一阶梯度都是紧凑的 16 位设备张量。内核在寄存器中解码元素，使用 F32 做乘加和归约。卷积不构造完整的 F32 输入或展开窗口矩阵。
- 归一化的缩放参数需要梯度时，每个归一化行会额外保存两个 F32 标量，供仿射参数反传使用。冻结缩放参数后省去这部分缓存。奇数宽度的相邻行可共用一个存储字。
- `net.vjp` 返回输入梯度与按 `net.parameter_ids()` 排列的参数梯度。训练步会跳过不需要的输入和冻结参数梯度。紧凑权重的小更新可能被舍入，选择策略见[混合精度训练](gpu-precision.md)。
- 插值、填充和分数池化均直接读取紧凑输入与梯度。需要多卡同步统计时可使用 `GpuTensor::sync_batch_norm`。
- [设备实测用例](../crates/xiyiml-gpu/tests/packed_ops.rs)使用两种精度分别检查前向、输入梯度、参数梯度、冻结参数及传输量。[空间变换测试](../crates/xiyiml-gpu/tests/packed_transforms.rs)还检查固定窗口、共享随机流、非有限更新回滚和恢复后继续训练。

```sh
cargo test --manifest-path crates/xiyiml-gpu/Cargo.toml --locked --test packed_ops --test packed_transforms -- --include-ignored --test-threads=1
```
