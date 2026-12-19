# GPU 训练中断与恢复

训练时在一次更新结束后保存。重新启动后，先按原来的结构、注册名称、共享关系、冻结设置和训练模式构建模型，再加载检查点。恢复会就地更新设备权重，返回的 `GpuTrainingState` 用于接下来的训练。

| 训练入口 | 保存与加载位置 | 自动保存的设备状态 |
| --- | --- | --- |
| `Accelerated` 的 SGD 或混合精度 SGD | `net.save_checkpoint` 和 `net.load_checkpoint` | 模型参数、归一化缓冲区和随机流 |
| `AcceleratedAdam` | `opt.save_checkpoint` 和 `opt.load_checkpoint` | 上述状态及 Adam、AdamW 或 AMSGrad 的配置、步数、一阶矩、二阶矩和已启用的二阶矩历史最大值 |
| 独立的 `GpuAdam` | `opt.save_checkpoint` 和 `opt.load_checkpoint` | 按层编号保存的 MLP 参数及 Adam 系列状态 |
| [在线脉冲训练](snn-gpu-graphs.md)的 `GpuOttt` | `online.save_checkpoint` 和 `online.load_checkpoint` | 帧边界上的权重、随机流、膜电压、迹、锁定掩码和输入形状 |

请用与保存时相同的入口加载。Adam 的配置来自检查点，包括当前学习率。SGD 的学习率由每次调用传入，需要由训练循环管理。只导出推理权重可使用 `save_weights`。

## 保存并续训 Adam

下面的例子用同一批数据演示重建模型和继续更新。实际训练时从 `state.epoch`、`state.batch` 指定的位置读取下一批。

```rust
use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module},
    optim::AdamConfig,
    random::Rng,
};
use xiyiml_gpu::{Gpu, GpuTrainingState, Target};

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = gpu.upload(&Tensor::from_f32_values(
        vec![1., 2., 3., 4.], vec![2, 2],
    )?)?;
    let labels = [0, 1];
    let path = "train.safetensors";
    {
        let layer = Linear::new(2, 2, true, &mut Rng::new(10))?;
        layer.to_dtype(DType::F32)?;
        let mut net = gpu.accelerate(&layer)?;
        let mut state = GpuTrainingState {
            rng: Some(Rng::new(37)),
            ema: Some(net.ema(0.99)?),
            ..Default::default()
        };
        let mut opt = net.adam(AdamConfig {
            decoupled_weight_decay: true,
            weight_decay: 0.01,
            ..Default::default()
        })?;
        opt.step(&x, Target::Classes(&labels))?;
        state.ema.as_mut().unwrap().update()?;
        state.batch += 1;
        opt.save_checkpoint(path, &state)?;
    }

    let layer = Linear::new(2, 2, true, &mut Rng::new(99))?;
    layer.to_dtype(DType::F32)?;
    let mut net = gpu.accelerate(&layer)?;
    let mut opt = net.adam(Default::default())?;
    let mut state = opt.load_checkpoint(path)?;
    assert_eq!((opt.steps(), state.batch), (1, 1));
    opt.step(&x, Target::Classes(&labels))?;
    if let Some(ema) = &mut state.ema {
        ema.update()?;
    }
    state.batch += 1;
    opt.save_checkpoint(path, &state)?;
    Ok(())
}
```

## 混合精度 SGD

在支持 F16 的设备上，将正在使用的 `GradScaler` 放进 `state.scaler`。每次恢复都使用返回的缩放器。它会保留当前缩放倍数、增长计数和配置。发生非有限梯度时，前向随机流和归一化统计量可能已推进，EMA 应仅在参数实际更新后推进。

```rust
use xiyiml::{Result, amp::{GradScaler, StepOutcome}};
use xiyiml_gpu::{Accelerated, GpuTensor, GpuTrainingState, Target};

fn train(net: &mut Accelerated<'_>, x: &GpuTensor, y: &GpuTensor, resume: bool) -> Result<()> {
    let path = "amp.nfg";
    let mut state = if resume {
        net.load_checkpoint(path)?
    } else {
        GpuTrainingState {
            scaler: Some(GradScaler::default()),
            ema: Some(net.ema(0.99)?),
            ..Default::default()
        }
    };
    let scaler = state.scaler.as_mut().ok_or_else(||
        xiyiml::Error::InvalidArgument("checkpoint needs a GradScaler".into())
    )?;
    let (_, outcome) = net.mixed_precision_step(x, Target::Mse(y), 0.01, scaler)?;
    if outcome == StepOutcome::Applied {
        if let Some(ema) = &mut state.ema {
            ema.update()?;
        }
    }
    state.batch += 1;
    net.save_checkpoint(path, &state)
}
```

## 连同样本排列和循环隐状态一起保存

`Accelerated`、`AcceleratedAdam` 和 `GpuAdam` 支持 `save_checkpoint_with_extras` 和 `load_checkpoint_with_extras`。额外状态由调用方提供，可以是显式传递的隐状态、本轮样本索引或用户训练器的数值状态。命名空间与模型和优化器分开。键应非空且唯一，可用斜线分组。读取结果按名称排序，请按名称取值。

```rust
use xiyiml::{Result, Tensor};
use xiyiml_gpu::{Accelerated, GpuTensor, GpuTrainingState};

fn save(
    net: &Accelerated<'_>, state: &GpuTrainingState,
    hidden: &GpuTensor, permutation: &Tensor,
) -> Result<()> {
    net.save_checkpoint_with_extras("loop.safetensors", state, &[
        ("rnn/hidden".into(), hidden.to_cpu()?),
        ("data/order".into(), permutation.clone()),
    ])
}

fn restore(net: &mut Accelerated<'_>) -> Result<(GpuTrainingState, GpuTensor, Vec<i64>)> {
    let (state, entries) = net.load_checkpoint_with_extras("loop.safetensors")?;
    let mut extra = entries.into_iter().collect::<std::collections::BTreeMap<_, _>>();
    let mut take = |key: &str| extra.remove(key).ok_or_else(||
        xiyiml::Error::InvalidArgument(format!("missing {key}"))
    );
    let hidden = net.gpu().upload(&take("rnn/hidden")?)?;
    let order = take("data/order")?.data_i64()?;
    Ok((state, hidden, order))
}
```

额外张量在 CPU 上读写。保存前显式下载设备隐状态，恢复后再上传。加载时库先校验附加记录的数量和校验和，覆盖名称、类型、形状与内容。检查点不包含用户训练器的类型定义，调用方仍需核对自己的状态约定。校验和用于发现意外损坏，不能证明文件来源。

没有附加记录时仍写入原格式，`load_checkpoint_with_extras` 也能读旧文件并返回空列表。旧入口 `load_checkpoint` 遇到含附加状态的文件会在改写模型前报错，防止不小心遗漏续训所需数据。

## 保存边界与限制

- `GpuTrainingState::default()` 不附带外部状态。按需提供一个 CPU `Rng`、`GradScaler` 和与当前设备模型绑定的 `GpuEma`。独立 `GpuAdam` 没有 `Accelerated` 绑定，因此不接受 EMA。EMA 的更新次数、衰减、缓冲区策略和平均值均独立恢复。无需将 EMA 权重复制到训练模型。
- 设备端自动保存 Dropout 系列、RReLU 和分数最大池化的随机流。复用同一层时只存一份流。CPU `Rng` 还保留已缓存的正态样本。`epoch`、`batch` 由调用方设置。若按轮次打乱数据，请同时保留当前样本排列，或用可复现的方法重建它。数据集、调度器、外部 SNN 隐状态、用户自定义算子的私有状态和未提交的梯度不会自动保存。
- 保存会等待设备读回，加载需要暂存待写入的 GPU 缓冲区。不要在命令捕获、临时 EMA 权重评估或未完成的梯度更新中保存或恢复。CPU 源模型保持原样。如需用 CPU 模型继续处理，请另行调用 `sync_to_cpu()`。
- 文件复用 XiyiML 的[命名张量读写](../src/checkpoint.rs)，默认使用 SafeTensors，`.nfg` 或 `.nfrg` 使用 NFG。写入先创建临时文件再替换目标。GPU 训练记录带有专用字段，需要用相应 GPU 接口读取。检查点不包含模型定义，也无法检查所有无参数算子和自定义前向逻辑是否一致。
- 加载会校验版本、记录集合、共享关系、冻结标记、形状、类型和数值等，成功后才提交对现有模型的写入。格式错误时已有设备状态可继续使用。跨 GPU 型号、驱动或不同计算路径的浮点结果可能存在差异。

## 本地复核

在具备硬件 Vulkan 计算能力的机器上运行 [续训测试](../crates/xiyiml-gpu/tests/resume.rs)。其中混合精度用例要求设备支持 `SHADER_F16`。

```text
cargo test --manifest-path crates/xiyiml-gpu/Cargo.toml --test resume -- --ignored --nocapture --test-threads=1
```
