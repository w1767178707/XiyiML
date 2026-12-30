# GPU 训练中断与恢复

训练时在一次更新结束后保存。重新启动后，先按原来的结构、注册名称、共享关系、冻结设置和训练模式构建模型，再加载检查点。恢复会更新设备权重，返回的 `GpuTrainingState` 用于接下来的训练。

F32 `Accelerated` 的检查点记录设备模型的当前模式。若在验证阶段保存，加载前先调用 `net.eval()?`。若由 `AcceleratedAdam` 借用模型，则使用 `opt.eval()?`。加载成功后可直接调用 `net.train()?` 或 `opt.train()?` 恢复训练。参见[切换训练与评估](snn-gpu-graphs.md#切换训练与评估)。

启用层间 Dropout 的多层 RNN、GRU 和 LSTM 在 F32 评估绑定时也会保留随机流。旧版在评估模式下绑定的此类模型可能缺少该流，导致完整检查点的结构校验失败。

| 训练入口 | 保存与加载位置 | 自动保存的设备状态 |
| --- | --- | --- |
| `ModelRunner` 和 `ModelAdam` | `save_checkpoint` / `load_checkpoint`，带调度器用 `save_scheduled_checkpoint` / `load_scheduled_checkpoint` | CPU、GPU F32、GPU F64 的模型参数、已注册的随机流和归一化状态。Adam 系列另含步数、配置和矩状态 |
| [`GpuOptimizer` 模型](gpu-optimizers.md) | F32 的 `Accelerated` 或 F64 的 `ModelRunner` 使用 `opt.save_checkpoint` 和 `opt.load_checkpoint` | 模型权重、运行缓冲区、随机流、分组配置、逐参数计数与历史、训练进度及可选调度器 |
| [`GpuOptimizer` 显式张量列表](gpu-optimizers.md) | `opt.save_tensor_checkpoint` 和 `opt.load_tensor_checkpoint` | F32 或 F64 权重、优化器历史、分组配置、训练进度和可选调度器。调用方保持列表顺序，恢复后别名仍有效 |
| `GpuMomentum` | `save` 和 `load` | 仅动量、步数、配置和参数布局。权重及循环进度另存 |
| `Accelerated` 的 SGD 或混合精度 SGD | `net.save_checkpoint` 和 `net.load_checkpoint` | 模型参数、归一化缓冲区和随机流 |
| `AcceleratedAdam` | `opt.save_checkpoint` 和 `opt.load_checkpoint` | 上述状态及 Adam、AdamW 或 AMSGrad 的配置、步数、一阶矩、二阶矩和已启用的二阶矩历史最大值 |
| 独立的 `GpuAdam` | `opt.save_checkpoint` 和 `opt.load_checkpoint` | 按层编号保存的 MLP 参数及 Adam 系列状态 |
| [在线脉冲训练](snn-gpu-graphs.md)的 `GpuOttt` | `online.save_checkpoint` 和 `online.load_checkpoint` | 帧边界上的权重、随机流、膜电压、迹、锁定掩码和输入形状 |

请用与保存时相同的入口加载。Adam 的配置来自检查点，包括当前学习率。SGD 的学习率由每次调用传入，需要由训练循环管理。只导出推理权重可使用 `save_weights`。

## 跨设备共用的训练代码

[同一份训练代码](portable-training.md#学习率和断点续训)可以在 CPU、GPU F32、GPU F64 上分别保存和继续训练。每次加载要匹配原后端、精度和模型配置。归档没有记录自定义 Rust 模型的源码或所有前向逻辑。更换拓扑、层配置或设备请先显式迁移权重。F64 图恢复后若要读取 CPU 模型，请调用 `runner.sync_to_cpu()?`。

- `GpuTrainingState` 中的 `epoch`、`batch`、外部 `rng`、`scaler` 由调用者传入并在恢复后使用。`ema` 可绑定 F32 的 `Accelerated`、F64 的 `ModelRunner` 或显式 F64 张量列表。按批次保存时请另外保存采样位置和数据增强状态。
- `save_scheduled_checkpoint` 保存一个单组学习率调度器，使用保留键 `xiyiml/runner/schedule`。需要额外记录用户状态时可以使用 `save_checkpoint_with_extras`，通过 `SchedulerState::to_tensor` 把调度状态放在自定义键下，用 `load_checkpoint_with_extras`、`SchedulerState::from_tensor` 和 `LrScheduler::from_state` 取回。
- 调度器的学习率应与 Adam 当前学习率一致。带附加记录的文件用对应加载接口恢复，直接调用 `load_checkpoint` 会报错。详见[中断续训及损坏归档测试](../crates/xiyiml-gpu/tests/ann_parity.rs)和 [F64 结构检查](../crates/xiyiml-gpu/tests/checkpoint_layout64.rs)。

## F64 设备 EMA

在支持双精度着色器的设备上，`runner.ema_f64(decay)?` 以当前权重作为第一个样本，包含冻结参数。每次优化器成功更新后调用一次 `ema.update()?`。平均权重、衰减系数和运算都使用 F64，更新只提交一次 GPU 命令，无需把权重传回主机。默认复制最新的归一化运行统计量。要对浮点统计量也做平均，使用 `GpuEma::new_f64(&runner, decay, true)?`。整型批次计数始终直接复制。

```rust
use std::path::Path;
use xiyiml::{Result, Tensor};
use xiyiml_gpu::{GpuTrainingState, ModelRunner};

fn train(runner: &mut ModelRunner<'_>, x: &Tensor, y: &Tensor, path: &Path) -> Result<()> {
    let mut progress = if path.exists() {
        runner.load_checkpoint(path)?
    } else {
        GpuTrainingState {
            ema: Some(runner.ema_f64(0.999)?),
            ..Default::default()
        }
    };
    runner.train_mse_batch(x, y, 0.001)?;
    if let Some(ema) = &mut progress.ema {
        ema.update()?;
        let _prediction = ema.with_weights_f64(runner, |m| m.predict(x))?;
    }
    progress.batch += 1;
    runner.save_checkpoint(path, &progress)
}
```

- `with_weights_f64` 在求值结束或返回错误时恢复原权重及运行统计，不改变训练模式。`copy_to_f64` 则直接覆盖目标模型。显式张量列表使用 `copy_to_tensors_f64`。
- 要单独保存平均状态，使用 `ema.save(path)?`。模型和张量列表分别从 `GpuEma::load_f64(&runner, path)?` 和 `GpuEma::load_tensors_f64(&weights, path)?` 恢复。模型状态可与 CPU 的 `ModelAverager` 互读。仅导出推理权重可使用 `ema.save_weights(path)?`。
- `ModelAdam` 独占模型的可变借用，请先建立 EMA 再创建优化器。模型 EMA 跟踪普通 SGD、Adam 及[分组优化器](gpu-optimizers.md#f64-模型训练与恢复)更新。通过 `runner.hh_f64()` 直接访问可变 HH 层后，请调用 `ema.update_f64(&runner)?` 重新取回设备权重并更新平均值。整体恢复时请继续使用返回的 `GpuTrainingState.ema`，其中保存了衰减、样本计数和平均值。可参考 [F64 EMA 测试](../crates/xiyiml-gpu/tests/ema64.rs)。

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

## 混合精度与损失缩放

F16/BF16 训练需要保存 `GpuTrainingState.scaler`，恢复后重新选择相同的计算精度，并使用返回的缩放器与调度器。分组训练调用 `let (progress, schedule) = opt.load_checkpoint(&mut model, path)?;`，按 `progress.batch` 恢复数据位置。可参考[训练步和跳步处理](gpu-precision.md)。

### 原生 F16 的 SGD 示例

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

## 在本地检查紧凑 Adam 旧档

用 Python 3.10 及以上版本运行[只读检查工具](../tools/inspect_packed_checkpoint.py)。它只打开指定的 SafeTensors 文件，无需 GPU 或第三方包。输出不包含模型名称、图文本、附加张量名称或权重值。NFG 请直接使用 Rust 加载器。

```text
python tools/inspect_packed_checkpoint.py old.safetensors
python tools/inspect_packed_checkpoint.py old.safetensors --verify-values
python tools/inspect_packed_checkpoint.py old.safetensors --verify-values --compare migrated.safetensors
```

1. 查看 `source.restore`。默认用 `graph.resume_adam(path)?` 恢复。含用户张量时按原分组构建优化器，使用 `opt.load_checkpoint_with_extras(path)?`，保留返回的进度、调度器和附加张量。v1、v2、v3 分别对应 F32、BF16 和 F16 的 Adam 历史，v3 第二列保存均方根。`requires_shader_f16` 综合检查原生脉冲节点、F16 算术配置和优化器版本。即使是 v1 旧档，含 `NativeScan` 的图也需要 Vulkan `SHADER_F16`。
2. 若 `legacy_frame_hint` 为真且需要重现旧版逐帧 BatchNorm 冻结运行统计的行为，按 `replay_option` 改用 `graph.resume_adam_frame_v1(path)?` 或 `opt.load_checkpoint_with_extras_frame_v1(path)?`。该提示只识别历史格式特征，最终匹配由 Rust 校验。另存后 `replay_saved` 为真，普通恢复入口会沿用原行为。调用 `opt.finish_frame_replay()` 后从下一步更新运行统计。
3. 在下一步训练前另存到新路径，再执行第三条命令。比较逐项核对类型、形状和原始字节，排除可变化的图描述和逐帧重放标志。两者的模式提示单独报告。

默认只查布局和图特征。添加 `--verify-values` 后会按约 1 MiB 的块读取张量，检查权重和运行统计的有限性、Adam 超参数、初始历史是否为零、二阶矩是否非负以及 AMSGrad 最大值是否有效。还会检查随机数缓存、调度器记录和当前组学习率，并验证 GradScaler 和用户附加张量的校验和。配合 `--compare` 时两份文件都会检查。通过后 JSON 中的 `values_verified` 为真。

退出码 0 表示所选检查通过，1 表示比较发现记录差异，2 表示读取或校验失败。错误提示用 `source` 和 `target` 区分原始文件和迁移文件。没有参照文件时，数值检查无法识别仍符合数值约束的权重变化。模型结构、计数器的具体含义及调度策略的完整约束由 Rust 加载器确认。仅需迁移同名参数时可用 `graph.import_adam_weights(path)?` 并新建优化器，历史、运行统计、随机状态和进度均不会恢复。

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
