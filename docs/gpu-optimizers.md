# GPU 分组优化器

`GpuOptimizer` 直接接受 `xiyiml::optim` 的配置。每一组可单独指定学习率、权重衰减，或通过调度器逐步调整动量及 Adam 的 beta1。模型或张量的权重和历史均驻留设备，更新写回同一块参数存储。需要在已有前向结果上继续反传时，先完成反传，再更新权重。

| CPU 配置 | 支持的更新 | 两种精度 |
| --- | --- | --- |
| `SgdConfig` | SGD、动量、dampening、Nesterov | F32 / F64 |
| `AdamConfig` | Adam、AdamW、AMSGrad | F32 / F64 |
| `RmspropConfig` | RMSprop、中心化和动量 | F32 / F64 |
| `AdagradConfig` | Adagrad、初始累加值、学习率衰减 | F32 / F64 |
| `AdadeltaConfig` | Adadelta | F32 / F64 |
| `AdamaxConfig` | Adamax | F32 / F64 |

## 按模型参数名称分组

F32 的 `Accelerated` 提供模型接口。下面假定 `model` 已全部绑定在 GPU 上，输出是一个标量损失。权重和偏置分别使用不同学习率，偏置不做权重衰减。所有分组必须非空，共享参数的别名必须分到同一组。冻结参数会跳过。

```rust
use xiyiml::{Result, optim::AdamConfig, scheduler::LrScheduler};
use xiyiml_gpu::{Accelerated, GpuTensor, GpuTrainingState};
use std::path::Path;

fn train(model: &mut Accelerated<'_>, inputs: &[&GpuTensor], path: &Path) -> Result<()> {
    let mut opt = model.optimizer_by_name(
        &[(0.001, 0.01), (0.002, 0.)],
        |name, _| usize::from(name.ends_with("bias")),
        AdamConfig { decoupled_weight_decay: true, ..Default::default() },
    )?;
    let (mut progress, mut schedule) = if path.exists() {
        let (progress, schedule) = opt.load_checkpoint(model, path)?;
        let schedule = schedule.ok_or_else(|| {
            xiyiml::Error::InvalidArgument("missing training schedule".into())
        })?;
        (progress, schedule)
    } else {
        (GpuTrainingState::default(), LrScheduler::step_lr(&opt, 100, 0.5)?)
    };
    let _loss = model.optimize_objective(&mut opt, inputs)?;
    schedule.advance(&mut opt, None)?;
    progress.batch += 1;
    opt.save_checkpoint(model, path, &progress, Some(&schedule))
}
```

- 一个组直接用 `model.optimizer(RmspropConfig::default())?`。优化器只绑定创建时的设备参数与冻结状态，重建模型后请重新绑定。
- 自定义目标用 `model.optimize_with_loss(&mut opt, inputs, |outputs| ...)`。闭包返回一个浮点标量和每个输出的梯度，共享本次前向产生的随机掩码。已有 `GraphGradients` 时，用 `model.apply_optimizer_gradients(&mut opt, &gradients.parameters)?`。梯度的排列始终与 `model.parameter_ids()` 一致。加法或恒等映射的梯度可能与其他槽或外部种子共享存储。手动裁剪时使用返回新张量的表达式，避免通过共享句柄直接修改这些值。
- `save_checkpoint` 将模型和运行缓冲区、随机流、各组配置、每个参数的历史与计数、外部训练状态及可选调度器合并保存。恢复时先按原来的结构、算法、分组与精度重新绑定。调用者管理批次位置、数据随机数、EMA 和损失缩放器，并在加载后使用返回的新状态。

## F64 模型训练与恢复

为 `ModelRunner` 绑定 F64 设备图后，可按模型参数名称分组。下例使用已经准备好的常驻分类或 MSE 批次。重启时应先重建相同网络、训练模式、冻结标志和分组，再从同一文件恢复。

```rust
use std::path::Path;
use xiyiml::{Error, Result, optim::RmspropConfig, scheduler::LrScheduler};
use xiyiml_gpu::{GpuTrainingState, ModelRunner, PreparedBatch};

fn train_f64(
    runner: &mut ModelRunner<'_>,
    batch: &PreparedBatch,
    path: &Path,
) -> Result<f64> {
    let mut opt = runner.optimizer_by_name_f64(
        &[(0.001, 0.01), (0.002, 0.)],
        |name, _| usize::from(name.ends_with("bias")),
        RmspropConfig::default(),
    )?;
    let (mut progress, mut lr) = if path.exists() {
        let (progress, lr) = opt.load_checkpoint(runner, path)?;
        let lr = lr.ok_or_else(|| Error::InvalidArgument("missing schedule".into()))?;
        (progress, lr)
    } else {
        let state = GpuTrainingState {
            ema: Some(runner.ema_f64(0.999)?),
            ..Default::default()
        };
        (state, LrScheduler::step_lr(&opt, 100, 0.5)?)
    };
    let loss = runner.optimize_prepared_f64(&mut opt, batch)?;
    if let Some(ema) = &mut progress.ema {
        ema.update()?;
    }
    lr.advance(&mut opt, None)?;
    progress.batch += 1;
    opt.save_checkpoint(runner, path, &progress, Some(&lr))?;
    Ok(loss)
}
```

- 只用一个组时调用 `runner.optimizer_f64(config)?`。多个输入、多个输出或自定义损失可用 `runner.optimize_with_loss_f64(&mut opt, &inputs, objective)?`，回调返回一个 F64 设备标量和每个输出的梯度。
- 已用 `runner.vjp_resident_f64(&inputs, &seeds)?` 得到设备梯度时，可用 `runner.apply_optimizer_gradients_f64(&mut opt, &grads.parameters)?` 检查绑定后异步提交。该入口不读回损失或有限性标志，也不检查候选数值。
- `optimize_prepared_f64` 和 `optimize_with_loss_f64` 每次成功更新只读回 8 字节损失和 4 字节有效性标志。若发现非有限损失、梯度、候选权重或历史，更新会失败，参数、优化器历史、计数保持原值，图中的随机流和运行统计也会回滚。只在成功后推进调度器和批次。
- `save_checkpoint` 会从设备读取模型权重、运行缓冲区、已注册随机流、优化器历史和分组配置，以及传入的训练进度和可选调度器。无需先调用 `sync_to_cpu`。`progress.ema` 中的 F64 设备 EMA 会一起保存。需要继续训练时，使用恢复返回的进度、EMA 和调度器。
- 恢复时，优化器会重新绑定更新后的设备权重。同一模型此前创建的其他优化器、或在切换到普通 SGD/Adam 更新前创建的分组优化器，可能仍引用旧的设备存储。模型入口会拒绝过期绑定，请重新创建并加载所需的优化器。

## 混合精度与分组更新

F32 模型可通过 `mixed_optimize` 或 `mixed_optimize_with_loss` 使用 F16、BF16 自动混合精度。闭包应返回未缩放的输出梯度。梯度本身有限时，平方累加仍可能超出 F32 范围。框架在提交前检查损失、还原后的梯度、参数和候选优化器历史，所有组共用一次 4 字节状态读取。任一项非有限时返回 `StepOutcome::SkippedNonFinite`，保留所有组的权重、历史及步数，已启用的损失缩放器会调低缩放因子。前向计算产生的随机流及运行统计仍会推进。

```rust
use xiyiml::{DType, amp::StepOutcome, scheduler::Scheduler};
use xiyiml_gpu::Target;

let (_, outcome) = model.mixed_optimize(
    &mut opt, DType::BF16, &input, Target::Mse(&target), &mut scaler,
)?;
if outcome == StepOutcome::Applied {
    schedule.advance(&mut opt, None)?;
}
```

## 直接优化设备张量

F32 和 F64 均支持 `GpuOptimizer::new(&weights, cfg)` 和 `GpuOptimizer::with_groups(&weights, &groups, cfg)`。F64 设备需要支持双精度着色器。张量必须是同一设备上相互独立、可写的浮点参数。组索引指向 `weights`，每个参数必须恰好出现一次，显式分组会覆盖配置的默认学习率与衰减值。

```rust
use xiyiml::{Result, optim::{AdagradConfig, ParameterGroupState}};
use xiyiml_gpu::{GpuOptimizer, GpuTensor64};

fn step(w: GpuTensor64, b: GpuTensor64, dw: GpuTensor64) -> Result<()> {
    let groups = [
        ParameterGroupState { parameter_indices: vec![0], learning_rate: 0.01, weight_decay: 0.001 },
        ParameterGroupState { parameter_indices: vec![1], learning_rate: 0.02, weight_decay: 0. },
    ];
    let mut opt = GpuOptimizer::with_groups(&[w, b], &groups, AdagradConfig::default())?;
    // This batch has no gradient for b.
    opt.step_checked(&[Some(dw), None])?;
    assert_eq!(opt.parameter_steps(), &[1, 0]);
    Ok(())
}
```

训练循环需复用同一优化器。缺失的梯度会跳过该参数的计数、衰减和历史。所有梯度都缺失时返回错误。`step` 异步提交，`step_checked` 在提交候选权重前取回一个 4 字节状态标记。遇到非有限值时，所有组都保留原权重和历史。检查范围限优化器本次提交，先前完成的前向计算及随机流不会回滚。

显式 F64 张量列表可用 `progress.ema = Some(GpuEma::from_tensors_f64(&weights, 0.999)?)` 创建平均值。只在参数更新成功后调用 `ema.update()?`。平均值绑定原设备存储，替换张量对象后需要重新绑定。详见[设备 EMA 的使用与恢复](gpu-resume.md#f64-设备-ema)。

显式张量列表的 F32、F64 入口相同。用 `opt.save_tensor_checkpoint(path, &progress, Some(&schedule))?` 一次保存权重、历史、计数、批次、可选 RNG、损失缩放器和调度器。无调度器时传入 `None`。重建相同顺序的参数和分组后，调用 `let (progress, schedule) = opt.load_tensor_checkpoint(path)?;`。恢复会先校验所有数据，再写入原设备存储，已有别名可以看到恢复后的权重。等形状的无名张量无法仅凭布局识别其语义，调用方需保持顺序。

列表检查点不掌握模型运行缓冲区和图内随机流。绑定模型请用各自的 `save_checkpoint` 和 `load_checkpoint`。旧的 `save` 和 `load` 仅处理优化器，`save_scheduled` 和 `load_scheduled` 额外包含调度器，均不含权重。参见[列表与模型完整续训测试](../crates/xiyiml-gpu/tests/optimizer_resume.rs)。

## 调度器

- `step_lr`、`cosine`、`linear` 等使用各组的初始学习率。需要独立曲线时用 `cyclic_groups` 或 `one_cycle_groups`，学习率按组顺序给出。
- `cyclic_groups_with_momentum` 和 `one_cycle_groups_with_momentum` 可调整 SGD、RMSprop 的动量或 Adam、Adamax 的 beta1。Adagrad、Adadelta 不接受动量调度。Nesterov 的动量下界必须大于零。
- 预热、周期或 OneCycle 调度在首次更新前调用 `schedule.apply(&mut opt)?`。在每次已完成的调度间隔调用 `schedule.advance(&mut opt, None)?`，平台期策略传 `Some(metric)`。恢复后的调度器已经对应当前学习率。

参见[完整回归](../crates/xiyiml-gpu/tests/optimizer_groups.rs)及[单组动量接口](../crates/xiyiml-gpu/tests/momentum.rs)。
