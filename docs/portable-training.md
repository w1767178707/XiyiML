# 在 CPU 与 Vulkan 上使用同一个训练入口

`0.1.7-alpha` 中，CPU 库提供 `autograd::module_vjp`。完整源码的 `xiyiml-gpu` 扩展提供 `Device`，可让同一段模型代码显式选择 CPU 或 GPU。使用 CPU 核心库时无需安装 GPU 依赖。

## 选择计算与更新策略

- CPU 默认用宽累加。需要在同一作用域内使用 F32 Linear 和矩阵乘法时，在训练步外包一层 `xiyiml::cpu::with_fast_f32(|| train_step())`。它只影响当前线程的 F32 路径，返回后自动恢复。Linear 和满足条件的大型稠密单矩阵乘法会把单精度策略带到数值反传，共享右矩阵的批量乘法也可使用。小矩阵、独立多批次和部分高阶路径仍可能使用宽累加。只想改变矩阵前向可用 `with_matmul_precision`。对消严重或要求可重复舍入时保留默认策略。
- 在支持 BF16 Tensor Core 的 NVIDIA 显卡上，可用 [NativeBf16Model](native-bf16.md) 训练稠密、普通或分组卷积和带加减乘分支的前馈模型。复用同一层时自动合并参数梯度。它从模型读取每个参数的冻结状态，使用独立的 CUDA 工作进程执行 MSE 以及 SGD、动量 SGD、Adam 或 AdamW。CPU 原模型不会自动更新，用 `snapshot()` 取回各层参数。需要续训时请用 `save_checkpoint` 和 `load_checkpoint` 保留优化器历史及步数。
- GPU 的 F32 绑定可复用批次，以 `mixed_precision_step_prepared` 选择 [F16 或 BF16](gpu-precision.md)。需要给偏置和其他参数不同的学习率时，按[名称分组](gpu-optimizers.md)。要让视图看到后续算术更新，在创建张量前使用 [`gpu.with_inplace_mode(InplaceMode::Shared)`](gpu.md#共享存储更新与低精度矩阵)。
- 自定义损失拿到的输出句柄使用隔离模式，克隆后可当局部临时量使用。反传仍需要保存的值，请勿通过 `copy_`、`update_shared` 或切换回共享模式强制改写输出。

## 根据运行时条件选分支和循环

`nn::control_flow::cond` 只执行选中的闭包。`while_loop` 在每次迭代前检查条件，支持一个张量、成对状态或向量，并检查形状、精度、设备和状态结构。在上限处条件仍为真会报错，避免悄悄截断训练。

```rust
use xiyiml::{Result, Tensor, nn::control_flow::{cond, while_loop}};

fn iterate(x: Tensor, double: bool) -> Result<(Tensor, usize)> {
    while_loop(x, 8,
        |_, state| Ok(state.item()? < 4.),
        |_, state| cond(double, || state.scale(2.), || state.add_scalar(1.)),
    )
}
```

条件可返回布尔值或只包含一个 0 或 1 的张量。CPU 保留实际所走路径的自动求导记录，不对分支选择求导。GPU 的 `GpuTensor`、`GpuTensor64` 可用同一组函数。设备标量条件每次读取 4 或 8 字节并同步，主机布尔条件无需读回。主机控制流不能在设备命令录制中读取张量，也不会自动把分步 GPU 调用拼成一张反传图。需要 GPU 跨步反传时使用已有循环图接口。示例见 [CPU 梯度](../tests/eager_control_flow.rs)、[设备读回检查](../crates/xiyiml-gpu/tests/shared_updates.rs)。可交换的 `If` 和 `Loop` 有单独的[转换限制](graph-exchange.md)。

## 在 GPU 上选择分支和终止循环

对于固定形状的 F32 或 F64 设备张量，可用 `device_cond`、`device_while` 在 GPU 上判断标量条件。下面的循环从 0 开始，执行 3 次。两个状态可以有不同的形状。

```rust
use xiyiml::{DType, Result, Tensor};
use xiyiml_gpu::{Gpu, GpuTensor};

fn advance(gpu: &Gpu, x: &GpuTensor) -> Result<GpuTensor> {
    let zero = gpu.upload(&Tensor::full(&[], 0., DType::F32)?)?;
    let one = gpu.upload(&Tensor::full(&[], 1., DType::F32)?)?;
    let run = gpu.device_while(
        &[&zero, x], 8,
        |s| s[0].lt_scalar(3.),
        |s| Ok(vec![s[0].add(&one)?, s[1].scale(2.)?]),
    )?;
    let (state, steps) = run.finish()?;
    assert_eq!(steps, 3);
    Ok(state[1].clone())
}
```

- 用 `gpu.device_cond(&pred, || x.scale(2.), || x.scale(-1.))?.finish()?` 选择单个输出。两条分支的结果形状须一致。用 `lt_scalar` 从设备上的单个值产生 0 或 1。
- 主机会各调用一次条件、分支与循环体闭包来录制计算。GPU 使用间接调度让未选中或已停止的计算指令跳过工作。主机录制量仍随步数上限线性增长。闭包请使用纯计算操作，避免写共享存储、读回、复制缓冲区、清零命令和嵌套控制流。
- 同一步内所有状态同时更新。调用 `finish()` 只读回 8 字节的状态和步数，非法条件或达到上限后仍未停止都会返回错误。若先用 `pending_outputs()` 接续设备工作，提交训练更新前须用 `steps()` 或 `finish()` 核验结果。此接口不自动生成跨步反传图。见[设备循环、状态交换和命令重放测试](../crates/xiyiml-gpu/tests/device_control.rs)。

### 按实际步数执行和反传

| 需求 | 接口 | 同步及限制 |
| --- | --- | --- |
| 已知上限，形状固定 | `gpu.device_while` | 一次提交，结束时检查状态。可以组合设备分支并重放 |
| 只知道停止条件，形状固定 | `gpu.device_until` | 每批最多 32 步，重复使用同一份录制，每批检查 8 字节。条件必须最终变为假 |
| 状态尺寸逐步变化，停止条件由 GPU 判断 | `gpu.device_dynamic_while` | 传 `None` 按需分块，传 `Some(n)` 额外保护总步数，直接传整数 `n` 一次录制全部步骤 |
| 变形循环需要跨步求导 | `runner.device_while_vjp` 或 `runner.device_while_vjp_f64` | 同样支持分块或一次录制，梯度跨块累加，训练需保留实际执行步骤的中间结果 |
| GPU 按分数或掩码缩短有效批次 | `GpuRows::device_while`、`runner.device_rows_vjp` 或 `runner.device_rows_vjp_f64` | 设备维护有效行数，物理容量固定，保留原有行顺序 |
| 主机决定停止，单步内无需读回 | `gpu.dynamic_while` | 每个循环体合并提交，状态个数固定。可传 `Some(max_steps)` 限制迭代次数，无限制用 `None` |
| 循环体内部读取实际结果，改变状态个数、秩或尺寸 | `gpu.eager_while` | 主机调度，只执行实际选中的分支。`compute_scalars` 可合并标量读回 |
| 依实际结果裁剪、扩展或重排多个状态并跨步求导 | `runner.eager_while_vjp` 或 `runner.eager_while_vjp_f64` | 每次在主机上为各输入选择 `LoopEdit`，图和编辑的梯度均在设备上计算 |
| 在训练中复用、增加或删除状态 | `runner.device_routed_while_vjp`、`runner.routed_while_vjp` 及 `_f64` 版本 | `LoopRoute` 将变化的状态列表映射到固定的图端口。设备版本可在 GPU 上选择掩码和终止步数 |
| 主机调度下训练一个重复应用的模型 | `runner.while_vjp` 或 `runner.while_vjp_f64` | 使用同一组模型参数，按实际执行步数反传，支持算子允许的形状变化 |

```rust
use xiyiml::{DType, Result, Tensor, nn::ForwardGraph};
use xiyiml_gpu::{Device, Gpu};

fn grow(gpu: &Gpu) -> Result<()> {
    let x = gpu.upload(&Tensor::full(&[2, 3], 1., DType::F32)?)?;
    let step = ForwardGraph::build(|g, x| g.concat(x, x, 0))?;
    let runner = Device::Gpu(gpu).bind_graph(&step)?;
    let (g, steps) = runner.while_vjp(
        &[&x], Some(8),
        |_, state| Ok(state[0].shape()[0] < 16),
        |out| Ok(out.to_vec()), // 目标为所有最终输出元素的平方和除以 2
    )?;
    assert_eq!(steps, 3);
    assert_eq!(g.outputs[0].shape(), &[16, 3]);
    assert_eq!(g.inputs[0].as_ref().unwrap().to_cpu()?.data(), vec![8.; 6]);
    Ok(())
}
```

每个输入端口对应一个输出端口，下一步按顺序接收上一步的输出。最后一个闭包生成与最终输出一一对应的梯度。返回的 `g.inputs` 对应初态，`g.parameters` 按 `runner.parameter_ids()` 排列，已累加各步的贡献。零步时初态直接接收输出梯度。每步会保留反传所需的中间结果，显存随步数增长。

`dynamic_while` 与 `while_vjp` 的条件可以返回主机布尔值，也可以用 `|_, s| s[0].lt_scalar(10.)` 返回设备标量。主机读取设备条件会同步。停止条件本身不参与求导。条件和种子闭包请勿修改已有状态。无上限循环适用于能保证终止的情况，外部数据建议设置步数保护。更多示例见[循环和随机掩码测试](../crates/xiyiml-gpu/tests/device_control.rs)。

### 在设备上选择执行步数和反传起点

当停止条件取决于设备上的数值时，用 `gpu.device_dynamic_while` 推理，或用 `runner.device_while_vjp`、`runner.device_while_vjp_f64` 训练。下例的状态首维每次翻倍，元素总和达到 8 时停止。传入 `None` 后无需预先指定总步数，也无需为所有可能的形状一次性分配显存。

```rust
use xiyiml::{DType, Result, Tensor, nn::ForwardGraph};
use xiyiml_gpu::{Device, Gpu};

fn grow_until(gpu: &Gpu) -> Result<()> {
    let x = gpu.upload(&Tensor::full(&[1, 1], 1., DType::F32)?)?;
    let step = ForwardGraph::build(|g, x| g.concat(x, x, 0))?;
    let runner = Device::Gpu(gpu).bind_graph(&step)?;
    let (g, steps) = runner.device_while_vjp(
        &[&x], None,
        |_, state| state[0].sum()?.lt_scalar(8.),
        |out| Ok(out.to_vec()),
    )?;
    assert_eq!(steps, 3);
    assert_eq!(g.outputs[0].shape(), &[8, 1]);
    assert_eq!(g.inputs[0].as_ref().unwrap().to_cpu()?.item()?, 8.);
    Ok(())
}
```

这些接口的第二个参数控制录制方式，可按场景选择。

| 参数示例 | 行为 |
| --- | --- |
| `None` | 每块最多录制 8 个候选步骤，直至条件为假。只用于保证会终止的循环 |
| `Some(100)` | 同样按需分块。执行 100 步后若条件仍为真则报错 |
| `xiyiml_gpu::DeviceLoop::chunked(4).with_limit(100)` | 自选每块最多录制 4 步，省略 `with_limit` 则不设总步数上限 |
| `5` | 一次录制上限以内的所有候选形状和梯度种子，前向和反传合并提交，只读回一次 8 字节状态。每个候选步都必须合法，且需为全部步骤预留显存 |

分块时，GPU 在块内判断是否继续。每块结束只读回 8 字节状态，主机根据已执行步数选取末态并录制下一块。当前状态增至块初始大小的 4 倍或该块累计状态大小达到 16 MiB 时，提前检查进度。此估算只计算状态张量，算子临时缓冲区和训练中间量仍需额外显存。分块训练只在真实末态构造一次种子，再一次提交贯穿所有已执行步骤的反传。零步循环将末态种子直接传给初态，参数梯度为空。

分块录制允许未执行的后续形状返回错误。例如状态每次删去一行，提前停止时尚未执行的空张量操作不会导致整个循环失败。若实际执行需要该操作则返回错误。条件必须返回值为 0 或 1 的设备标量。闭包可能在实际终点以后继续被录制，须保持纯计算，不要读取设备数据、修改外部状态、嵌套分支或触发 panic。支持计算指令和存储缓冲区的复制与清零。

块内每个候选步骤仍需能根据现有形状推导下一步形状。若要读回具体数值后再选择分支和尺寸，可使用下面的即时循环。

### 根据实际结果决定下一步形状

`gpu.eager_while` 不预录制候选步骤。每到达一个状态，主机决策闭包返回 `None` 停止，或返回 `Some(决策)` 把任意 Rust 值传给本次循环体。两个闭包内部都可以读取设备结果、调用其他循环或执行主机代码。下一步可以增减状态张量数量、改变秩和尺寸，状态始终至少保留一个非空张量，精度和设备保持一致。

```rust
use xiyiml::{DType, Result, Tensor};
use xiyiml_gpu::Gpu;

fn shrink(gpu: &Gpu) -> Result<()> {
    let x = gpu.upload(&Tensor::full(&[6, 1], 1., DType::F32)?)?;
    let (state, steps) = gpu.eager_while(
        &[&x], Some(4),
        |_, s| {
            let totals = gpu.compute_scalars(|| Ok(vec![s[0].sum()?]))?;
            let len = (totals[0] / 2.).ceil() as usize;
            Ok((len > 0 && len < s[0].shape()[0]).then_some(len))
        },
        |_, s, len| Ok(vec![s[0].narrow(0, 0, len)?]),
    )?;
    assert_eq!((steps, state[0].shape()[0]), (3, 1));
    Ok(())
}
```

- 只有确实需要主机决策时才读取数值。`gpu.compute_scalars(|| Ok(vec![x.sum()?, y.sum()?]))` 把多个同精度标量的计算和下载合为一次提交、一次等待，F32 每项传输 4 字节，F64 每项 8 字节，返回 `Vec<f64>`。只依赖形状的决策无需下载。可用 `gpu.batch` 合并循环体内连续的设备运算。需要同步的即时循环须放在命令录制之外。
- 训练使用 `runner.eager_while_vjp` 或 `runner.eager_while_vjp_f64`。决策返回 `Some(vec![LoopEdit::Narrow { axis: 0, start: 1, len }, LoopEdit::Keep])` 时，先对第一个状态裁剪，第二个状态保持原样，再把两者交给已绑定的单步图。也可以用 `LoopEdit::Resize { axis, len }` 保留前缀或在末尾补零，`LoopEdit::Pad` 在两端裁剪或补零，`LoopEdit::Reshape` 改变秩。这两个接口每个输入对应一个编辑动作和一个图输出，图内算子必须支持修改后的尺寸。需要增删状态时可用下节的路由接口。
- 反传只经过实际执行的图和形状编辑，保留参数梯度与初态梯度。决策规则本身不参与求导。每步需保存反传中间量，决策和种子闭包不得原地修改已有状态。和其他循环一样，只有能保证终止时才传入 `None` 作为步数上限。

[即时循环及双状态梯度示例](../crates/xiyiml-gpu/tests/device_eager.rs) · [分块循环测试](../crates/xiyiml-gpu/tests/device_control.rs)

### 循环训练中增加、删除和复用状态

单步模型的输入输出端口数固定，循环状态可以是长度变化的列表。用 `LoopRoute::new([0, 0])` 把同一份状态传给两个图输入。只指定输入时，下一步默认接收全部图输出。也可按需要组合 `.output(i)` 追加本步输出，`.state(j)` 直接保留编辑前的第 j 个状态。省略的状态会被丢弃，重复引用的梯度相加。使用 `.edit(端口序号, LoopEdit::...)?` 可单独修改某个输入的尺寸。

下面的两输入、单输出模型每步执行加法。第 1 步把结果和原输入一起保留，第 2 步将两者相加，只保留和。初态为 1，末态为 3，单位种子反传到初态的梯度为 3。

```rust
use xiyiml::{DType, Result, Tensor, nn::ForwardGraph};
use xiyiml_gpu::{Device, Gpu, LoopRoute};

fn route(gpu: &Gpu) -> Result<()> {
    let x = gpu.upload(&Tensor::full(&[1], 1., DType::F32)?)?;
    let graph = ForwardGraph::build_multi(2, |g, s| Ok(vec![g.add(s[0], s[1])?]))?;
    let runner = Device::Gpu(gpu).bind_graph(&graph)?;
    let (grad, steps) = runner.device_routed_while_vjp(
        &[&x], 2,
        |_, s| s[0].lt_scalar(3.),
        |i, _| Ok(if i == 0 {
            LoopRoute::new([0, 0]).output(0).state(0)
        } else {
            LoopRoute::new([0, 1])
        }),
        |s| Ok(vec![x.clone(); s.len()]),
    )?;
    assert_eq!(steps, 2);
    assert_eq!(grad.outputs[0].to_cpu()?.item()?, 3.);
    assert_eq!(grad.inputs[0].as_ref().unwrap().to_cpu()?.item()?, 3.);
    Ok(())
}
```

- `device_routed_while_vjp` 和 `device_routed_while_vjp_f64` 用设备条件选择实际终点，支持与 `device_while_vjp` 相同的 `DeviceLoop` 策略。传整数时，所有候选路由和种子都必须合法，前向和反传只读回一次 8 字节状态。传 `Some(n)` 或 `None` 时按块读取状态。只做推理时，`gpu.device_dynamic_while` 也允许每步改变状态个数。
- 按数值选择内容时，`.select(mask, LoopSlot::Output(0), LoopSlot::State(1))` 把两份同形状的候选张量合成一份。正值取前者，非正值和 NaN 取后者。标量选择整份张量，形状为 `[批量]` 的掩码逐行选择，更高维的前缀掩码逐块选择。选择与反传均在 GPU 上完成，不对掩码求导。两个候选都已计算，不能靠掩码跳过图内计算。
- 当下一步的实际形状或状态个数必须根据读回的具体值决定时，使用 `routed_while_vjp` 或 `routed_while_vjp_f64`。主机决策闭包返回 `Some(路由)` 继续，`None` 结束。该模式只在实际末态构造种子。每一步至少保留一个非空状态，种子数量与末态一致，返回的输入梯度按初态顺序排列。各步仍需保存反传中间量。

[状态数量变化、跳接和设备掩码反传测试](../crates/xiyiml-gpu/tests/device_routes.rs)

### 按设备张量决定多轴窗口

需要从矩阵、图像或序列取出一个随数据变化的连续区域时，使用 `GpuWindow::new(&x, &starts, &lengths)?`。起点和长度是与输入同设备、同浮点精度的一维张量，每个轴一个值，顺序与 `x.shape()` 相同。只从各轴原点截取前缀时可省略起点，改用 `GpuWindow::prefix(&x, &lengths)?`。

下面从 3×4 的矩阵取出第 2、3 行和第 2、3 列。生成窗口、比较有效长度和压紧元素整个过程无需读回尺寸，可以放在 `bind_replay` 或设备循环里。F64 模型把上传改为 `upload_f64` 并传入 F64 张量。

```rust
use xiyiml::{DType, Result, Tensor};
use xiyiml_gpu::{Gpu, GpuWindow};

fn crop(gpu: &Gpu) -> Result<()> {
    let x = gpu.upload(&Tensor::new_with_dtype(
        (0..12).map(f64::from).collect(), [3, 4], DType::F32,
    )?)?;
    let origin = gpu.upload(&Tensor::full(&[2], 1., DType::F32)?)?;
    let size = gpu.upload(&Tensor::full(&[2], 2., DType::F32)?)?;
    let (window, packed) = gpu.batch(|| {
        let window = GpuWindow::new(&x, &origin, &size)?;
        let packed = window.flatten()?;
        Ok((window, packed))
    })?;
    assert_eq!(window.padded().shape(), &[3, 4]);
    assert_eq!(window.to_cpu()?.shape(), [2, 2]);
    assert_eq!(packed.to_cpu()?.data(), vec![5., 6., 9., 10.]);
    Ok(())
}
```

- 浮点界限向零截断，负数和 NaN 按零处理。起点最多移动到轴末端，长度最多取到剩余范围。任意轴的有效长度均可为零，也能在下次重放时恢复到原容量。一维输入还接受标量界限。
- `padded()` 把窗口移到原点，右侧补零，保留物理形状。图内归一化、带偏置的层和其他混合填充位置的操作仍会看到补零区域。要在设备上按行优先顺序压紧全部有效元素，调用 `flatten()` 得到一维 `GpuRows`。`window.more_than(axis, n)?` 返回设备标量，可直接用于循环条件。
- `window.vjp(&dy)` 接收与原张量同形状的种子，`window.flatten_vjp(&dy)` 接收原容量的一维种子。两者都忽略无效位置，将梯度散回原输入。使用单步图训练时，`LoopRoute::new([0]).window(0, starts, lengths)?` 在第 0 个输入端口裁剪并自动跨步反传。只对数据路径求导。每个端口保留最后设置的一种编辑操作。
- `window.shape()?` 读取每轴 4 字节的有效长度。`materialize()?` 读取尺寸后返回紧凑 GPU 张量，空窗口返回 `None`。`to_cpu()?` 直接得到实际尺寸的 CPU 张量，包括空张量。容量和形状合计不超过 64 KiB 时，下载一次传回形状和整个容量，只等待一次。更大窗口先读形状，再只下载有效部分。上述三种调用均在录制外使用。设备上逻辑形状可以变化，分配新物理形状或改变秩仍需要主机。CPU 张量最多支持 32 个轴，更高秩的设备窗口可先调用 `flatten()` 再下载。

[窗口重放和跨步求导测试](../crates/xiyiml-gpu/tests/device_windows.rs)

### 在 GPU 上为多个窗口分配连续区间

需要把多个长度不定的窗口送入同一次计算时，可以让 GPU 按输入顺序分配共享输出缓冲区中的连续区间。各窗口的秩和容量可以不同，但须使用同一设备上下文和同一精度。窗口列表不能为空。

- `GpuWindow::flatten_many(&[&a, &b])?` 保留全部有效值。返回的 `GpuRows` 是一维向量，容量等于各窗口容量之和。
- `GpuWindow::flatten_prefix(&[&a, &b], capacity)?` 只为输出预留 `capacity` 个元素，容量必须大于零。按行优先顺序保留拼接结果的前缀，并返回一个设备端标量。有值被截断时标量为 1，否则为 0。未使用的尾部每次重放均清零。
- `GpuWindow::flatten_many_vjp(&[&a, &b], &dy)?` 用一维种子的长度作为容量，返回各输入原始形状的梯度。反传时须使用相同的窗口、顺序和输出容量。截断和填充位置的梯度为零。同一输入被多次使用时，由调用者合并梯度。

```rust
use xiyiml::{DType, Result, Tensor};
use xiyiml_gpu::{Gpu, GpuWindow};

fn pack_candidates(gpu: &Gpu) -> Result<()> {
    let x = gpu.upload(&Tensor::new_with_dtype(
        vec![1., 2., 3., 4., 5., 6.], [2, 3], DType::F32,
    )?)?;
    let len = gpu.upload(&Tensor::full(&[2], 2., DType::F32)?)?;
    let mut replay = gpu.bind_replay(|| {
        let a = GpuWindow::prefix(&x, &len)?;
        GpuWindow::flatten_prefix(&[&a, &a], 5)
    })?;
    let (packed, truncated) = replay.run()?;
    // 此处为展示结果显式下载。计算时可直接继续使用设备上的返回值。
    assert_eq!(packed.to_cpu()?.data(), [1., 2., 4., 5., 1.]);
    assert_eq!(truncated.to_cpu()?.item()?, 1.);
    Ok(())
}
```

录制时固定窗口数量和共享缓冲区的总容量。重放时 GPU 根据实时有效长度计算区间和间接调度网格，跳过空区间，不需要主机读回形状。此方法只分配已有缓冲区内的子区间，输入窗口仍保留各自的填充存储。需要扩容或为每个结果创建独立精确尺寸的 Vulkan 缓冲区时，仍需主机参与。

### 按有效总长度分配输出

只裁切一个原始张量时，用 `GpuWindow::crop_exact(&x, &starts, &lengths)?` 直接生成真实尺寸的多维设备张量。若所有轴都从零开始，可以用 `GpuWindow::prefix_exact(&x, &lengths)?`。两者沿用 `GpuWindow::new` 的裁切规则，每轴只读回 4 字节长度，共等待一次。GPU 从原始输入直接复制有效区域，不为中间窗口分配与输入同容量的填充张量。任一轴为空时返回 `None`。请在录制外调用。

如果各窗口的最大容量之和很大，而实际选中的元素较少，可在重放后调用 `GpuWindow::flatten_exact(&[a, b])?`。它按输入顺序拼接有效元素，直接返回实际长度的一维设备张量。所有窗口都为空时返回 `None`。无需猜测输出容量，也无需在截断后重新尝试。

```rust
use xiyiml::{DType, Result, Tensor};
use xiyiml_gpu::{Gpu, GpuWindow};

fn exact_candidates(gpu: &Gpu) -> Result<()> {
    let x = gpu.upload(&Tensor::full(&[1024, 1024], 1., DType::F32)?)?;
    let lengths = gpu.upload(&Tensor::full(&[2], 3., DType::F32)?)?;
    let mut replay = gpu.bind_replay(|| GpuWindow::prefix(&x, &lengths))?;
    let a = replay.run()?;
    if let Some(flat) = GpuWindow::flatten_exact(&[a, a])? {
        assert_eq!(flat.shape(), &[18]);
    }
    Ok(())
}
```

需要限制输出显存时，调用 `GpuWindow::flatten_exact_with_limit(&[a, b], max_elements)?`。上限以元素为单位。实际总数超出该上限或设备单缓冲区限制时，在分配输出数据前报错。反传仍使用 `flatten_many_vjp`，非空结果的种子长度应等于实际有效总数。

GPU 计算区间和间接调度网格，主机只等待一次并读取总长度的 4 字节。若窗口容量之和可能超限，同次多读 4 字节溢出标志。主机按需创建输出缓冲区后，GPU 复用已计算的区间和网格完成复制。输入和输出数据都留在设备上。请在录制和批处理外调用，后续重放改变有效长度时重新调用。如需在重放内部全程使用设备端控制，请选择上节的固定共享容量接口。

### 一次取得多个真实形状与运行时秩

只有在后续模型需要精确物理形状时才调用下列接口。接受固定容量时，继续用 `padded()` 或 `flatten()` 可以避免形状读回。

- `gpu.window_shapes(&[&a, &b], &[&c])?` 的两组参数分别为 F32 和 F64 窗口，返回顺序为 a、b、c。只读一次各轴长度，每轴 4 字节。空组写作 `&[]`，两组都为空时不提交命令。
- 需要紧凑的设备张量时直接调用 `gpu.materialize_windows(&[&a, &b], &[&c])?`，无需提前获取形状。所有形状共用一次等待，随后把设备上的复制或压紧合并提交。返回两个列表，分别对应 F32 和 F64 组。空窗口对应 `None`，完整窗口与原缓冲区共享存储。所有窗口必须来自同一设备上下文。
- `window.materialize_as(&dims)?` 用一维 `GpuRows` 的有效元素指定目标轴长度，实际秩由有效元素数量决定。形状向量可用 F32 或 F64，允许一个 `-1` 推断长度。维度必须是整数，总元素数必须一致。有效轴数为零时只接受单元素窗口并返回标量。空窗口以 `None` 表示，不能同时传入 `0` 和 `-1`。此调用一次性读回窗口长度、形状向量的整个容量和有效计数，在 GPU 上保留数据并按行优先顺序重新解释形状，不执行轴转置。
- 这些操作包含一次主机同步，请在录制外执行。形状信息必须能装入一次暂存传输。返回的普通稠密张量无法自动跟随下一次重放改变形状，重放后需要重新调用。

```rust
use xiyiml::{DType, Result, Tensor};
use xiyiml_gpu::{Gpu, GpuRows, GpuWindow};

fn reshape_selected(gpu: &Gpu) -> Result<()> {
    let x = gpu.upload(&Tensor::full(&[4, 4], 1., DType::F32)?)?;
    let bounds = gpu.upload(&Tensor::full(&[2], 2., DType::F32)?)?;
    let w = GpuWindow::prefix(&x, &bounds)?;
    let dims = gpu.upload(&Tensor::new_with_dtype(vec![2., -1., 2.], [3], DType::F32)?)?;
    let flags = gpu.upload(&Tensor::new_with_dtype(vec![1., 1., 0.], [3], DType::F32)?)?;
    let selected = GpuRows::new(&dims)?.filter(&flags)?;
    if let Some(dense) = w.materialize_as(&selected)? {
        assert_eq!(dense.shape(), &[2, 2]);
    }
    Ok(())
}
```

把上例的标记改为 `[0., 1., 0.]` 会得到形状 `[4]`，改为 `[1., 1., 1.]` 会得到形状 `[2, 1, 2]`。标记也可以来自模型在 GPU 上计算出的分数。

### 按张量数值决定有效行数

对于早停样本、候选项筛选等第一维只会缩短的任务，可用 `GpuRows::new(&x)?`。例如一个容量为 5 的批次，每步按行执行 `y = 2x - 4`，仅保留严格为正的输出。GPU 在每步按原顺序压紧剩余行，行数依次为 5、4、3、2、1。最后一行的值为 20。若以最终有效输出之和为目标，初始第五行的梯度为 16，其余行的梯度为零。

```rust
use xiyiml::{DType, Result, Tensor, nn::{Linear, Module}, random::Rng};
use xiyiml_gpu::{Device, Gpu};

fn train_rows(gpu: &Gpu) -> Result<()> {
    let x = gpu.upload(&Tensor::new_with_dtype(
        vec![0., 2.25, 3.75, 3.5, 5.], [5, 1], DType::F32,
    )?)?;
    let seed = gpu.upload(&Tensor::full(&[5, 1], 1., DType::F32)?)?;
    let step = Linear::new(1, 1, true, &mut Rng::new(3))?;
    step.to_dtype(DType::F32)?;
    step.weight.assign(&[2.])?;
    step.bias.as_ref().unwrap().assign(&[-4.])?;
    let runner = Device::Gpu(gpu).bind(&step)?;
    let (g, steps) = runner.device_rows_vjp(
        &x, 6,
        |_, rows| rows.more_than(1),
        |y| Ok(y.clone()),
        |_| Ok(seed.clone()),
    )?;
    assert_eq!(steps, 4);
    assert_eq!(g.output.to_cpu()?.data(), vec![20.]);
    assert_eq!(g.input.unwrap().to_cpu()?.data(), vec![0., 0., 0., 0., 16.]);
    Ok(())
}
```

- `GpuRows::filter(&scores)` 接受每行一个分数，形状如 `[N]` 或 `[N,1]`。仅在当前有效范围内保留分数大于零的行，NaN 与正负零都会被去掉。布尔掩码可以用同精度的 0 和 1 表示。一阶反向可在原输入上用 `filter_vjp(&scores, &dy)`，其中 `dy` 的形状与原输入相同。
- 仅推理时调用 `rows.device_while(schedule, condition, step)`。步骤闭包接收步号和补零后的张量，返回 `(新张量, 各行分数)`。若物理形状固定且保证终止，可用 `rows.device_until(|r| r.more_than(0), |x| ...)` 复用一次录制的 32 步，每块读回 8 字节。训练使用 `device_rows_vjp` 或 `device_rows_vjp_f64`，支持单输入单输出、各行互不依赖的模型。分数闭包接收每步的模型输出，种子闭包接收末态。梯度沿保留行的原位置回传，包含各步的参数贡献，离散选择和停止条件本身不参与求导。跨样本归一化等混合不同行的操作会受到补零影响。
- `rows.more_than(k)` 在设备上比较有效行数。上述整数上限模式在一次提交中完成前向与反传，返回前只读回 8 字节循环状态。设置 `None` 或 `Some(n)` 可使用分块模式。上述示例设置上限是为了在输入改变后仍能防止不终止。
- `rows.capacity()` 是物理行数。`rows.padded()` 返回容量不变的常驻张量，无效尾部为零。过滤后的张量仍占用全部容量，普通算子仍按物理形状执行。需要真实紧凑结果时，`row_count()` 读取 4 字节计数，`materialize()` 读取计数并返回去掉填充的 GPU 张量，空结果返回 `None`。`to_cpu()` 下载有效部分，空结果保留后续维度。不要在录制闭包中调用这三个同步方法。参考[动态行测试](../crates/xiyiml-gpu/tests/device_rows.rs)。

## 合并小算子与重放

只需执行一次的常驻计算可用 `gpu.batch(|| { ... })` 合并提交。形状和存储固定、需要反复执行时，用 `gpu.bind_replay` 录制常驻的前向、VJP 或多输出张量运算。F32 和 F64 的返回类型都会保留。下面的 `copy_` 让重放使用新输入。

```rust
use xiyiml::{DType, Result, Tensor, nn::Relu};
use xiyiml_gpu::{Device, Gpu};

fn replay(gpu: &Gpu) -> Result<()> {
    let mut x = gpu.upload(&Tensor::full(&[4, 8], 1., DType::F32)?)?;
    let seed = gpu.upload(&Tensor::full(&[4, 8], 2., DType::F32)?)?;
    let runner = Device::Gpu(gpu).bind(&Relu)?;
    let mut plan = gpu.bind_replay(|| runner.vjp_resident(&[&x], &[&seed]))?;
    let first = plan.run()?.outputs[0].to_cpu()?;
    x.copy_(&seed)?;
    let second = plan.run()?.outputs[0].to_cpu()?;
    assert_ne!(first.data(), second.data());
    Ok(())
}
```

`run_steps(n)` 一次提交重复 n 次，只保留最终输出。它不会自动反馈状态或累加梯度。录制只调用一次闭包，后续重放复用原缓冲区，旧输出别名也会看到更新。若要保留结果，先独立复制。模型替换了参数缓冲区、执行模式或输入形状发生变化后需重新录制。不要在录制中嵌套独立训练更新、读回或执行其他设备的命令。

独立调用部分 F32 和 F64 逐元素算子时（包括同形状加减乘除、激活和缩放），框架会为不超过 65,536 个元素的输入保留最多两个执行计划。复用检查包含输入存储、形状和操作参数。已有输出仍被视图引用，或被其他录制程序使用时，不会覆盖该输出。调用 `gpu.clear_operation_cache()` 可主动释放缓存，已返回的输出仍然有效。

调用多个已录制的程序时，可在同一设备的 `batch` 内按顺序执行 `enqueue`。下面先运行一次第一个程序，将其输出缓冲区绑定到第二个程序。之后每批只提交一次，第二个程序会读取更新后的中间值。

```rust
use xiyiml::{DType, Result, Tensor};
use xiyiml_gpu::Gpu;

fn chain(gpu: &Gpu) -> Result<()> {
    let mut x = gpu.upload(&Tensor::full(&[8], 1., DType::F32)?)?;
    let mut first = gpu.bind_replay(|| x.scale(2.))?;
    let hidden = first.run()?.clone();
    let mut second = gpu.bind_replay(|| hidden.scale(3.))?;
    let updated = gpu.upload(&Tensor::full(&[8], 4., DType::F32)?)?;
    x.copy_(&updated)?;
    let result = gpu.batch(|| {
        first.enqueue(1)?;
        Ok(second.enqueue(1)?.clone())
    })?;
    assert_eq!(result.to_cpu()?.data(), vec![24.; 8]);
    Ok(())
}
```

`enqueue(0)` 会报错。批次返回错误时，尚未提交的设备命令会被舍弃。批次外调用 `enqueue(n)` 与 `run_steps(n)` 遵循相同的提交策略。只含恒等或连续形状变换的常驻前向可直接调用 `forward_resident` 或 `forward_resident_f64`，无需创建重放程序，这类操作不提交计算命令。

### 按迭代次数合并小算子

若每轮都要运行 Rust 逻辑，可用 `gpu.stream(总步数, 每次提交的步数, 闭包)`。例如输入已经在设备上，按步号选择不同的操作并保留末态。这里会执行 65 次 Rust 闭包，向 GPU 提交 3 次计算。

```rust
use xiyiml::Result;
use xiyiml_gpu::{Gpu, GpuTensor};

fn evolve(gpu: &Gpu, mut state: GpuTensor) -> Result<GpuTensor> {
    gpu.stream(65, 32, |step| {
        state = if step % 4 == 0 {
            state.tanh()?
        } else {
            state.scale(0.99)?
        };
        Ok(())
    })?;
    Ok(state)
}
```

每个块内可直接调用 `plan.run()`、`plan.run_steps(n)` 或普通常驻算子。输出仍被引用时，流内缓存不会覆盖对应的存储。重放计划本身仍会复用其输出。每次提交的步数必须大于零，零步循环不会提交。闭包中不要读回数据或嵌套另一个流。出错时当前块不提交，已提交的块及闭包对主机变量的更改不会撤销。需要按设备实际输出做主机决策时使用 `eager_while`。仅重复同一固定程序且无需主机干预时，直接使用 `run_steps(n)`。

### 自动合并独立调用

默认设备会识别连续重复的小计算。连续调用以相同的首个计算管线和网格开始时，前两次直接提交，后两组各合并 16 次，其后每组最多 64 次。切换首个计算管线、网格或重放步数会重新计数。单次执行须为同一计算段且至多 4 个调度，每个调度至多 128 个工作组。单调度程序可连续调用 `run_steps(n)`，当步数相同且不超过 32 时也会自动合并，每组至多 256 个调度。每个操作都会执行，输入和参数可以不同。较大计算、拷贝、显式批次及更长的重放保留即时提交。读回、重写主机输入、同步或显式 `flush()` 会结束当前组。绑定推理的 `into_output()` 也会提交剩余工作，不会等待 GPU 或下载结果。

连续依赖中间结果的计算可直接留在设备上。如果每一步都需要由主机读取数值来决定下一步，自动合并无法省略这些等待。

如需设备立即开始执行剩余任务，调用 `gpu.flush()`。需要主机确认执行完成时使用 `gpu.synchronize()?`。依赖每次调用都立即提交的程序可用 `Gpu::new()?.with_submission_batch_size(1)?`。设置大于 1 的值会改用固定组大小。以下示例在循环结束后启动最后一组计算，主机可以继续做其他工作。

```rust
use xiyiml::{DType, Result, Tensor};
use xiyiml_gpu::Gpu;

fn queued() -> Result<Tensor> {
    let gpu = Gpu::new()?.with_submission_batch_size(32)?;
    let mut x = gpu.upload(&Tensor::full(&[8, 16], 1., DType::F32)?)?;
    for _ in 0..65 {
        x = x.scale(0.99)?;
    }
    gpu.flush();
    x.to_cpu()
}
```

- 在克隆设备、上传张量或绑定模型前配置一次。设为 1 强制逐次提交，0 会返回错误。所有设备副本共用队列。
- `flush()` 只提交已完成的调用，`synchronize()` 还会等待。读回、覆盖已绑定的主机输入槽和提交显式批次时会先提交之前的工作。需要尽早开始计算时可主动调用 `flush()`。较大的批次可能增加首个结果的等待时间和临时显存占用。
- `gpu.try_synchronize()?` 会提交尾部已完成的调用，随后检查队列。返回 `false` 时可先执行其他主机任务，再检查或调用 `synchronize()`。它不会结束正在录制的批次。不要在逐个算子之间轮询，否则会打断合批。
- 可用 `let done = gpu.fence();` 提交并标记当前进度，继续提交下一批计算，稍后调用 `done.wait()?`。默认模式只需等到标记处，即时提交模式可能一并等待后续操作。单独调用 `write_input` 只排队写入，下一次实际提交时才会上传。要等待这批输入对应的运算，请先重放运算再创建标记。标记不会保存张量内容，多次重放会覆盖输出。需要保留每次结果时，使用 `plan.run_to_cpu_async()?`。
- F32 分类只需要类别时，直接调用 `model.predict_classes(&input)?`。对可重放的模型，形状不变时会复用前向和 argmax 的命令，每行只下载一个 32 位索引。完整分数仍通过 `model.predict(&input)?` 获取。
- 需要在 GPU 计算时准备下一批输入，可以在同一个 `ModelRunner` 上提交多次 `predict_async`。CPU 在返回前完成计算，GPU F32 和 F64 允许稍后等待。需要查询进度时，用 `let mut ticket = runner.predict_async(&x)?;` 创建请求，再调用 `ticket.is_ready()?`。每个请求保留一份独立结果，取回顺序可以改变。请限制未取回的批次数，避免占用过多暂存内存。已有的 F32 `Accelerated::predict_async` 仍然可用。

```rust
use xiyiml::{Result, Tensor, nn};
use xiyiml_gpu::Device;

fn infer(device: Device<'_>) -> Result<(Tensor, Tensor)> {
    let runner = device.bind(&nn::Relu)?;
    let a = Tensor::from_f32_slice(&[1., -1., 2., -2.], &[2, 2])?;
    let first = runner.predict_async(&a)?;
    let b = Tensor::from_f32_slice(&[-3., 4.], &[1, 2])?;
    let second = runner.predict_async(&b)?;
    let y2 = second.wait()?;
    assert_eq!(y2.shape_ref(), &[1, 2]);
    Ok((first.wait()?, y2))
}
```

- `Tensor::from_f32_slice` 复制借用的切片。已有 `Vec<f32>` 时，可用 `Tensor::from_f32_values` 转移所有权。读取尺寸时 `shape_ref()` 借用维度，`shape()` 返回独立数组。
- 在同一个可录制模型上交替处理整批和尾批时，单指令或纯视图的主机预测最多保留两个形状的计划。两份计划的输入与输出分别合计不超过 2 MiB 时才保留第二份。更大的请求自动使用单份计划。
- 若小型同步 F32 预测在特定显卡上出现读回退化，可在创建预测计划前设置环境变量 `XIYIML_GPU_DISABLE_DIRECT_READBACK=1` 来使用暂存区。删除该变量并重新绑定模型可恢复默认策略。只有设备允许映射主缓冲、单层模型实际录制一条指令、私有输入和结果分别不超过 64 KiB 时才会尝试直接映射。

### 不同尺寸的批次与一次性同步

输入尺寸变化时，可以用 `predict_pipelined` 限制同时在途的预测数量。返回的 `Vec<Tensor>` 按输入顺序排列，每份结果保留自己的形状。CPU、GPU F32 和 GPU F64 使用相同接口。GPU 模型的所有层都需要支持设备执行。

对长数据流，`try_for_each_prediction` 接收拥有所有权或借用的输入张量。并发上限必须大于零。回调返回错误后停止读取新输入，丢弃仍在等待的结果。已提交的计算和已完成的回调不会回滚。

```rust
use xiyiml::{Result, Tensor, nn};
use xiyiml_gpu::{Device, Gpu};

fn predict_batches(gpu: &Gpu) -> Result<Vec<Tensor>> {
    let runner = Device::Gpu(gpu).bind(&nn::Relu)?;
    let batches = [
        Tensor::from_f32_slice(&[1., -1., -2., 2.], &[2, 2])?,
        Tensor::from_f32_slice(&[-3., 4.], &[1, 2])?,
    ];
    runner.predict_pipelined(&batches, 2)
}

// 长输入流可按顺序消费输出，无需把所有批次或结果存进 Vec。
fn stream(gpu: &Gpu, batches: impl Iterator<Item = Tensor>) -> Result<()> {
    let runner = Device::Gpu(gpu).bind(&nn::Relu)?;
    runner.try_for_each_prediction(batches, 2, |output| {
        println!("{:?}", output.shape());
        Ok(())
    })
}

fn one_batch(gpu: &Gpu, input: &Tensor) -> Result<Tensor> {
    let x = gpu.upload(input)?;
    // 在设备上执行整批指令，等待这一批完成。此时结果仍留在显卡上。
    let y = gpu.batch_and_wait(|| x.scale(2.)?.relu())?;
    y.to_cpu()
}
```

- 并行在途数量必须大于 0。空输入列表返回空结果。限制只适用于等待中的请求，已取回的结果仍占用主机内存。后续输入出错时，之前提交的运算和状态更新不会回滚。
- 只需把结果取回主机时，直接用 `gpu.compute_host(|| x.scale(2.)?.relu())?` 可以合并计算与下载。需要单独等待设备完成时使用 `batch_and_wait`，不要把它嵌套在已经开始的录制或批次里。固定绑定反复执行时可用 `plan.run_and_wait()?`，只关心最后一次输出时可用 `plan.run_steps_and_wait(steps)?`。

- 多个等形状输入需要分别预测时，用 `runner.predict_many(&batches)?` 或 F32 `Accelerated` 的 `model.predict_many(&batches)?` 得到沿新轴堆叠的结果。每批的归约只看自己的样本。输入组反复到来时，可以保留 `let mut stream = runner.bind_inference(&batches[0])?;` 并调用 `stream.predict_many(&batches)?`。输入必须非空，并与绑定的形状和类型匹配。F32 和 F64 可录制模型均能共用一次读回。F32 的自动分组预测保留各批嵌入索引的整数信息并检查其范围，传入张量的类型须一致。单次主机预测若只对输入做形状变换且没有任何设备指令，则直接生成独立主机快照。设备端 Dropout、RReLU 每次执行仍重新采样。动态扫描、令牌输入、依赖主机状态的模型或超出设备缓冲上限的批组仍逐批执行。
- F32 固定形状推理可以先用 `let mut plan = model.bind_host(&x)?;` 创建 `BoundInference`，其中 `model` 是已加速的模型。用 `let first = plan.predict_async()?;` 提交一份独立的结果快照。随后可以调用 `plan.write_input(&next)?;` 替换输入，再用 `first.wait()?` 取回第一批结果。每张未消费的快照都会占用暂存内存。
- 需要异步提交多批 F32 输入时，用 `let pending = plan.predict_many_async(&batches)?;`，再用 `let outputs = pending.wait()?;` 取回结果。输出第 0 轴对应请求顺序。各请求保留自己的归约轴，允许形状相同的转置视图。最后一批会留在输入槽中，后续写入不会修改已提交的快照。同步重复调用同一个绑定的 `predict_many` 时，最多缓存一组上传与读回缓冲。请求数量不超过 64 且输入、输出合计不超过 2 MiB 时可以复用，超出后仍能通过普通传输路径执行。多组结果可按任意顺序取回。
- 需要继续做主机工作时，可以调用 `let (output, done) = plan.run_fenced()?;`。用 `done.is_ready()?` 检查完成情况，或在需要结果时用 `done.wait()?`。这两种操作都不会把后面的未提交工作提前发给 GPU。若要在下次重放后保留旧值，应先调用 `output.to_cpu_async()?` 排入快照。重复调用 `run_fenced` 复用同一份输出存储。
- 短计算重放可以在本次提交后提前编码下一次调用。同一时刻每个计划至多保留一份待用命令，编码时不读取张量内容，也不执行写入。后续调用会使用提交时的张量值。若下一步是一个批次或多次重放，将按相应的提交策略执行。
- 对 `gpu.bind_compute_host` 创建的多输出计算，`plan.replay_and_wait()?` 会提交并等待一次。需要并行处理其他主机工作时，用 `let done = plan.replay_fenced()?;`，稍后调用 `done.wait()?`。完成通知不冻结输出，下一次写入前用 `plan.snapshot(index)?` 保存中间结果。
- 连续重放多步再等待时，使用 `plan.run_steps_and_wait(n)?`。需要先处理其他工作时，可调用 `let (_, done) = plan.run_steps_fenced(n)?;`，随后用 `done.wait()?` 等待这组计算。步数必须大于零，所有写入依次执行。
- 只需要一次同步重放时，可用 `let output = plan.run_and_wait()?;`。它将之前尚未提交的常驻计算和本次重放按顺序一起提交，返回设备输出的借用，不下载数据。只能在批次和录制之外使用。若还需要 CPU 张量，直接使用 `plan.run_to_cpu()?` 可合并计算与读回。
- `plan.run()` 和普通算子可以交替调用。每次重放仍写入原输出缓冲区。每组计数按完成的常驻调用计算，一个调用可能含多个内核。视图不计入实际提交次数。
- 自动合并时，一次失败的调用不会撤销先前已完成的调用。若需要让一组设备写入共同成功或失败，请使用 `gpu.batch`。在批次或重放录制之外调用带主机步数的 Adam、完整训练轮次和评估。连续更新同一批样本时可用 `step_many`。

### 分开提交计算和读取结果

需要一次重放后立即取回一个 F32 或 F64 张量时，调用 `plan.run_to_cpu()?`，计算与读回只提交一次。如果调用方还有下一批工作，使用 `plan.run_to_cpu_async()?` 先排入快照。即使下一次重放覆盖了设备输出，已经排入的快照也会保留前一次的值。

```rust
use xiyiml::{DType, Result, Tensor};
use xiyiml_gpu::Gpu;

fn snapshots(gpu: &Gpu) -> Result<(Tensor, Tensor)> {
    let mut x = gpu.upload(&Tensor::full(&[2, 4], 1., DType::F32)?)?;
    let new_x = gpu.upload(&Tensor::full(&[2, 4], 3., DType::F32)?)?;
    let mut plan = gpu.bind_replay(|| x.scale(2.))?;
    let mut first = plan.run_to_cpu_async()?;
    x.copy_(&new_x)?;
    let second = plan.run_to_cpu_async()?;
    // is_ready 只轮询一次。无论是否就绪，wait 都可取得完整结果。
    let _ready = first.is_ready()?;
    let b = second.wait()?;
    let a = first.wait()?;
    assert_eq!(a.data(), vec![2.; 8]);
    assert_eq!(b.data(), vec![6.; 8]);
    Ok((a, b))
}
```

已有设备张量可直接调用 `x.to_cpu_async()?`。计算由 Rust 闭包构建时，可用 `gpu.compute_host_async(|| x.scale(2.))?` 把计算和快照放在一起。每个未取回的请求占用一个暂存缓冲区，建议限制同时在途的批次数。丢弃句柄会放弃结果。读回请求应在 `batch`、`stream` 或重放录制之外发起。若多个结果已经同时可用，优先考虑下面的合并下载。

### 一次取回多个结果

`runner.forward_multi` 和 `runner.vjp` 对 GPU 计算和第一组读回只提交一次。自定义计算可以直接写 `let values = gpu.compute_host_multi(|| runner.forward_resident(&[&x]))?;`。F64 图将闭包里的调用改为 `runner.forward_resident_f64(&[&x])`。闭包返回同一上下文、同一精度的设备张量列表，结果按原顺序返回到 CPU。所有结果在单个暂存缓冲区内放得下时，只同步一次。闭包里不要提前调用 `to_cpu()`。

## 复用已有的设备张量

绑定后的 `ModelRunner` 可用 `forward_resident(&[&x])` 或 `vjp_resident(&[&x], &[&seed])` 直接返回设备输出或梯度。双精度绑定使用 `forward_resident_f64`、`vjp_resident_f64`。将每个输出对应的同形状梯度按输出顺序传入，参数梯度顺序与 `parameter_ids()` 一致。分组更新和恢复见[优化器示例](gpu-optimizers.md)。需要 16 位常驻权重和激活时使用 [`accelerate16`](gpu-precision.md)。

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

当模型参数为 F64 时，`Device::Gpu` 的 `bind` 和 `bind_graph` 会选择[完整双精度后端](gpu.md#双精度训练和二阶求导)。可用 `runner.is_gpu_f64()` 确认。无参数的层和图可分别使用 `bind_f64`、`bind_graph_f64`。支持线性层、1D 到 3D 卷积与转置卷积、随机层、激活、归一化、池化、插值、嵌入、循环网络、注意力、Transformer 子图、广播与归约、固定树 HH 层以及[显式状态循环](gpu.md#带显式状态的-f64-循环)。可用 `prepare_mse`、外部梯度、标量目标、二维 logits 分类训练以及[自定义双精度损失](gpu.md#自定义双精度损失)。混合权重类型、未支持的节点或缺少硬件双精度能力会返回错误。候选树和门控树的 GPU 训练使用 F32。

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

## 学习率和断点续训

SGD 的 `train_batch`、`train_mse_batch`、`train_prepared`、`step_objective` 和 `step_gradients` 接受 F32 或 F64 学习率。给 CPU 或 GPU F64 显式传入 `0.001_f64` 可以保留原值。若先构造 `f32`，再转换为双精度，已经舍入的位无法恢复。GPU F32 在进入对应更新内核时转换学习率。

下面的函数假定调用者已创建模型、设置精度、准备数据。调度间隔为一次优化器更新。每次重启都用原设备类型和原模型结构重新绑定，恢复时用加载得到的训练位置和调度器继续下一步。

```rust
use std::path::Path;
use xiyiml::{Result, scheduler::LrScheduler};
use xiyiml_gpu::{ModelRunner, PreparedBatch, GpuTrainingState};

fn train_one(net: &mut ModelRunner<'_>, batch: &PreparedBatch, path: &Path) -> Result<f64> {
    let mut adam = net.adam(Default::default())?;
    let (mut state, mut schedule) = if path.exists() {
        adam.load_scheduled_checkpoint(path)?
    } else {
        (GpuTrainingState::default(), LrScheduler::step_lr(&adam, 20, 0.5)?)
    };
    let loss = adam.train_prepared(batch, 1)?[0];
    schedule.advance(&mut adam, None)?;
    state.batch += 1;
    adam.save_scheduled_checkpoint(path, &state, &schedule)?;
    Ok(loss)
}
```

单组学习率调度支持 Step、MultiStep、指数、余弦、预热、平台期及分段组合等策略。预热等策略在首步前调用 `schedule.apply(&mut adam)?`。平台期调度传入 `Some(metric)`。SGD 可以用 `LrScheduler::step_lr(&[0.001_f64], 20, 0.5)?` 初始化，再将当前学习率传给训练方法。Adam 不接受同时改变动量的调度器。更多信息见[恢复范围](gpu-resume.md)。

## 验证

```sh
cargo test --offline --locked --test model_vjp
cargo test --offline --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --test portable_autograd -- --include-ignored --test-threads=1
cargo run --offline --locked --release --manifest-path crates/xiyiml-gpu/Cargo.toml --example train_regression
```

最后一条运行[训练步对照程序](../crates/xiyiml-gpu/examples/train_regression.rs)。两组输入依次为批量 128、32 到 256 维，以及批量 16、32 到 4096 维。每组固定权重种子 71、学习率 0.01，预热 6 步，再取 9 个窗口的每步中位耗时。每个 CPU 窗口 8 步，每个 GPU 窗口 48 步。GPU 数据已驻留显卡，在计时前及每个窗口末端等待完成。要对照不同修订，请在相同编译选项、硬件和电源模式下用同一程序交替运行，避免后台编译。
