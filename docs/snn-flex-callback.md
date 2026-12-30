# 一份 Rust 神经元回调用于 CPU 和 GPU

用 `FlexSn::callback` 描述逐点更新。闭包在构造时运行一次，产生共享的状态转移程序。CPU 可以直接执行，GPU 可通过 `accelerate` 生成设备端前向、反向及方向导数内核。无需输入样本或手写着色器。

本页示例采用 F32。需要 F64 时将浮点参数和静态张量设置为 `DType::F64`，使用 [`Device::Gpu(&gpu).bind_f64(&cell)?`](snn-f64.md)。

## 从普通 Tensor 函数开始

给逐点函数加上 `flex_callback!`。宏把第一个参数中的 `Tensor` 标识符改为泛型参数，函数体里的张量操作保持原样。下面用同一个函数检查 CPU 路径，并在 GPU 上执行一次 SGD。输入默认按 `[B, T, ...]` 排布。

```rust
use xiyiml::{
    DType, Result, Tensor,
    nn::Module,
    snn::{Surrogate, flex::{FlexSn, flex_callback}},
};
use xiyiml_gpu::{Accelerate, Gpu};

flex_callback! {
    fn step(
        x: &Tensor, [v]: [&Tensor; 1], [gain]: [&Tensor; 1],
    ) -> Result<(Tensor, [Tensor; 1])> {
        let h = x.add(&v.mul(gain)?)?;
        let spike = Surrogate::Sigmoid { alpha: 4. }.spike(&h.add_scalar(-1.)?)?;
        let next = h.sub(&spike)?;
        Ok((spike, [next]))
    }
}

fn main() -> Result<()> {
    let gain = Tensor::full(&[], 0.5, DType::F32)?;
    gain.set_requires_grad(true)?;
    let slots = [("gain", gain)];
    let direct = FlexSn::new([0.], slots.clone(), step)?;
    let portable = FlexSn::callback([0.], slots, step)?;
    let x = Tensor::full(&[2, 5, 3], 0.75, DType::F32)?;
    assert_eq!(direct.forward(&x)?.data(), portable.forward(&x)?.data());

    let gpu = Gpu::new()?;
    let mut model = portable.accelerate(&gpu)?;
    assert!(model.cpu_layers().is_empty() && model.supports_training());
    let dy = Tensor::full(&[2, 5, 3], 1. / 30., DType::F32)?;
    let (gx, gy) = (gpu.upload(&x)?, gpu.upload(&dy)?);
    model.step_gradients(&[&gx], &[&gy], 0.001)?;
    model.sync_to_cpu()?;
    Ok(())
}
```

`gain` 是可训练标量。也可以传入与单帧输入末尾维度对应的静态张量，例如用 `[C]` 调节 `[B, T, C]` 的各通道。静态张量在构造时根据 `requires_grad` 注册为参数或缓冲区。希望训练更新生效的值应放入这些命名槽位。使用外部 Rust 标量、循环次数或配置分支时，它们的结果会在构造时固定。

## 内联闭包与多通道

只使用共享执行路径时，可以省去宏，直接传入闭包。下面约定最后一维有两个输入通道、两个输出通道。单个状态在相邻时间步之间传递。`spike_with` 前向按零阈值发放，反向取给定原函数的导数。`detach` 让复位项停止传梯度。

```rust
use xiyiml::{DType, Result, Tensor, nn::Module, snn::flex::FlexSn};

fn main() -> Result<()> {
    let cell = FlexSn::callback_core([0.], [], |[x, y], [v], []| {
        let u = x.sub(y)?.add(&v.scale(0.5)?)?;
        let spike = u.spike_with(|p| p.scale(2.)?.sigmoid())?;
        let next = u.sub(&spike.detach())?;
        Ok(([spike, u], [next]))
    })?;
    let input = Tensor::full(&[2, 5, 3, 2], 0.75, DType::F32)?;
    assert_eq!(cell.forward(&input)?.shape(), input.shape());
    Ok(())
}
```

## 按元素分支和循环

每个样本、通道和时间步都能使用不同的分支和循环次数。下面用最后一维的两个输入分别表示电流和更新次数。先将电流的绝对值累加到电压，再按该位置给定的次数衰减。最后最多做两次阈值复位。

```rust
use xiyiml::{Result, Tensor, nn::Module, snn::flex::{
    FlexSn, flex_if, flex_repeat, flex_while,
}};

fn main() -> Result<()> {
    let cell = FlexSn::callback_core([0.], [], |[x, n], [v], []| {
        let zero = x.scale(0.)?;
        let [drive] = flex_if(&x.gt(&zero)?, [v.add(x)?], [v.sub(x)?])?;
        let [h] = flex_repeat([drive], n, 3, |_, [u]| Ok([u.scale(0.5)?]))?;
        let threshold = zero.add_scalar(1.)?;
        let [next] = flex_while(
            [h], 2,
            |_, [u]| u.gt(&threshold),
            |_, [u]| Ok([u.sub(&threshold)?]),
        )?;
        Ok(([next.clone()], [next]))
    })?;
    let x = Tensor::from_f32_slice(&[4., 0., -4., 1., 4., 7.], &[1, 1, 3, 2])?;
    assert_eq!(cell.forward(&x)?.data(), [2., 1., 0.5]);
    Ok(())
}
```

| 接口 | 运行规则 |
| --- | --- |
| `flex_if(&condition, yes, no)` | 从两组信号中逐位置选取对应项，支持同时更新多个状态。 |
| `flex_repeat(state, counts, limit, update)` | 对满足 `i < counts` 的位置更新，`i` 从 0 开始。请提供浮点张量表示的非负整数次数。次数超上限会截断，负数不更新，非整数等价于向上取整后截断。 |
| `flex_while(state, limit, condition, update)` | 每轮先检查条件，第一次为假后该位置永久停止本轮循环。两组闭包均可访问当前迭代下标和全部局部状态。 |

`state` 是定长数组。更新闭包读取上一轮的全部状态，各项同时生效。循环上限为零时原样返回。反传只经过选中的状态路径，比较和停止规则自身不传递梯度。若同一个张量也参与数值运算，它仍会从该路径获得梯度。

控制流会在构造时展开为普通逐点表达式。所有分支和候选更新都会被求值，提前停止不会减少设备执行指令。需要保护未选路径中的除零、对数和平方根定义域。建议将上限设为实际需要的小值。需要很长的可变序列时，优先用外层时间轴或 [`spike_tape` 分块](snn-spike-tape.md)。

## 短延迟线和局部反馈

已有固定容量的局部缓冲区可以用状态数组表示。`flex_read` 和 `flex_write` 按逐元素索引读写，每个位置之间相互独立。下面的输入最后一维依次为当前值、读取索引和写入索引。读取上一帧留下的值后再写入。

```rust
use xiyiml::{Result, Tensor, nn::Module, snn::flex::{FlexSn, flex_read, flex_write}};

fn main() -> Result<()> {
    let cell = FlexSn::callback_core([-1., 1.], [], |[x, r, w], slots, []| {
        let y = flex_read(slots, r, x)?;
        let next = flex_write(slots, w, x)?;
        Ok(([y], next))
    })?;
    let x = Tensor::from_f32_slice(&[3., 0., 1., 4., 1., 0.], &[1, 2, 3])?;
    assert_eq!(cell.forward(&x)?.data(), [-1., 3.]);
    Ok(())
}
```

- 索引从零开始，用输入精度可精确表示的整数指定槽号。越界、非整数或非有限的索引在读取时返回提供的回退值，在写入时保留原状态。索引本身不传递梯度。
- 设备逐个检查数组中的槽，成本随容量增长。每次调用的状态数和单帧形状保持不变。若依赖输入数值创建任意长度的 Rust `Vec`、调整物理张量形状或访问其他通道，请使用单独的模型层或显式设备实现。
- [CPU 对照测试](../tests/snn_flex_control.rs)覆盖逐位置停止、无效索引和梯度。[Vulkan 对照测试](../crates/xiyiml-gpu/tests/flex_control.rs)覆盖动态次数、跨块反传和二阶方向导数。

## 如何选用

- `FlexSn::callback` 是单输入、单输出版本。`callback_core` 对应 `from_core` 的多通道接口。两个构造器都返回 `PortableFlex`，可复用时间布局、显式状态和 GPU `spike_tape()`。跨调用反传见 [GPU 测试](../crates/xiyiml-gpu/tests/flex_callback.rs)。
- 宏要求首参数写成 `x: &Tensor` 或 `[x, y]: [&Tensor; 2]` 一类的形式。复用辅助函数时可直接写 `fn helper<T: FlexTensor>(x: &T) -> Result<T>`，从 `xiyiml::snn::flex` 导入 `FlexTensor`。已有编译好的函数指针无法恢复为表达式，需要在函数定义处使用宏或改为泛型。
- 支持四则运算、标量缩放与加法、常用激活函数和初等函数、最小值、最大值、截断、替代梯度与多级发放。`softplus` 目前要求 `(1., 20.)`。见[完整方法](../src/snn/flex/portable/callback.rs)。
- 数值条件使用 `u.where_positive(&yes, &no)?`，或在宏内写 `Tensor::where_cond(&x.gt(y)?, &yes, &no)?`。两条分支的表达式都会构造。比较结果不能读成 Rust 布尔值。
- 符号参数没有主机数据、具体形状或存储。若编译器提示找不到 `item()`、`data()` 或 `shape()`，先检查能否用上面的逐元素条件或局部状态数组处理。需要读取主机数值、跨元素归约、无界循环或动态分配时，可继续使用 CPU `FlexSn::new` 或 `from_core`。仅需推理时可用 `gpu.hybrid(&model)?`，通过 `cpu_layers()` 核对回退位置。含 CPU 回退的模型不支持设备训练。
- 本页 Vulkan 示例使用 F32。可移植回调支持[整图 JVP 和 HVP](snn-flex-gpu.md) 及[跨调用轨迹 HVP](snn-spike-tape.md)。

## 输入决定停止时间或张量形状

单个神经元的逐元素分支可以放进回调。不同样本需要独立决定何时停止时，把神经元作为一个步骤，由 Vulkan 循环接口管理状态。只要每步形状固定，用户无需填充到统一的总步数。

| 场景 | 接口 | 主机参与 |
| --- | --- | --- |
| 固定形状、无主机步号的逐样本推理 | `Gpu::device_masked_until` | 只录制一次，按 32 步的块重放，每块读取 8 字节状态 |
| 固定形状、希望调整块长或限制总步数 | `Gpu::device_masked_until_with` | 只录制一次，每块读取 8 字节状态 |
| 每步按分数筛掉结束的行 | `GpuRows::device_until_with` | 只录制一次，在设备上压紧有效行，每块读取 8 字节状态 |
| 需要主机步号的逐样本推理 | `Gpu::device_masked_while` | 按步录制候选计算，每个录制块读取 8 字节状态 |
| 逐样本停止并训练 | `ModelRunner::device_masked_while_vjp` 和 `device_masked_while_vjp_f64` | 按块检查结束条件，反传沿已执行步骤传递梯度 |
| 在固定形状内裁切 | `LoopRoute::window` | 可随图录制，窗口外补零 |
| 需要按实际尺寸分配张量 | `LoopRoute::window_exact` 配合 `routed_while_vjp` | 每步汇总所有精确窗口的尺寸，每轴 4 字节，共等待一次 |

停止分数为非正或 NaN 时，该样本此后保持原状态。停止的样本仍参与整批计算，使用跨样本归一化时要考虑其影响。训练接口的梯度沿保留路径传递，停止条件本身不求导。带 `schedule` 参数的接口可传 `Some(n)` 限制执行步数，或在能保证终止时传 `None` 按块推进。

精确窗口由 Vulkan 裁剪，主机根据实际尺寸分配缓冲区。重叠区域的梯度自动相加。模型需要能接受新的非空形状。任意 Rust 无界循环、动态分配和有副作用的代码仍要由主机执行。参见[可运行的测试](../crates/xiyiml-gpu/tests/device_masked_loop.rs)。

### 一次录制，按样本独立停止

当所有样本都能终止，且每步形状不变时，`device_masked_until` 会分别录制一次分数计算和循环体。两个闭包只使用可录制的设备操作，不能读取主机步号或依赖副作用。分数可以是标量，也可以是匹配所有状态张量形状前缀的浮点张量，例如 `[batch]` 对应 `[batch, features]`。以下三个样本分别执行 2、0、65 步。

```rust
use xiyiml::{Result, Tensor};
use xiyiml_gpu::Gpu;

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    let remaining = gpu.upload(&Tensor::from_f32_values(vec![2., 0., 65.], vec![3])?)?;
    let delta = gpu.upload(&Tensor::from_f32_values(vec![-1.; 3], vec![3])?)?;
    let (out, steps) = gpu.device_masked_until(
        &[&remaining],
        |s| Ok(s[0].clone()),
        |s| Ok(vec![s[0].add(&delta)?]),
    )?;
    assert_eq!(steps, 65);
    assert_eq!(out[0].to_cpu()?.data(), [0., 0., 0.]);
    Ok(())
}
```

返回步数是最长样本的实际步数。停止的样本不会在后续块重新激活。主机只在开始时安排一次初态复制。跨块的状态、条件和样本掩码都留在设备上。上例由主机读取三次块状态，共 24 字节，末尾的 `to_cpu()` 另行下载结果。

长序列可以增大块长，减少主机等待。将上例中的循环调用替换为以下代码，65 步只需读取一次 8 字节状态。每块仍会编码所有候选步骤，短序列不一定适合大块。

```rust
let schedule = xiyiml_gpu::DeviceLoop::chunked(128).with_limit(512);
let (out, steps) = gpu.device_masked_until_with(
    &[&remaining],
    schedule,
    |s| Ok(s[0].clone()),
    |s| Ok(vec![s[0].add(&delta)?]),
)?;
```

无法保证终止时，用 `with_limit` 设置总步数上限。恰好在上限处停止视为成功，达到上限仍有样本活跃则返回错误。整个批次使用同一个标量条件时，使用 `device_until_with`，条件必须为 0 或 1。

如果同一个模型可能很快停止，也可能运行很久，可把上例的调度改为 `DeviceLoop::adaptive(4, 32).with_limit(65)`。第一块只尝试 4 步。每次读取块状态后，下一块长度取初始长度加上累计已执行步数，最多 32 步，也不会越过总上限。完整运行 65 步依次使用 4、8、16、32、5 步的块，共等待 5 次。固定 4 步一块需要等待 17 次。此策略复用原有的状态读取，适用于逐样本掩码、行筛选和动态形状循环。动态形状增长过快时可能提前结束当前块。

### 在块之间暂停、继续或取消

服务需要轮流处理多个请求时，用 `bind_masked_loop` 保留每条序列的停止状态。整个批次共享一个布尔条件时，改用 `bind_device_loop`。下面沿用上例的 `remaining` 和 `delta`。

```rust
let mut run = gpu.bind_masked_loop(
    &[&remaining],
    xiyiml_gpu::DeviceLoop::adaptive(4, 32),
    |s| Ok(s[0].clone()),
    |s| Ok(vec![s[0].add(&delta)?]),
)?;
let done = run.advance()?;
assert!(!done);
assert_eq!(run.steps(), 4);
// 此处可以转去处理其他请求，或 drop(run) 取消后续工作。
let (out, steps) = run.finish()?;
assert_eq!(steps, 65);
```

每次 `advance` 最多执行一块，读回 8 字节状态，返回 `true` 即已停止。`steps` 读取本地计数。第一次推进时才复制初态，之后复用设备状态。每块结束前已经计算下一次条件，因此暂停时应保持闭包引用的模型参数不变。`finish` 会一直推进到结束。对可能永不停止的条件请逐块推进并自行取消，或用 `with_limit` 限制总步数。取消只影响后续块。不能在另一次 GPU 录制内推进。

形状变化的 `device_dynamic_while` 会在各块之间复用状态缓冲区。预估下一步所需的状态显存时，交换位置的张量和共享底层存储的视图只计一次。每块新增的状态缓冲区累计达到 16 MiB，或当前状态达到块初始大小的四倍时，下一个候选步留到下一块。这是提前结束录制的阈值，单步分配可能超过阈值，训练保存的激活和中间量另计。

若下一步只关心活跃样本，可以把上例的 `remaining` 包装成 `GpuRows`。每次走完一步，返回更新后的值和每行的保留分数。以下代码只保留剩余步数为正的行，直到没有活跃行为止。

```rust
let rows = xiyiml_gpu::GpuRows::new(&remaining)?;
let (out, steps) = rows.device_until_with(
    xiyiml_gpu::DeviceLoop::chunked(128).with_limit(512),
    |rows| rows.more_than(0),
    |values| {
        let next = values.add(&delta)?;
        Ok((next.clone(), next))
    },
)?;
assert_eq!(steps, 65);
```

筛选会保持有效行的相对顺序，尾部补零。物理形状不变，计算仍覆盖整块容量，适用于各行独立的模型。筛选会改变行下标，需要保持原始样本位置时用掩码循环。详见[筛选与循环测试](../crates/xiyiml-gpu/tests/device_rows.rs)。

下载筛选结果用 `rows.to_cpu()?`。容量数据与行数合计不超过 64 KiB 且能放入读回缓冲区时，一次传回计数和含补零部分的数据，CPU 只保留有效行。容量更大时先读取 4 字节的行数，再直接传回有效前缀，无需为压紧后的结果另建临时 GPU 张量。后续计算留在 GPU 上时，优先用 `more_than` 判断行数条件。

一次下载多个结果用 `GpuRows::to_cpu_many(&[&activations, &labels])?`。各路须位于同一 GPU 且精度相同，容量和特征维度可以不同。所有数据和动态计数合计不超过 64 KiB 时只等待一次。较大批次先合并读取所有动态计数，再按读回缓冲区容量分组传回有效数据。返回的 CPU 张量按输入顺序排列，空结果保留形如 `[0, features]` 的形状。每次调用都会重新获取动态行数，可以直接用于重放后的结果。

### 只为选中的行分配结果

若每行特征较宽、只有少数样本保留，可直接使用 `filter_exact`，省去按原容量分配的带填充输出和随后复制有效前缀的步骤。以下示例沿用上面的输入，取出剩余步数大于零的行。

```rust
let rows = xiyiml_gpu::GpuRows::new(&remaining)?;
if let Some(active) = rows.filter_exact(&remaining, Some(2))? {
    assert_eq!(active.shape(), [2]);
    assert_eq!(active.to_cpu()?.data(), [2., 65.]);
}
```

GPU 计算保留位置，主机只等待一次，读回 4 字节计数后分配输出。超出 `Some(2)` 的行数预算时，在分配输出前报错。传 `None` 不另设上限。空结果返回 `None`。输入和按容量计算的行索引仍需显存。录制或重放时请使用 `rows.filter(&scores)?`，让行数留在设备端。两种筛选方式在容量不超过 128 行时均由首个工作组完成计数，无需另行扫描块间偏移。

有多路独立输入时，用 `GpuRows::filter_exact_many` 合并计数读取。每项是一对行数据和分数，容量与尾部维度可以不同，但必须使用同一 GPU 上的同一种浮点类型。下面两路共用 4096 行预算，一次等待共传回 8 字节。所有非空结果的搬运指令一起提交。返回顺序与请求一致，空结果占用一个 `None` 位置。

```rust
let active = xiyiml_gpu::GpuRows::filter_exact_many(
    &[(&left_rows, &left_scores), (&right_rows, &right_scores)],
    Some(4096),
)?;
```

### 把已有动态结果转成精确形状

如果设备循环或筛选已返回多份 `GpuRows`，可以一起取出有效前缀，无需再次筛选。以下两路共用 4096 行预算，结果依次对应输入，空结果保留为 `None`。

```rust
let dense = xiyiml_gpu::GpuRows::materialize_many(
    &[&left_rows, &right_rows],
    Some(4096),
)?;
```

已知全部有效的输入计入总预算，直接共享缓冲区。只有动态行数需要读回，每路 4 字节，所有动态输入共用一次等待。超出预算时不会分配输出。参见[行筛选与压紧测试](../crates/xiyiml-gpu/tests/device_rows.rs)。

多轴裁剪可以直接用 `GpuWindow::crop_exact_many`。每项按输入、可选起点、长度的顺序提供。下面从三维张量 `features` 中裁剪一块，从一维张量 `scores` 中取前缀。起点和长度是设备张量，每个轴一个数值。两路输入共等待一次，只下载 16 字节尺寸，共用 65536 个**元素**的输出预算。

```rust
let crops = xiyiml_gpu::GpuWindow::crop_exact_many(
    &[
        (&features, Some(&starts), &lengths),
        (&scores, None, &score_length),
    ],
    Some(65536),
)?;
```

尺寸先裁剪到输入范围，再检查总预算，最后直接按实际形状分配输出。空窗口对应 `None`。参见[多轴裁剪测试](../crates/xiyiml-gpu/tests/device_windows.rs)。

两种接口都允许传 `None` 取消额外的总量限制。一次调用里的张量须位于同一 GPU，且精度相同。需要读回计数或尺寸时，在录制之外调用。要在录制中保留动态形状，继续使用 `GpuRows::filter` 或 `GpuWindow::new`。

### 按设备给出的秩和轴长精确分配

设备循环或重放同时产生多路 `GpuWindow`，并用张量决定输出的秩和各轴长度时，可以在录制结束后一次处理所有窗口。

```rust
// features 和 logits 是 GpuWindow。feature_dims 和 logit_dims 是一维 GpuRows。
let outputs = xiyiml_gpu::GpuWindow::materialize_as_many(
    &[(&features, &feature_dims), (&logits, &logit_dims)],
    Some(65_536),
)?;
```

每个维度向量的有效行数决定输出的秩。有效部分允许一个 `-1` 自动推导轴长。标量使用空的有效维度向量。所有窗口在同一 GPU 上并使用相同精度，维度向量可单独选择 F32 或 F64。返回顺序与输入一致，空窗口返回 `None`。示例将两路输出合计限制在 65,536 个元素以内，传 `None` 取消额外预算。

一次主机等待收集每个窗口的轴长、维度向量以及未知的秩。已知完整的维度向量省去 4 字节计数读回。全部形状和预算校验通过后，主机按实际大小分配需要复制的缓冲区，并将复制合并提交。非连续窗口直接从已裁剪的内容收集，不再为每个结果分配临时计数缓冲区。

与单路 `materialize_as` 一样，恰好占满容量的窗口共享原存储。若重放将覆盖这块存储，应在再次重放前用完共享视图。部分窗口使用独立存储。Vulkan 物理缓冲区仍由主机创建。只需在设备上继续计算时，可保留窗口或使用 `flatten`，避免此次读回。

### 按每个样本的实际长度压紧序列

已知批次上限、希望避免逐步读取形状时，用 `GpuSegments::prefix(&lengths, steps)?` 构建可复用的设备端区间。`lengths` 是形状为 `[batch]` 的 GPU 浮点张量。`plan.pack(&x)?` 接受 `[batch, steps, ..features]`，返回的 `padded()` 在总行预算内按批次顺序存放有效行，空余处补零。`plan.unpack(&dy)?` 将上游梯度放回原位置。激活、标签和梯度可共享同一个区间计划。

如需限制显存，使用 `GpuSegments::new(&lengths, steps, Some(&starts), Some(capacity))?`。总行数超过预算时会截断，应检查设备上的 `plan.truncated()`。在录制闭包内构建计划可以让每次重放使用最新的起点和长度。`row_count()` 和 `materialize()` 才需要主机读回行数。见[动态行分配测试](../crates/xiyiml-gpu/tests/device_segments.rs)。

若长度变化很大且不能截断，使用 `GpuSegments::exact`。Vulkan 计算裁剪后的区间和偏移，主机等待一次，仅读回 4 字节的计数。随后每个 `pack` 直接分配实际行数，避免先创建 `batch * steps` 行的中间张量。示例中最多允许 4096 行，超出时在分配数据之前报错。最后一个参数传 `None` 可取消用户行数上限。

```rust
if let Some(plan) = GpuSegments::exact(&lengths, steps, None, Some(4096))? {
    let rows = plan.pack(&x)?;
    assert_eq!(rows.padded().shape()[0], plan.capacity());
}
```

全部为空时返回 `None`。精确计划保存调用时的区间快照，需要在录制之外创建，长度改变后重新构建。`plan.capacity()` 直接给出有效行数。通过精确计划打包或通过 `GpuRows::new` 创建的行，调用 `row_count()` 和 `materialize()` 时无需再同步。经过筛选后行数可能变化，这两个方法会重新读取设备计数。

多路输入的长度不同，可以用 `exact_many` 一次为所有输入确定实际容量。下面两组的批量大小和时间长度可各不相同，使用同一 GPU 上的同一浮点类型。两组共用 4096 行预算，只需一次等待，共传回 8 字节。

```rust
let plans = xiyiml_gpu::GpuSegments::exact_many(
    &[
        (&audio_lengths, audio_steps, Some(&audio_starts)),
        (&event_lengths, event_steps, None),
    ],
    Some(4096),
)?;
if let Some(events) = &plans[1] {
    let rows = events.pack(&event_values)?;
    assert_eq!(rows.row_count()?, events.capacity());
}
```

结果与输入顺序一致，空组保留原位并返回 `None`。超出总预算时整次请求报错。预算按行计算，实际字节数还取决于特征维度及数据类型。物理缓冲区由主机分配，受设备单缓冲区大小限制。
