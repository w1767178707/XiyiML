# 在 XiyiML 和 PyTorch 之间交换推理图

单个 `.safetensors` 文件同时保存模型图和权重。Rust 端不需要新依赖。Python 端使用 PyTorch 和 SafeTensors。格式名为 `xiyi-v1`，适用于下表列出的前馈网络。使用 ONNX Runtime 时，先进行[双向转换 ONNX](#双向转换-onnx)中的导出步骤。

## 从 Rust 导出

```rust
use xiyiml::{DType, Result, nn::{ForwardGraph, Linear, Module}, random::Rng};

fn export() -> Result<()> {
    let projection = Linear::new(3, 4, true, &mut Rng::new(42))?;
    projection.to_dtype(DType::F32)?;
    let graph = ForwardGraph::build_multi(2, |g, inputs| {
        let a = g.apply_named(inputs[0], "project", &projection)?;
        let b = g.apply(inputs[1], &projection)?;
        let sum = g.add(a, b)?;
        let y = g.relu(sum)?;
        Ok(vec![y, g.mean_dim(y, 1, false)?])
    })?;
    graph.save_exchange("branches.safetensors")
}
```

GPU 训练后先调用 `model.sync_to_cpu()?` 再导出 CPU 图。同一个 Linear、Conv2d 或 BatchNorm2d 在图中重复调用时，归档只保留一份参数和运行统计量。输入批量无需写入文件。

从仓库根目录运行 Python，读取上面的图并使用两种批量。

```python
import torch
from tools.xiyi_graph import load_graph

model = load_graph("branches.safetensors")
with torch.inference_mode():
    for batch in (2, 7):
        x = torch.randn(batch, 3)
        features, mean = model(x, x * 0.5)
        print(features.shape, mean.shape)
```

单输出模型在 Python 中返回张量，多输出返回元组。权重注册为缓冲区，可以使用 `model.to(device)`。

## 从 PyTorch 导出

`export_graph` 用 `torch.fx.symbolic_trace` 跟踪本地模型，也可以直接接收已有的 `torch.fx.GraphModule`。跟踪会运行 Python 代码，只对自己信任的模型执行。请在跟踪前切换到评估模式，避免把训练态分支写入 FX 图。

```python
from torch import nn
from tools.xiyi_graph import export_graph

net = nn.Sequential(nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, 2)).eval()
export_graph(net, "classifier.safetensors")

images = nn.Sequential(
    nn.Conv2d(2, 4, 3, groups=2, dilation=(2, 1), padding=(2, 1)),
    nn.BatchNorm2d(4), nn.ReLU(), nn.MaxPool2d(2),
    nn.AvgPool2d(3, 2, 1, count_include_pad=False),
    nn.Flatten(), nn.Linear(16, 3),
).eval()
export_graph(images, "images.safetensors")
```

下例将函数式卷积、全局平均池化和线性分类头导出到同一份归档。输入图像可以有不同的批量、高度和宽度。

```python
import torch
from torch import nn
from torch.nn import functional as F
from tools.xiyi_graph import export_graph, load_graph

class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.head = nn.Linear(8, 4)

    def forward(self, x):
        x = F.conv2d(x, self.conv.weight, self.conv.bias, padding=1)
        x = F.adaptive_avg_pool2d(F.relu(x), 1).flatten(1)
        return F.linear(x, self.head.weight, self.head.bias)

net = Classifier().eval()
export_graph(torch.fx.symbolic_trace(net), "fx.safetensors")
restored = load_graph("fx.safetensors")
with torch.inference_mode():
    for shape in [(1, 3, 24, 24), (5, 3, 32, 40)]:
        x = torch.randn(shape)
        torch.testing.assert_close(restored(x), net(x))
```

### 直接转换 torch.export.ExportedProgram

已有 `torch.export.export` 生成的静态推理图时，将程序对象本身传给 `export_graph`。转换器使用 `program.module(check_guards=False)` 恢复注册参数和缓冲区，再按明确的 ATen 操作及重载转换。只使用可信的本地程序。

```python
import torch
from torch import nn
from tools.xiyi_graph import export_graph, load_graph

net = nn.Sequential(
    nn.Conv2d(2, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(),
    nn.MaxPool2d(2), nn.AvgPool2d(2), nn.Flatten(), nn.Linear(16, 3),
).eval()
x = torch.randn(3, 2, 8, 8)
program = torch.export.export(net, (x,))
export_graph(program, "static.safetensors")
with torch.inference_mode():
    restored = load_graph("static.safetensors")
    torch.testing.assert_close(restored(x), program.module()(x))
```

**部署时只使用原导出签名。** `xiyi-v1` 不保存 PyTorch 的输入守卫或范围断言。上例的调用方须确保输入是形状 `[3, 2, 8, 8]` 的 F32 张量，并保持原导出的布局和调用顺序。即使归档能在另一批量上执行，也没有验证它满足原程序约束。需要其他形状时，应重新导出并对照结果。

支持的静态子集包括矩阵权重的 Linear、NCHW Conv2d、评估态仿射 BatchNorm2d、仿射 GroupNorm、带缩放参数的 LayerNorm 和 RMSNorm、下表中的固定二维池化与全局平均池化、独立填充、上下三角提取、常用激活、分支、双张量拼接、形状变换和单轴归约。输入按位置传入，各维度必须为正整数，输入和中间张量统一采用 F32 或 F64。输出为一个张量或至少两个张量组成的扁平元组。转换时会拒绝动态维度、关键字或嵌套输入、字典输出、训练态 Dropout、输入或缓冲区写入以及未映射的 ATen 重载。对程序进行算子分解可能产生不同重载，须重新检查。转换不保留 Python 钩子、训练状态或输出间的存储别名关系。

## 双向转换 ONNX

`tools/xiyi_onnx.py` 在 Python 端转换模型文件。Rust 用 `GraphArchive` 加载静态图，用 `SequenceArchive` 加载运行时循环。转换依赖 `onnx`、NumPy、PyTorch 和 SafeTensors。下面以两个形状均为 `[N,3]` 的 F32 输入为例，顺序与导出时一致。导出检查图结构与权重，转换成功后才替换目标文件。

```sh
python -m pip install onnx numpy torch safetensors
python tools/xiyi_onnx.py branches.safetensors branches.onnx --shape N,3 --shape N,3
python tools/xiyi_onnx.py branches.onnx restored.safetensors
```

Python 入口为 `from tools.xiyi_onnx import export_onnx, import_onnx`。每个输入都要给出一组维度。正整数表示固定维度，名称表示动态维度。含参数的图默认沿用权重精度，无权重时默认 F32。若输入为双精度且无权重，指定 `--dtype float64` 或 `dtype=torch.float64`。在生成的 ONNX 文件里，输入依次命名为 `x0`、`x1`，输出按 `output0`、`output1` 排列。对于静态 ONNX 导入，请按原 ONNX 的浮点输入顺序调用 Rust 模型。静态 SafeTensors 图不会记录所有 ONNX 形状约束，调用方仍需遵守原模型签名。

导出默认生成标准域 opset 20。GroupNorm 归档导出使用 opset 21，含 RMSNorm 时使用 opset 23。导入接受 opset 13～24 中已映射的推理算子，要求浮点输入与权重统一为 F32 或 F64，单文件上限 256 MiB。常用映射如下。

| 范围 | 支持和限制 |
| --- | --- |
| 稠密层 | 固定权重 Gemm，矩阵乘法和相邻的一维偏置加法，双输入 MatMul，显式输出的双矩阵 Einsum（如 `ij,kj->ik`、`...ij,...jk->...ik`，支持共享批量前缀和末两维转置），常量标量仿射运算 |
| 归一化 | LayerNormalization 和 RMSNormalization 支持 F32 输入和累加，缩放参数覆盖从 axis 到末轴的完整形状。LayerNormalization 可省略偏置，仅支持主输出。MeanVarianceNormalization 支持互不重复的归约轴。InstanceNormalization 和 opset 21 及以上的 F32 GroupNormalization 通过 GroupNorm 执行，需要固定逐通道缩放与偏置，以及每组跨批合计至少两个元素 |
| 卷积与归一化 | 分组 Conv 支持 NCL、NCHW，对称或非对称零填充及 VALID、SAME_UPPER、SAME_LOWER。SAME 模式中步幅大于 1 的轴须能从图输入确定长度。推理态 BatchNormalization 支持 NC、NCL 和 NCHW。LRN 支持 NCHW 和 1～129 的奇数通道窗口 |
| 反卷积 | ConvTranspose 支持 NCL 或 NCHW、固定权重、可选偏置、分组、步幅、膨胀、非对称显式填充或 VALID、output_padding。支持 SAME_UPPER、SAME_LOWER 及固定输入空间轴上的 output_shape 覆盖。自动推导的裁剪总量须非负 |
| 池化与图像变换 | MaxPool、AveragePool、LpPool 支持 NCL 和 NCHW，要求对称填充、单位膨胀及向下取整。GlobalAveragePool、GlobalMaxPool 和 GlobalLpPool 使用全部空间轴。Lp 指数为 [1, 2²⁴) 内的整数，局部 Lp 采用包含填充的平均池化再乘窗口面积。全局 Lp 支持一个或多个空间轴。SpaceToDepth 和 DepthToSpace 支持 NCHW 图输入、动态批量、固定通道和空间尺寸，支持 DCR 与 CRD 排列 |
| 激活与数学 | ReLU、Tanh、Sigmoid、精确 GELU、Softmax、LogSoftmax、Hardmax（有限浮点值，最大值并列时取第一次出现的位置）、四则、Min、Max、Sum、Mean、LeakyRelu、HardSigmoid、HardSwish、Softplus、Mish、Softsign、Elu、Selu、正 alpha 的 Celu、ThresholdedRelu、非负阈值的 Shrink、标量或输入斜率的 PRelu、L1/L2 的 LpNormalization、具有两个有限标量边界的 Clip、常量标量指数 Pow、Abs、Neg、Floor、Ceil、Round、Sign、Exp、Log、Sqrt、Reciprocal、Erf、三角及双曲函数。SiLU 导出为 Sigmoid 加 Mul |
| 形状与归约 | Concat、Transpose、可映射的 Flatten、静态目标 Reshape 和 `[0, …, 0, -1]` 尾轴展平、显式轴 Squeeze 和 Unsqueeze、静态整型向量参数的 Split / Slice / Expand / Tile、CumSum 允许正向或反向、包含或排除当项、ReduceSum、ReduceMean、ReduceMax、ReduceMin、ReduceLogSumExp、ReduceL1、ReduceL2、ReduceSumSquare、ReduceLogSum |
| 索引 | Gather、GatherElements 和 GatherND 支持常量 Int64 多维索引。GatherND 设置 `batch_dims` 时，输入前导维度须与索引匹配。Compress 支持常量布尔向量，有轴时要求该轴长度已知，省略轴时要求所有输入维度固定。这些操作转换为选择与拼接，复用相同的坐标前缀，适合小型索引表，不支持空输出 |
| 填充与三角矩阵 | Pad 使用固定边界与可选常量轴，支持 constant、edge、reflect、wrap。非恒定模式仅处理秩为 2～5、保留一或两个起始轴的至多三个尾轴，裁剪需另用 Slice。Trilu 支持上下三角及固定整数偏移 |
| 序列 | ReverseSequence 支持静态 Int64 长度向量，批量和时间轴可分别取第 0、1 轴或对调。图输入的时间轴长度须固定，各序列只翻转有效前缀，保留填充尾部。导出时须在 `input_shapes` 中保留批量和时间长度 |
| 控制流 | 有限浮点 Greater、Less、GreaterOrEqual、LessOrEqual、Equal，布尔 And、Or、Not、Xor，比较掩码 Cast 到图的浮点精度，保持浮点精度的 Cast 和 CastLike，按比较结果选择两个浮点值的 Where、If、静态或运行时 Loop 与 Scan。实际转换条件见下文 |
| 限制 | 自定义域、外部权重文件、稀疏初始化器、动态权重以及未映射节点会返回错误。仅在可信来源的模型上执行推理，并控制输入尺寸 |

Resize 可以使用一至三个空间轴的固定输出尺寸，也可对固定空间尺寸的模型输入指定常量缩放比例，比例乘输入尺寸须为正整数。不得改变批量与通道数。只指定空间轴的 `sizes` 时可以保留动态批量。指定全部轴的 `sizes` 会同时校验批量和通道数。

| ONNX Resize | 坐标与舍入 |
| --- | --- |
| nearest | `asymmetric` 配合 `floor`，或 `half_pixel` 配合 `round_prefer_ceil` |
| linear | 一维线性、二维双线性、三维三线性，支持 `half_pixel`、`align_corners` |
| cubic | 二维双三次，系数 −0.75，支持 `half_pixel`、`align_corners` |

默认的最近邻组合 `half_pixel` 与 `round_prefer_floor` 要求各空间轴输入尺寸固定，且每个输入尺寸与对应输出尺寸的比值约分后分子为奇数，例如等比例放大两倍。此条件保证不会出现两种舍入规则选择不同像素的中点。线性和双三次在所有输出空间尺寸都大于 1 时也接受 `pytorch_half_pixel`。暂不支持 ROI、抗锯齿及动态计算的缩放参数。PyTorch FX 支持以元组指定固定 `size` 的 `nn.Upsample` 和 `F.interpolate`。`torch.export` 支持相应的 ATen `.vec` 重载。

形状算子要求非空输出。Split 使用显式长度或固定输入轴上的分段数。Slice 支持固定输入轴、常量起止值和非零整数步长，允许多轴反向及间隔采样。单位正步长直接截取连续区间，其余步长按下标选择并拼接，每轴最多选取 21,845 项。CumSum 用 Int64 标量指定轴，排除当项或逆向扫描时要求输入该轴长度固定。逆向扫描先倒序再累加，最多处理 10,922 项，转换图的总节点数仍须符合归档限制。Expand 的目标维度为 1 或省略时，需能从固定输入维度确定实际广播形状。单个 Expand 输出最多 33,554,432 个元素，Tile 的重复倍数之积最多 65,536。一维卷积和池化通过插入并移除高度为 1 的轴来复用二维内核。ConvTranspose 转换时按组重排并翻转卷积核，在样本间补零，再调整边缘并做卷积。大步幅会增加中间张量占用。静态归档重新导出时保留这些显式变换。多维形状算子及算子组合的可执行示例见[ONNX 对照工具](../tools/check_onnx_runtime.py)。

### 从 torch.cond 导出并按运行时条件分发

下面的模型根据外部布尔输入选择一条路径。PyTorch 的 ONNX 导出器还需要安装 `onnxscript`。使用 `external_data=False` 将权重保存在单个文件中。

```python
import torch
from tools.xiyi_onnx import OnnxProgram, import_onnx

class Choose(torch.nn.Module):
    def forward(self, x, y, pred):
        return torch.cond(pred, lambda a, b: (a + b).relu(),
                          lambda a, b: (a - b).tanh(), (x, y))

x, y = torch.randn(3, 3), torch.randn(3, 3)
torch.onnx.export(Choose().eval(), (x, y, torch.tensor(True)), "choose.onnx",
                  dynamo=True, opset_version=20, external_data=False)
program = OnnxProgram("choose.onnx")
torch.testing.assert_close(program(x, y, True), (x + y).relu())
torch.testing.assert_close(program(x, y, False), (x - y).tanh())
import_onnx("choose.onnx", "positive.safetensors", conditions={"pred": True})
import_onnx("choose.onnx", "negative.safetensors", conditions={"pred": False})
```

`OnnxProgram` 在 Python 主机上根据布尔输入按需转换所选分支，缓存最近一次转换的图，并通过 PyTorch 执行。输入必须按原始 ONNX 签名传递，布尔输入用 Python `bool`。常量条件在转换时折叠。Rust 部署时，分别加载两份 `GraphArchive`，按相同的条件调用其中一个。也可把两个图分别绑定到 GPU。命令行指定条件可用 `--select pred=1` 或 `--select pred=0`，名称取自原 ONNX 的布尔输入。部署前应分别转换并测试每个需要的分支。

也可以让图内的标量比较结果控制 `If`。两个分支的输出必须具有相同且明确的形状。转换器计算两个分支并用 `where` 选择结果。Rust CPU 和 Vulkan 均可直接执行，Vulkan 不需要为判断条件读回标量。仅使用无副作用且对当前输入都合法的分支。要避免执行未选分支，可在主机知道条件时沿用上面的分支专用归档。

### 从 ONNX 导入 RNN、GRU、LSTM

`import_onnx(source, dest, sequence=True)` 和 `OnnxProgram(source, sequence=True)` 可将顶层的单向 RNN、GRU、LSTM 转为 Scan。权重使用常量，偏置和初始状态可省略。同一归档支持不同的非空序列长度和批大小，无需逐次展开。支持正向或反向，输入形状为 `[时间, 批量, 特征]`，输出序列形状为 `[时间, 1, 批量, 隐藏维度]`，末态为 `[1, 批量, 隐藏维度]`。省略初态时依据第一帧的批大小生成零状态，请使用有限输入。

- RNN 支持 Tanh、Relu、Sigmoid。GRU 支持 `linear_before_reset` 的两种取值。GRU 和 LSTM 的门控激活使用 ONNX 默认配置。
- 不支持双向模式、批量在前、各样本长度不同、裁剪阈值、LSTM 窥孔连接及输入遗忘门耦合。逐门映射到基础张量操作，设备端是否全程执行取决于图的可绑定性。

### 在运行时执行 Loop 和 Scan

模型中含有 [Loop](https://onnx.ai/onnx/operators/onnx__Loop.html) 或 [Scan](https://onnx.ai/onnx/operators/onnx__Scan.html) 时，可以用 `sequence=True` 保留循环。转换器将前处理、单步计算和后处理保存在同一个 SafeTensors 文件中。单个循环保留 `xiyi-seq-v1` 格式，多个循环自动使用 `xiyi-seq-v2`。步数、退出条件和各序列长度在每次调用时决定。文件遵循原始输入顺序，保留输入的固定维度、同名符号维度和控制标量的类型。无需为每种长度重新导出，也不受静态展开的 256 步限制。

假定 `loop.onnx` 的四个输入依次为两个形状为 `[N, 3]` 的 F32 状态、Int64 迭代次数和 Bool 初始条件。

```python
import torch
from tools.xiyi_graph import load_graph
from tools.xiyi_onnx import OnnxProgram, import_onnx

x, y = torch.rand(2, 3), torch.rand(2, 3)
import_onnx("loop.onnx", "sequence.safetensors", sequence=True)
model = load_graph("sequence.safetensors")
for steps in (0, 5, 300):
    result = model(x, y, steps, True)

# 也可直接读取 ONNX，在多次调用间复用单步图。
program = OnnxProgram("loop.onnx", sequence=True, max_steps=2048)
result = program(x, y, 300, True)
```

```rust
use xiyiml::{Result, Tensor, nn::SequenceArchive, no_grad};

fn predict(x: &Tensor, y: &Tensor, count: i64) -> Result<Vec<Tensor>> {
    let model = SequenceArchive::load("sequence.safetensors")?.with_max_steps(2048);
    let steps = Tensor::from_i64(vec![count], vec![])?;
    let enabled = Tensor::from_bool(vec![true], vec![])?;
    no_grad(|| model.forward_multi(&[x, y, &steps, &enabled]))
}
```

命令行用 `python tools/xiyi_onnx.py loop.onnx sequence.safetensors --sequence`。测试文件的输入按 `"0"`、`"1"` 等顺序命名，包含所有控制标量。Rust 示例的步数保护上限为 65,536，可在应用中自行设置。

```sh
cargo run --example graph_exchange -- sequence sequence.safetensors inputs.safetensors
cargo run --manifest-path crates/xiyiml-gpu/Cargo.toml --example graph_exchange_gpu -- sequence sequence.safetensors inputs.safetensors
```

- Loop 初始条件可来自布尔标量或计算图中的标量比较。顶层初始比较结果在启动前由主机读取。Loop 可读取非负次数常量、外部标量次数或省略次数。没有次数的循环须设置单次循环上限或全局步数预算。到达保护上限时，若按原图仍应继续就返回错误。有限次数和 Scan 也可选用上限，处理外部数据时建议明确设置。
- Loop 体可输出布尔常量、输入条件、浮点标量比较或迭代计数器与整数常量的直接比较作为下步条件。第一次返回假值后不再执行循环体。保留本步产生的全部输出和实际长度的历史。未执行任何一步时，历史保留固定维度，未具体化的维度与 ONNX Runtime 一样置零。
- Loop 状态维度可随步骤改变，秩须保持一致。Scan 在每次调用中要求状态形状稳定，支持多个等长输入、独立方向和轴。各历史结果的单步形状应保持一致。可以捕获上游浮点值和已支持的常量权重。状态、输入序列、历史与结果均用统一的浮点类型。暂不支持直接从动态归档重新导出 ONNX，请保留原始 ONNX 文件。
- Python 与 Rust CPU 可以对浮点状态沿实际经过的步骤求导，条件本身不求导。`no_grad` 适合推理。Vulkan 路径仅作推理，训练中的设备端循环和跨步求导见[训练接口](portable-training.md)。
- 如果只需要固定步数的单个静态图或需要再次导出 ONNX，继续使用下文的 `GraphArchive` 方案。原有归档保持可读。

#### Vulkan 常驻执行

支持 F32 归档和非空张量。一个绑定可以接收不同的循环次数、Scan 长度或批量大小。以下示例对应输入为两个浮点张量、次数和布尔标记的 Loop。

```rust
use xiyiml::{Result, Tensor, nn::SequenceArchive};
use xiyiml_gpu::{Gpu, GpuTensor};

fn execute(gpu: &Gpu, x: &Tensor, y: &Tensor, n: i64) -> Result<Vec<GpuTensor>> {
    let graph = SequenceArchive::load("sequence.safetensors")?
        .with_max_steps(4096)
        .with_step_budget(8192);
    let model = gpu.bind_sequence(&graph)?.require_device_steps(true);
    let count = Tensor::from_i64(vec![n], vec![])?;
    let enabled = Tensor::from_bool(vec![true], vec![])?;
    let result = model.forward_multi(&[x, y, &count, &enabled])?;
    assert_eq!(model.stats().host_steps, 0);
    Ok(result)
}
```

- 形状固定且次数可从输入、Scan 长度或计数器比较确定时，录制一次循环体，按每批最多 256 步编码提交。GPU 计数器负责输入取帧和历史写入，各轴可独立反向，不需要逐步同步。最终状态和历史均保留在 GPU。
- 形状固定且退出条件依赖数据时，GPU 使用间接调度停止后续计算。每批最多检查 32 步，仅读回 8 字节状态。形状变化的 Loop 或需要限制历史预分配时，按[动态设备循环](portable-training.md)分段推导候选形状。输出历史仅保留已执行步骤。
- 嵌套 Loop、Scan 在状态形状固定、各层次数可预先确定时一同录制，GPU 重放外层时也会更新内层状态。内层次数取自外层下标时，GPU 用外层计数器控制间接调度，首步执行零次。此路径要求内层没有历史输出，单步和后处理均不含循环。两种路径均无需为迭代计数下载数据。
- 当外层 Loop 使用张量判断是否继续、内层次数独立于外层下标且可预先确定时，先在设备上执行一次以确定每步工作量，再按剩余预算每批最多执行 32 次。步数预算只计入实际执行的迭代，提前退出只返回有效历史。
- 若外层次数可确定、内层使用张量判断是否继续，内层的循环体及后处理须是单段图，内层不能返回变长历史。GPU 对各次内层循环进行间接调度，累计执行步数并保留任意一次的超限错误，外层结束后仅回读一次 8 字节状态。内层未启用或次数为零时无需回读。内层上限与外层次数的乘积须能用 32 位无符号整数表示。
- 两层都使用张量判断是否继续时，固定形状、独立内层次数和上述内层图限制仍然适用。GPU 先计算一次外层，再按单步开销分批执行，每批最多 32 步。提前退出后不再写入状态或历史。除外层的分批检查，内层累计状态只需在末尾检查一次。预算统计两层实际执行的总步数。可在对照脚本中查看 `guarded_both`。
- 外层按张量条件提前退出、内层次数取自当前外层下标时，GPU 跨批次保留绝对下标，外层历史仍按各批次的本地下标写入。内层须为固定形状的单段图，无变长历史。内层可加计数器上限。预算只计算实际执行的步骤，例如未加内层上限时，外层完成 4 步，内层运行 0、1、2、3 步，总计 10 步。见对照脚本中的 `guarded_index`。
- 内层同时读取外层下标并按张量条件提前退出时，设备计数器从负的外层下标开始，每执行一步向零靠近。条件不再成立时立即置零。外层也可按张量条件退出。两层均仅计入实际执行的步数，内层退出统计在全部外层步骤完成后一次性读取。对应示例为 `index_with_exit` 和 `guarded_index_with_exit`。
- 嵌套状态变形、内嵌录制超过 8,192 步或帧索引超出 F32 精确整数范围时，外层可能由主机推进，内层仍独立选择设备路径。默认允许调度回退，需要禁止时开启 `require_device_steps(true)`。图层存在 CPU 回退时，绑定会直接拒绝。尚不支持 GPU 空历史和空张量，零步且需要返回空历史时使用 CPU。
- `model.stats()` 提供 `device_steps`、`host_steps` 和 `status_reads`。变形循环的读回次数使用同一上下文的下载量推算，并发测量时请隔离上下文。命令行示例设置环境变量 `XIYI_SEQUENCE_STATS=1` 可输出统计，使用 `graph_exchange_gpu device-sequence MODEL INPUTS` 或设置 `XIYI_REQUIRE_DEVICE_STEPS=1` 可拒绝主机调度。参见[设备验证测试](../crates/xiyiml-gpu/tests/exchange_sequence.rs)。

#### 嵌套与串联循环

同一张图可以顺序执行多段循环，循环体内部也可包含 Loop 或 Scan。每个循环只保存一份单步图。内层 Loop 可从模型输入接收独立的次数和初始条件，也可以用紧邻外层 Loop 的当前迭代下标作为次数。外层下标从零开始，首步可能不执行内层循环。若需要运行时变化的迭代次数，请将控制参数声明为 Int64 标量输入。

```python
# 示例模型的输入为 x、y、外层次数、内层初始条件、内层次数。
program = OnnxProgram("nested.onnx", sequence=True, max_steps=512, step_budget=4096)
x, y = torch.randn(3, 3), torch.randn(3, 3)
result = program(x, y, 2, True, 3)
```

`max_steps` 限制每次进入一个循环时可以运行的次数。`step_budget` 限制整次调用的总步数，包括所有内层和后续循环。外层运行两步且每步让内层运行三步，共消耗八步预算。预算在下一次调用时重新计算。加载已转换的模型可用 `model(*inputs, max_steps=512, step_budget=4096)`，Rust 中使用 `SequenceArchive::load(path)?.with_max_steps(512).with_step_budget(4096)`。超限会返回错误。

当前格式按树保存阶段，嵌套或串联深度最多 16 层。支持浮点比较生成的标量初始条件控制 Loop。若 If 的真分支仅包含一个省略初始条件的 Loop，假分支仅通过 Identity 按原顺序返回所有初始状态，且没有循环历史和分支局部初始化器，转换器会将 If 条件作为该 Loop 的初始条件。条件为假时保留全部输入状态并消耗零个内层步骤。内层初始条件可随外层状态变化，也可配合外层下标和内层张量退出条件。固定形状、无历史的这一类内层 Loop 可在 GPU 上直接判断是否执行，结束后一次检查全部子循环的步数和状态。其他任意动态分支中的 Loop 和任意浮点转整型循环次数仍不支持。混合形状的历史仍须能够沿指定轴堆叠。完整模型构造与 ONNX Runtime 对照见[动态序列验证脚本](../tools/check_onnx_runtime.py)，跨层求导及预算校验见[Rust 测试](../tests/graph_exchange.rs)。

### 展开有界 ONNX Loop

假设模型按顺序接收两个浮点状态张量 `x`、`y`，标量 Int64 输入 `steps` 和标量布尔输入 `active`。下面的例子在运行时选择步数，也可以直接导出固定五步的图。

```python
from tools.xiyi_onnx import OnnxProgram, import_onnx

program = OnnxProgram("loop.onnx")
u, v = program(x, y, 5, True)
import_onnx("loop.onnx", "five.safetensors",
            trip_counts={"steps": 5}, conditions={"active": True})
```

命令行等价写法为 `python tools/xiyi_onnx.py loop.onnx five.safetensors --count steps=5 --select active=1`。转换时折叠控制输入，Rust 推理只需传入原顺序的浮点张量。模型自带常量步数或布尔初始值时省略对应参数。

循环体可以传递多个浮点状态，按位置将各步输出同时传给下一步。步数为零或初始条件为假时返回初态。计数器和常量之间的标量比较可以在转换时求值。

若条件取决于中间张量，例如 `ReduceSum(next_state) < 22`，转换器会将每步结果写入状态，第一次退出后保留最后有效的状态。各步的状态形状必须一致。Rust CPU 和 Vulkan 直接执行展开后的图，即便提前退出也会计算剩余步骤的候选值。选择条件和更新状态留在设备内。整个流程不依赖 ONNX Runtime。

| 用法 | 执行范围 |
| --- | --- |
| 有最大次数、仅返回末状态 | 支持转换为单个归档，允许条件依赖输入值 |
| 额外返回扫描历史 | 有效步数为固定正数时可转为单个归档，按第 0 轴堆叠 |
| 运行时长度的扫描历史 | 用 `OnnxProgram`，历史须直接作为顶层模型输出。按实际步数截取前缀，支持空历史。GPU 张量截取时需同步读取长度 |
| 没有最大次数的 while 式 Loop | 静态展开路径仅支持顶层 `OnnxProgram("while.onnx", max_steps=32)`。在上限处仍活动会抛出 `ValueError`。部署到静态归档时需在原图中提供显式的最大次数 |

静态展开的每个循环允许 0～256 步，缺省次数的循环须显式给出正数上限。所有层级共享 65,536 的展开预算，计入节点、输入、初始化器和作用域捕获。循环体中的条件、计算和数据类型仍受映射表限制。

### 静态展开 ONNX Scan

`Scan` 可以同时传递多个浮点状态，沿各自指定的轴读取多个等长序列，按各输出指定的轴和方向堆叠结果。允许正向和反向相互独立，支持 1～256 步。输入可用符号长度，初始状态须来自图输入或前面计算所得的浮点张量。每步的输出形状必须稳定。

以下示例以 `x` 的第 0 轴和 `y` 的第 1 轴为时间轴，这两个轴由原 ONNX 模型声明。

```python
from tools.xiyi_onnx import OnnxProgram, import_onnx
import torch

scan = OnnxProgram("scan.onnx")
a = torch.ones(5, 3)
b = torch.ones(3, 5)
last, first, second = scan(a, b)
import_onnx("scan.onnx", "scan5.safetensors", scan_lengths={"x": 5, "y": 5})
```

命令行使用 `--scan-length x=5 --scan-length y=5`，固定长度输入可省略。直接输入给顶层 Scan 的符号长度由 `OnnxProgram` 从实际张量自动取得，长度改变时重新转换并缓存最近一次结果。Rust 归档保留长度检查，传入不匹配的序列会返回错误。重新导出 ONNX 时在 `input_shapes` 中指定相同的固定长度。重新导出保留展开后的计算，不恢复原始分支或循环结构。

### 验证转换结果

下列命令验证 ONNX Runtime、PyTorch、Rust CPU 和 Vulkan 的输出。无 Vulkan 环境时可省略 GPU 示例构建和 `--gpu-binary`。Windows 运行时使用相应的 `.exe` 路径。设置了 `CARGO_TARGET_DIR` 时将示例路径改为该目录下的 `debug/examples`。

```sh
python -m pip install onnxruntime onnxscript
cargo build --locked --example graph_exchange
cargo build --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example graph_exchange_gpu
python tools/check_onnx_interop.py --torch-export --binary target/debug/examples/graph_exchange --gpu-binary crates/xiyiml-gpu/target/debug/examples/graph_exchange_gpu
python tools/check_onnx_loop.py --binary target/debug/examples/graph_exchange --gpu-binary crates/xiyiml-gpu/target/debug/examples/graph_exchange_gpu
python tools/check_onnx_sequences.py --binary target/debug/examples/graph_exchange --gpu-binary crates/xiyiml-gpu/target/debug/examples/graph_exchange_gpu
python tools/check_onnx_runtime.py --binary target/debug/examples/graph_exchange --gpu-binary crates/xiyiml-gpu/target/debug/examples/graph_exchange_gpu
```

## 在 Rust 中加载

Rust 通过 `GraphArchive` 加载权重与图，无需重新定义网络。以下代码接受形如 `[B, 3]` 的 F32 张量。

```rust
use xiyiml::{Result, Tensor, nn::{GraphArchive, Module}, no_grad};
use xiyiml_gpu::Gpu;

fn predict(x: &Tensor, gpu: &Gpu) -> Result<(Tensor, Tensor)> {
    let model = GraphArchive::load("classifier.safetensors")?;
    let cpu = no_grad(|| model.forward(x))?;
    let device = gpu.accelerate(&model)?;
    let y = device.forward(&gpu.upload(x)?)?;
    Ok((cpu, y.to_cpu()?))
}
```

要直接通过示例执行自定义输入，可运行 `graph_exchange predict-file MODEL INPUTS`（CPU）或 `graph_exchange_gpu MODEL INPUTS`（GPU）。每个输入文件是按 `0`、`1` 等序号保存张量的 SafeTensors 文件，单输入也使用 `0`。CPU 命令可以连续传入多个输入文件，共用模型。GPU 插值首次遇到某些尺寸时会生成并上传系数表。这类模型可使用 `graph_exchange_gpu --warmup MODEL INPUTS`，每组输入先预热一次以填充缓存。预热期间也不允许主机读回，随后正式推理仍需满足零传输检查。

图像模型将路径改为 `images.safetensors`，输入使用形如 `[B, 2, 8, 8]` 的 F32 张量。多输入或多输出模型使用 `model.forward_multi(&[&x, &y])?`。若需重复执行 CPU 推理，可提前调用 `model.graph()` 缓存借用图。GPU 端把加载、编译与权重上传放在推理循环外。实际支持的秩、布局和数据类型还受所用设备算子限制。

## 支持范围与文件校验

| 类型 | 操作与限制 |
| --- | --- |
| 线性层 | Linear，权重布局 `[out, in]`，偏置可选。CPU 使用 F32 或 F64，GPU 使用 F32 |
| 卷积 | Conv2d，输入 NCHW，权重 `[out, in/groups, kh, kw]`，支持分组、空洞、显式对称零填充及可选偏置 |
| 归一化 | GroupNorm 支持固定组数、逐通道缩放与偏置。LayerNorm 和 RMSNorm 支持一维或多维尾轴与缩放参数。LayerNorm 可选偏置。BatchNorm2d 仅限评估态，要求仿射参数、运行均值和方差。保存 epsilon，不保存训练计数器或动量 |
| 池化 | MaxPool2d 和 AvgPool2d 采用向下取整的输出尺寸。最大池化仅支持 dilation=1 且不返回索引。平均池化支持 count_include_pad，不支持 divisor_override |
| 激活 | ReLU、Sigmoid、Tanh、SiLU、精确 GELU、Identity、指定非负轴的 Softmax 和 LogSoftmax |
| 运算 | Add、Sub、Mul、Div、Matmul、Minimum、Maximum、标量仿射、单轴归约、CumSum、按正值掩码选择的 Where 和上文列出的数学函数 |
| 形状 | Transpose、Permute、Reshape、Flatten、两个输入的 Concat、Select、Narrow、Expand、Tile、Squeeze、Unsqueeze、固定维度检查。Reshape 可用一个 `-1` 推断维度 |
| 填充 | `F.pad`、常量和零填充、镜像填充、边界复制与循环填充模块，参数须静态可得 |
| 三角矩阵 | `torch.tril` 和 `torch.triu` 及对应的张量方法，支持固定偏移量 |
| 拓扑 | 有序的多个输入、分支、复用同一层、多个输出及重复输出 |

Python 导出器只转换能静态识别的 FX 节点。新增的 `xiyi-v1` 节点需要使用支持这些节点的源码加载器。旧归档仍可加载。

- `F.linear` 和 `F.conv2d` 的权重、偏置须来自注册参数或缓冲区。线性权重须为二维矩阵。模块和函数复用相同权重、偏置及配置时，归档只保存一份参数。动态传入或计算生成的权重不支持导出。
- `F.max_pool2d` 和 `F.avg_pool2d` 与模块形式遵守相同限制。`nn.AdaptiveAvgPool2d(1)` 和对应函数形式支持目标尺寸 `1` 或 `(1, 1)`，拆成两个保留维度的空间均值。归约顺序可能带来浮点舍入差异。
- 评估态非原地 `Dropout` 和 `Dropout2d` 及其函数形式会转为恒等操作。函数形式须指定 `training=False` 或在跟踪时传入为假的 `self.training`。

BatchNorm2d 请使用 `torch.nn` 模块。示例见[双向验证程序](../tools/check_graph_interop.py)。FX 和 ATen 直接导出时只能处理静态拓扑。支持的动态条件可通过 ONNX 路径转换。无法展开为已支持节点的自定义层、训练态 Dropout、优化器状态与训练进度仍不在交换范围内。只交换权重时可使用 SafeTensors 检查点。

元数据 `xiyiml.graph` 是按行排列的 ASCII 文本。第一行写版本和输入数，操作按定义顺序占用后续槽位，末行给出输出编号。下面的示例计算 `relu(linear(input0) + input1)`，两次返回同一激活值。

```text
xiyi-v1 2
linear 0 project 3 4 1
add 2 1
relu 3
outputs 4 4
```

`linear` 的参数依次为输入编号、权重前缀、输入宽度、输出宽度和偏置标记。示例需要 `project.weight` 和 `project.bias`。前缀只能包含英文字母、数字、下划线和连字符，最多 256 个字符。

卷积网络的操作格式如下。每一对空间参数均按高、宽排列。核、步幅和空洞率各为 1 至 4096，单边填充为 0 至 64，池化时还不得超过核尺寸的一半。批归一化最多 65,536 个通道，`eps` 在权重精度下必须为有限正数，`running_var` 必须非负。标记值只能为 0 或 1。

```text
conv2d input key in_channels out_channels bias groups kh kw sh sw ph pw dh dw
batch_norm2d input key channels eps
group_norm input key groups eps
resize input mode align_corners output_size...
pad input mode value left right [top bottom ...]
tril input diagonal
triu input diagonal
layer_norm input key bias eps
rms_norm input key 0 eps
max_pool2d input kh kw sh sw ph pw
avg_pool2d input kh kw sh sw ph pw count_include_pad
```

`pad` 从末轴向前记录各轴的起止边界，最多 32 对，单边绝对值不超过 4096。各轴的正向填充量之和分别加一后相乘，结果不得超过 1,048,576。仅 `constant` 可设置非零填充值，`reflect`、`replicate` 和 `circular` 仍受输入形状限制。`tril` 与 `triu` 提取末两个轴的下三角与上三角，偏移量 0 表示包含主对角线。

`resize` 记录插值模式、角点对齐标记与输出空间尺寸。模式为 `nearest`、`nearest-exact`、`linear`、`bilinear`、`trilinear` 或 `bicubic`。最近邻的角点对齐标记为 0。空间尺寸的乘积最多为 33,554,432。

GroupNorm 的 `key.weight` 与 `key.bias` 均为长度等于通道数的向量，组数必须为通道数的正因数。LayerNorm 和 RMSNorm 根据 `key.weight` 的形状确定末尾归一化维度，`eps` 须为有限正数。LayerNorm 启用偏置时还需要同形状、同精度的 `key.bias`。RMSNorm 使用默认精度时，保存当前权重精度对应的 epsilon。

BatchNorm2d 使用 `key.weight`、`key.bias`、`key.running_mean` 和 `key.running_var`。重用同一前缀时必须使用相同的操作和参数。加载时会检查连续卷积、池化、激活和归一化层之间能静态推断的通道数。

加载路径不接收 pickle，也不执行归档中的代码。读入时校验版本、槽位引用、操作白名单、参数数量、显式维度、权重形状、有限值和多余权重。Rust 复用 SafeTensors 默认限制，包括 256 MiB 文件上限和 32 Mi 个权重元素上限。输入与操作合计最多 65,536 个槽位。输入相关的形状检查在执行时完成。文件大小不能约束矩阵乘法或广播产生的中间张量，执行外部模型前仍需检查资源需求。

## 本地复现

```sh
cargo test --locked --offline --test graph_exchange
cargo build --locked --offline --example graph_exchange
python -B tools/check_graph_interop.py target/debug/examples/graph_exchange
```

若有支持计算的 Vulkan 设备，可额外运行下列命令，直接对照 PyTorch 与两端导出归档在 XiyiML GPU 上的结果。

```sh
cargo build --locked --offline --manifest-path crates/xiyiml-gpu/Cargo.toml --example graph_exchange_gpu
python -B tools/check_graph_interop.py target/debug/examples/graph_exchange --gpu-binary crates/xiyiml-gpu/target/debug/examples/graph_exchange_gpu
cargo test --locked --offline --manifest-path crates/xiyiml-gpu/Cargo.toml --test graph_exchange -- --ignored
```

Windows 的示例程序路径需加 `.exe`。若设置了 `CARGO_TARGET_DIR`，两个示例均位于该目录的 `debug/examples` 下。验证程序使用批量 1、3、7 检查普通 FX 和 Rust 归档。另用固定批量 3 验证七个 `ExportedProgram`，覆盖共享线性层、多分支、多输出、分组空洞卷积、评估态批归一化、GroupNorm、LayerNorm、RMSNorm、插值、填充、上下三角提取、池化和展平。拒绝用例同时检查已存在的归档保持不变。GPU 程序复用已编译模型，要求前向阶段没有 CPU 回退、设备上传、下载或同步等待。输入上传和最后的结果读取在该检查区间外。以上是数值与执行路径检查，不能据此推断吞吐量。
