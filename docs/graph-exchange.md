# 在 XiyiML 和 PyTorch 之间交换推理图

单个 `.safetensors` 文件同时保存模型图和权重。Rust 端不需要新依赖。Python 端使用 PyTorch 和 SafeTensors。格式名为 `xiyi-v1`，适用于下表列出的前馈网络。它采用自定义的图描述，不能直接交给 ONNX Runtime。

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

`export_graph` 用 `torch.fx.symbolic_trace` 跟踪本地模型。跟踪会运行 Python 代码，只对自己信任的模型执行。导出前应切换到评估模式。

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

图像模型将路径改为 `images.safetensors`，输入使用形如 `[B, 2, 8, 8]` 的 F32 张量。多输入或多输出模型使用 `model.forward_multi(&[&x, &y])?`。若需重复执行 CPU 推理，可提前调用 `model.graph()` 缓存借用图。GPU 端把加载、编译与权重上传放在推理循环外。实际支持的秩、布局和数据类型还受所用设备算子限制。

## 支持范围与文件校验

| 类型 | 操作与限制 |
| --- | --- |
| 线性层 | Linear，权重布局 `[out, in]`，偏置可选。CPU 使用 F32 或 F64，GPU 使用 F32 |
| 卷积 | Conv2d，输入 NCHW，权重 `[out, in/groups, kh, kw]`，支持分组、空洞、显式对称零填充及可选偏置 |
| 归一化 | BatchNorm2d 仅限评估态，要求仿射参数、运行均值和方差。保存 epsilon，不保存训练计数器或动量 |
| 池化 | MaxPool2d 和 AvgPool2d 采用向下取整的输出尺寸。最大池化仅支持 dilation=1 且不返回索引。平均池化支持 count_include_pad，不支持 divisor_override |
| 激活 | ReLU、Sigmoid、Tanh、SiLU、精确 GELU、Identity、指定非负轴的 Softmax |
| 运算 | Add、Sub、Mul、Div、Matmul、标量仿射、指定单轴的 Sum 与 Mean |
| 形状 | Transpose、Permute、Reshape、Flatten、两个输入的 Concat。Reshape 可用一个 `-1` 推断维度 |
| 拓扑 | 有序的多个输入、分支、复用同一层、多个输出及重复输出 |

Python 导出器只转换能静态识别的 FX 节点。卷积、池化和 BatchNorm2d 请使用 `torch.nn` 模块。示例见[双向验证程序](../tools/check_graph_interop.py)。负轴只用于 Flatten 和归约。输入相关控制流、任意自定义层、循环展开、Dropout、优化器状态与训练进度均不在首版格式内。只交换已有模型的权重时仍可使用原有的 SafeTensors 检查点。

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
max_pool2d input kh kw sh sw ph pw
avg_pool2d input kh kw sh sw ph pw count_include_pad
```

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

Windows 的示例程序路径需加 `.exe`。若设置了 `CARGO_TARGET_DIR`，两个示例均位于该目录的 `debug/examples` 下。验证程序使用批量 1、3、7，检查共享线性层、多分支、多输出、分组空洞卷积、评估态归一化、两种池化和展平，同时检查异常文件能否在加载阶段被拒绝。GPU 程序复用已编译模型，要求前向阶段没有 CPU 回退、设备上传、下载或同步等待。输入上传和最后的结果读取在该检查区间外。以上是数值与执行路径检查，不能据此推断吞吐量。
