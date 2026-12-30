# 希夷（XiyiML）v0.1.7-alpha

**简体中文** · [English](https://github.com/w1767178707/XiyiML/blob/v0.1.7-alpha/README.en.md) · [项目主页](https://w1767178707.github.io/XiyiML/) · [发行文件](https://github.com/w1767178707/XiyiML/releases/tag/v0.1.7-alpha) · [crates.io](https://crates.io/crates/xiyiml/0.1.7-alpha) · [API](https://docs.rs/xiyiml/0.1.7-alpha/xiyiml/)

希夷是一个用 Rust 构建的神经网络研究框架。常规神经网络（ANN）和脉冲神经网络（SNN）共用张量、自动求导、训练接口和 SafeTensors 权重格式。默认 CPU 库不依赖第三方 crate，禁止使用 `unsafe`。

**v0.1.7-alpha 新增**　可以按设备能力选择 Vulkan GPU，在脉冲模拟的计算块之间暂停和继续，或让不同样本在各自满足条件时停止。本版还修正了支持 F64 的 GPU 上连续时间 Izhikevich 神经元的积分、复位与梯度计算。

[crates.io 上的 CPU 库](https://crates.io/crates/xiyiml/0.1.7-alpha)包含多区室 Hodgkin–Huxley（HH）神经元。需要 Vulkan 扩展、CLI 或 GPU 示例时，请下载[完整源码](https://github.com/w1767178707/XiyiML/releases/download/v0.1.7-alpha/xiyiml-0.1.7-alpha-source.zip)。

| 你的目标 | 从这里开始 |
| --- | --- |
| 第一次训练模型 | 用随包的手写数字完成下方的离线去噪示例 |
| 查看权重或创建工程 | 用 Windows 或 Linux 命令行工具（CLI）运行[手写数字分类](https://github.com/w1767178707/XiyiML/blob/v0.1.7-alpha/tutorials/semeion/README.md)或[服饰分类](https://github.com/w1767178707/XiyiML/blob/v0.1.7-alpha/tutorials/fashion-mnist/README.md) |
| 在 Rust 应用中定义网络 | [CPU 算子](docs/ann-operators.md) · [脉冲网络](docs/snn.md) · [模型与数据集](docs/datasets.md) |
| 在 CPU 和 GPU 上训练自定义模型 | [多输入输出与求导](docs/portable-training.md) · [脉冲模型](docs/snn-gpu-graphs.md) · [设备限制](docs/gpu-coverage.md) |
| 拟合多区室 HH 模型 | [树突形态与突触](docs/snn.md#hh-cable) · [在 CPU 或 GPU 上拟合电压记录](docs/gpu.md#hh-cable-training) |
| 运行自定义脉冲神经元 | [Rust 回调与设备循环](docs/snn-flex-callback.md) · [F16 和 BF16 紧凑训练](docs/gpu-precision.md) · [核对设备输出记录](docs/snn-hardware.md#逐帧核对外部设备输出) |
| 处理 GPU 张量 | [异步读回](docs/portable-training.md#分开提交计算和读取结果) · [动态窗口](docs/portable-training.md#按设备张量决定多轴窗口) · [验证训练设备](docs/distributed-training.md#在部署机器上验证训练) |
| 迁移已有模型或恢复训练 | [PyTorch 图交换](docs/graph-exchange.md) · [ONNX 交换](docs/graph-exchange.md#双向转换-onnx) · [GPU 断点续训](docs/gpu-resume.md) |
| 在自己的照片上检测目标 | [YOLO26-XiyiML](https://github.com/w1767178707/YOLO26-XiyiML) · [运行步骤与预测示例](#应用示例) |

## 1. 训练第一个模型

本节只需下载[示例工程](https://github.com/w1767178707/XiyiML/releases/download/v0.1.7-alpha/xiyiml-0.1.7-alpha-examples.zip)。如需全部示例、CLI 和可选 GPU 模块，请下载[完整源码](https://github.com/w1767178707/XiyiML/releases/download/v0.1.7-alpha/xiyiml-0.1.7-alpha-source.zip)。可用同一版本的 `SHA256SUMS` 校验下载文件。解压后进入含有 `Cargo.toml` 的目录。

安装 [rustup](https://rustup.rs/) 和系统链接器。Windows 可安装带 Windows SDK 的 [MSVC 构建工具](https://visualstudio.microsoft.com/visual-cpp-build-tools/)，Ubuntu 可安装 `gcc` 和 `libc6-dev`。首次准备工具链需要联网。

```sh
rustup toolchain install 1.100.1 --profile minimal --component rustfmt --component clippy
```

下面的自编码器从加入噪声的 SEMEION 手写数字图像重建原图。输入数据随包提供，两条命令均可离线运行，不需要 Python。

```sh
cargo run --release --locked --offline --example real_vision -- denoise train data runs/denoise.safetensors
cargo run --release --locked --offline --example real_vision -- denoise eval data runs/denoise.safetensors
```

训练完成后，`reload_exact=true` 表示保存前和重新加载后的预测逐项一致。第二条命令在新进程中读取 `runs/denoise.safetensors`，单独执行评估。查看[模型与数据处理代码](examples/real_vision.rs)。

这个自编码器把 256 个像素经 128 个隐藏单元压缩到 40 维，再经 128 个隐藏单元还原为 256 个像素。v0.1.4-alpha 的参考运行在 319 张留出图像上测得均方误差（MSE）从加噪后的 0.198925 降至重建后的 0.117293。

### 示例工程的模型与结果

[全部任务与复现步骤](docs/real-world.md) · [序列与文本](docs/real-sequences.md) · [脉冲语音与时序](docs/real-spikes.md) · [运行记录与权重 SHA-256](docs/real-results.json)

以下结果来自 v0.1.4-alpha 的单线程 CPU 实测。每个示例训练后都在独立进程中重新加载权重并评估。结果对应指定的数据划分，任务名可直接用于第 7 节的复现命令。

| 任务 | 数据与模型结构 | 留出结果 |
| --- | --- | --- |
| `denoise` | SEMEION 去噪自编码器，256 → 128 → 40 → 128 → 256 | MSE 0.117293 |
| `cnn` | Fashion-MNIST，4×4 卷积（步幅 4，12 通道）→ 全连接 64 → 10 类 | 8,757/10,000，87.57% |
| `plif` | Fashion-MNIST，4 帧行带 → 128 个 PLIF 单元 → 平均发放率 → 10 类 | 8,407/10,000，84.07% |
| `airfoil` | 机翼噪声回归，MLP 隐藏层 32 → 16 | 平均绝对误差（MAE）1.694 dB |
| `seeds` | 籽粒三分类，MLP 隐藏层 32 → 16 | 39/42，宏平均 F1 0.9129 |
| `skin` | BGR 单像素二分类，MLP 隐藏层 32 → 16 | 48,168/48,222，99.89% |
| `air` | 客流逐月预测，Mamba-3 → 展平 → 线性回归 | MAE 15.382 千人 |
| `power` | 用电时序分类，24 个时间点 → GRU（8 单元）→ 二分类 | 992/1,029，96.40% |
| `sms` | 短信分类，16 维词嵌入 → 双头 Transformer → 均值读出 | 准确率 97.36%，垃圾短信 F1 0.8978 |
| `alice` | 下一字符预测，16 维嵌入 → LSTM（24 单元）→ 线性层 | 困惑度 10.6867 |
| `semeion` | 数字识别，4 帧 → 96 个 IF 单元 → 展平 → 10 类 | 292/319，91.54% |
| `weather` | 墨尔本日最低气温预测，32 个 LIF 单元 → 线性回归 | MAE 1.737 °C |
| `shd` | SHD 脉冲语音识别，12 帧 → 96 个 PLIF 单元 → 20 类 | 1,796/2,264，79.33% |
| `cells` | 同一籽粒划分，30 种固定编码器 → 14 维特征 → 线性读出 | 每组 42 条，答对 21 至 39 条 |

## 2. 安装与使用 CLI

只运行内置示例或检查权重时，可直接使用对应平台的预编译程序。创建和编译自己的 Rust 模型时，请先完成第 1 节的工具链安装。

| 获取方式 | 操作 |
| --- | --- |
| Windows x86-64 | 双击 MSI 安装，或解压便携 ZIP。默认安装路径为 `%LOCALAPPDATA%\Programs\XiyiML\xiyiml.exe` |
| Debian / Ubuntu x86-64 | 在下载目录执行 `sudo apt install ./xiyiml_0.1.7.alpha-1_amd64.deb` |
| Linux x86-64 便携版 | 解压 `-linux-x86_64.tar.gz`，在解压后的目录中运行 `./xiyiml --version` |
| 完整源码 | 在源码根目录执行下方命令，构建 CLI 并查看版本 |

```sh
cargo run --release --locked --offline --manifest-path cli/Cargo.toml -- --version
```

以下命令使用源码构建的程序。使用安装包时，将第一行的路径替换为实际程序路径。Windows 默认安装可用 `$xiyi = "$env:LOCALAPPDATA\Programs\XiyiML\xiyiml.exe"`，DEB 安装后可用 `xiyi=xiyiml`。

**Windows PowerShell**

```powershell
$xiyi = (Resolve-Path .\target\release\xiyiml.exe).Path
& $xiyi demo train demo.safetensors
& $xiyi inspect demo.safetensors
& $xiyi demo predict demo.safetensors
```

**Linux / macOS 终端**

```sh
xiyi="$PWD/target/release/xiyiml"
"$xiyi" demo train demo.safetensors
"$xiyi" inspect demo.safetensors
"$xiyi" demo predict demo.safetensors
```

`demo train` 拟合 `y = 2x + 1`，并创建新的权重文件。重复运行时请换用新文件名。`inspect` 读取 SafeTensors 文件头，列出参数名、类型和形状。`demo predict` 加载内置模型，对 `x = 2` 输出 `5.0000`。

## 3. 创建自己的离线 Rust 项目

沿用上节的 `$xiyi`，在可写目录执行 `& $xiyi new my-model`（PowerShell）或 `"$xiyi" new my-model`（Linux / macOS）。选择尚不存在的项目目录。

```sh
cd my-model
cargo run --offline
```

编辑 `src/model.rs` 修改网络、数据和优化器。`src/main.rs` 负责保存和加载 `linear.safetensors`。项目使用 `vendor/xiyiml/` 中的本地 CPU 库，可整体移动。创建时加上 `--example semeion`、`--example fashion-mnist` 或 `--example spiking` 可换用对应模板。运行 `xiyiml datasets` 可查看其他数据集和读取方式。

也可以直接编辑一个 Rust 文件。下列命令创建模型源码，编译并训练，再从指定路径加载权重。PowerShell 中将每行开头的 `"$xiyi"` 换成 `& $xiyi`。

```sh
"$xiyi" init-model models/regressor.rs
"$xiyi" train models/regressor.rs runs/regressor.safetensors
"$xiyi" predict models/regressor.rs runs/regressor.safetensors
```

## 4. 接入已有 Rust 应用

在已有 Rust 项目的根目录执行 `cargo add xiyiml@=0.1.7-alpha`，即可从 crates.io 添加 CPU 库。GitHub 发行页的 [`.crate`](https://github.com/w1767178707/XiyiML/releases/download/v0.1.7-alpha/xiyiml-0.1.7-alpha.crate) 是同一份独立 CPU 包，可下载后离线使用。

若要使用本地依赖，将完整源码包或独立 `.crate` 解压到应用的同级目录，在应用的 `Cargo.toml` 中合入以下依赖，并根据实际目录调整路径。

```toml
[dependencies]
xiyiml = { path = "../xiyiml-0.1.7-alpha", version = "=0.1.7-alpha" }
```

把第 2 节的 `demo.safetensors` 复制到应用根目录，创建 `examples/predict.rs`。加载权重时，模型的参数名、形状和类型应与文件匹配。

```rust
use xiyiml::nn::{Linear, ModuleExt};
use xiyiml::random::Rng;
use xiyiml::{Result, Tensor, train};

fn main() -> Result<()> {
    let mut layer = Linear::new(1, 1, true, &mut Rng::new(0))?;
    layer.load_for_inference("demo.safetensors")?;
    let input = Tensor::new(vec![2.0], vec![1, 1])?;
    let prediction = train::predict(&mut layer, &input)?;
    println!("{:.4}", prediction.data()[0]);
    Ok(())
}
```

在应用根目录执行 `cargo run --offline --example predict`。`[1, 1]` 表示一个样本、一个特征。`Tensor::new` 和 `Linear::new` 默认使用 F64。选择 F32 时，要同时转换模型和对应的浮点输入。

## 5. 构建 ANN 和 SNN

以下示例从完整源码根目录运行。

- **ANN** 可用 `Sequential` 组合线性层、卷积和激活函数。参阅[回归训练](examples/regression.rs)、[权重部署](examples/deploy_weights.rs)和 [Mamba-3 序列建模](docs/mamba3.md)。
- **SNN** 可将 `SpikingLayer` 放入同一个 `Sequential`。下例用线性投影和可学习时间常数的 LIF 神经元处理双通道事件序列，通过平均发放率分类。

```sh
cargo run --release --locked --offline --example spiking_classifier -- train spiking.safetensors
cargo run --release --locked --offline --example spiking_classifier -- predict spiking.safetensors
```

处理独立序列时应重置神经元状态。处理同一序列的连续片段时可以保留膜电位。参阅[状态与训练](docs/snn.md)、[事件分帧](docs/snn-events.md)和 [ANN 转 SNN](docs/snn-conversion.md)。

### 用 HH 模型描述树突和突触

用 `HhMorphology` 构建胞体与树突，再为 `HhCable` 添加突触。每个区室都有独立的膜参数和离子通道参数。可以用电压记录拟合这些参数、训练连续形态参数，并在相邻时间窗口之间传递状态。CPU 高阶求导需启用 `with_higher_order(true)`。

在训练阶段之间增删树突分支时，可用 `HhModelEdit` 同步调整相邻线性层的维度，并迁移保留区室的优化器历史。梯度不会跨越编辑操作。参阅[构建神经元网络](docs/snn.md#hh-cable)、[编辑多层模型](docs/snn.md#编辑多层模型)和 [GPU 分阶段训练](docs/gpu.md#多层-hh-和相邻投影)。

### 在 Rust 与 PyTorch 之间交换推理图

用 `ForwardGraph::save_exchange` 将图和权重写入同一个 SafeTensors 文件，再用 `nn::GraphArchive::load` 加载。以下示例导出卷积分类器，再用不同批量运行推理。

```sh
cargo run --release --locked --offline --example graph_exchange -- export-cnn images.safetensors 1
cargo run --release --locked --offline --example graph_exchange -- predict-cnn images.safetensors 3
```

[Python 工具](tools/xiyi_graph.py)需要 PyTorch 和 SafeTensors。用 `load_graph` 读取 Rust 导出的图，或用 `export_graph` 跟踪可信的本地 PyTorch 模型。格式支持线性层、卷积、评估态 BatchNorm2d、池化及部分分支和形状操作。完整列表见[图交换指南](docs/graph-exchange.md)。

## 6. 在 CPU 与 Vulkan GPU 之间切换

`crates/xiyiml-gpu` 只随完整源码提供，有独立的 Cargo 工作区和锁文件。独立 CPU 库、CLI 生成的离线项目和示例 ZIP 均不含该模块。需要支持 Vulkan 计算的 GPU 和驱动。首次运行 `cargo fetch` 需要联网，依赖缓存后可离线构建。

```sh
cargo fetch --locked --manifest-path crates/xiyiml-gpu/Cargo.toml
cargo run --release --locked --offline --manifest-path crates/xiyiml-gpu/Cargo.toml --example placement
cargo run --release --locked --offline --manifest-path crates/xiyiml-gpu/Cargo.toml --example placement -- --gpu
```

`placement` 用同一组 F32 参数和数据演示 `model.on(device)?`。第一条运行命令选择 CPU，第二条通过 `--gpu` 选择 Vulkan。

可以先用 `Gpu::adapter_profiles()?` 查看驱动报告的能力。`Gpu::new()?` 优先尝试独显，需要双精度时用 `Gpu::select_adapter(|p| p.shader_f64)?` 选卡。不同厂商的兼容设备共用 F32 接口。选择精度前，建议先查看[驱动要求](docs/gpu.md)并[在目标机器上验证训练](docs/distributed-training.md#在部署机器上验证训练)。

[fit_cable 示例](https://github.com/w1767178707/XiyiML/blob/v0.1.7-alpha/crates/xiyiml-gpu/examples/fit_cable.rs)用合成电压记录拟合两个通过突触连接的神经元。先用 `cpu` 运行，再将 `cpu` 换成 `gpu` 使用 Vulkan。加上 `--implicit` 可选择全隐式求解，`--geometry` 可训练形态参数。

```sh
cargo run --release --locked --offline --manifest-path crates/xiyiml-gpu/Cargo.toml --example fit_cable -- cpu
```

**自定义模型**可在 `Module::forward_graph` 中用 `ForwardGraph` 定义分支、门控与残差。借用外部层的模型可用 `device.bind_module(&model)?` 绑定。下例在 GPU 上训练分类器，保存权重，再由 CPU 加载并核对分类结果。请使用尚不存在的输出文件。

```sh
cargo run --release --locked --offline --manifest-path crates/xiyiml-gpu/Cargo.toml --example custom -- custom.safetensors
```

**多输入与自定义损失**可用 `ForwardGraph::build_multi` 构图，用 `call_graph` 或 `call_module` 复用多端口子图。`device.bind_graph(&graph)?` 返回的训练器可用 `forward_multi` 取得全部输出，用 `vjp` 求输入和参数梯度。`step_objective` 更新单个标量目标，`step_gradients` 接收每个输出的梯度。

**自定义层与高阶求导**可用 `GpuRegistry::register_graph` 将已有层表示为受支持的算子组合，自动获得雅可比向量积（JVP）和海森向量积（HVP）。原始 `GpuOperator` 回调仍需提供高阶规则。仅用 CPU 库时可直接调用 `autograd::module_vjp`、`module_jvp` 和 `module_hessian_vector_product`。参阅[自定义缩放层与联合求导](docs/portable-training.md#自定义模型和二阶导数)。

**精度与设备**　`device.bind(&model)?` 根据权重类型选择精度。F32 路径允许 I64 嵌入索引。F64 组合图需要设备支持 `shaderFloat64`，输入和权重均使用 F64，算子覆盖范围见[训练限制](docs/gpu-coverage.md)。用 `gpu.bind_sequence_f64` 可在同一 Adam 会话中处理不同长度的时间优先序列。

F32 的 `Accelerated` 模型可用 `supports_training()` 检查训练支持。无法编译的层会在绑定时报错。显式选择 `hybrid` 后，含 CPU 层的混合图仅用于推理。训练后复用原 CPU 模型前，请调用 `sync_to_cpu()?`。参阅 [GPU 指南](docs/gpu.md)。

- [脉冲计算图](docs/snn-gpu-graphs.md)支持可训练的脉冲交叉注意力。OTTT 可逐帧更新，也可用 `step_accumulated` 累加多帧梯度后执行一次 SGD，用[检查点](docs/gpu-resume.md)保存膜电位、迹和锁定的失活掩码。
- 处理不同长度的推理序列时，`bind_masked_loop` 会在两次 `advance()` 之间保留每个样本的停止状态，由主机调度下一块。多路输出形状发生变化时，可[一次读取各路尺寸](docs/snn-flex-callback.md#按设备给出的秩和轴长精确分配)，再按实际大小分配结果缓冲区。
- [分布式训练](docs/distributed-training.md)支持微批次与优化器分片。通信经过主机，每张 GPU 都保留完整模型。自回归推理可使用固定容量的 [KV 缓存](docs/gpu-decode.md)。

## 7. 复现真实数据任务

[视觉与表格](docs/real-world.md) · [序列与文本](docs/real-sequences.md) · [脉冲语音与时序](docs/real-spikes.md)

在完整源码或示例工程根目录使用 Python 3.11+ 标准库准备外部数据，训练和评估由 Rust 在 CPU 上运行。第一条命令联网下载并校验数据，后两条从本地缓存训练和复评。Windows 可将 `python` 换成 `py -3.11`。

```sh
python tools/real_world.py --prepare-only
python tools/real_world.py --offline --out runs/first
python tools/real_world.py --offline --out runs/first --eval
```

每次训练请使用空的输出目录。运行记录保存在 `runs/first/train.json` 和 `runs/first/eval.json`。数据缓存和运行目录可能包含原始文本，请保留在本地。

### 单独复现示例

先执行上面的 `--prepare-only` 准备数据。第 1 节的 `denoise` 和下方的 `semeion` 使用随包数据，可跳过准备步骤。完整 Fashion-MNIST 也可从[发行页下载 IDX 文件](https://github.com/w1767178707/XiyiML/releases/download/v0.1.7-alpha/xiyiml-fashion-mnist-idx.zip)，解压到 `data/fashion`。

```sh
cargo run --release --locked --offline --example real_vision -- cnn train data runs/cnn.safetensors
cargo run --release --locked --offline --example real_tabular -- seeds train data runs/seeds.safetensors
cargo run --release --locked --offline --example real_tabular -- cells train data runs/cells
cargo run --release --locked --offline --example real_sequences -- train data/sequences sms
cargo run --release --locked --offline --example real_spikes -- shd data/spikes runs/spikes
```

- [视觉](examples/real_vision.rs)和[表格](examples/real_tabular.rs)的任务名在 `train` 前。将 `cnn` 换成 `plif`，或将 `seeds` 换成 `airfoil`、`skin`，同时更换权重文件名。[30 种编码器](examples/real_tabular/cells.rs)使用 `cells` 和输出目录。将 `train` 换成 `eval` 可复评。
- [序列与文本](examples/real_sequences.rs)的最后一个参数可选 `air`、`power`、`sms` 或 `alice`，省略时运行全部四项。将 `train` 换成 `eval`，从同一目录加载权重。
- [脉冲网络](examples/real_spikes.rs)可将 `shd` 换成 `semeion`、`weather` 或 `all`。在命令末尾追加 `eval` 可复评。

完整流程覆盖 11 份数据源、13 个训练任务和 30 组读出实验，生成 43 份权重。请先核对数据划分和评估指标。版本、平台和浮点舍入差异可能改变权重哈希。

## 应用示例

[**YOLO26-XiyiML**](https://github.com/w1767178707/YOLO26-XiyiML) 是基于 Rust 和 XiyiML 的独立计算机视觉应用，支持目标检测、实例分割、人体姿态估计、旋转框检测和语义分割。它用 XiyiML 训练和运行模型，用 SafeTensors 保存训练断点和部署权重。默认使用 CPU，也可用 Vulkan 执行网络的前向和反向传播。

下图展示三个模型对同一张 COCO8 验证图像的预测。

| 目标检测 | 实例分割 | 人体姿态估计 |
| :---: | :---: | :---: |
| ![人物和雨伞的检测框](https://raw.githubusercontent.com/w1767178707/YOLO26-XiyiML/v0.1.0/docs/prediction.png) | ![人物和雨伞各自的实例掩码](https://raw.githubusercontent.com/w1767178707/YOLO26-XiyiML/v0.1.0/docs/images/segment.png) | ![人体关键点与骨架连线](https://raw.githubusercontent.com/w1767178707/YOLO26-XiyiML/v0.1.0/docs/images/pose.png) |

从 [YOLO26-XiyiML 发行页](https://github.com/w1767178707/YOLO26-XiyiML/releases/tag/v0.1.0) 下载对应平台的程序和检测权重 `yolo26n.safetensors`。在工作目录下创建 `bin/` 和 `weights/`，分别放入程序和权重。将待测照片命名为 `photo.jpg`，放在工作目录下，执行对应命令。

| 平台 | 命令 |
| --- | --- |
| Windows x64 · PowerShell | `.\bin\yolo26.exe predict source=photo.jpg out=results` |
| Linux x86-64 · Bash | `chmod +x bin/yolo26 && ./bin/yolo26 predict source=photo.jpg out=results` |

在 `results/` 中查看标注图和 `predictions.json`。如需使用 Vulkan，在预测命令末尾加上 `device=gpu`。

[用自己的数据微调模型](https://github.com/w1767178707/YOLO26-XiyiML/blob/v0.1.0/docs/TRAINING.zh-CN.md) · [用 XiyiML 读写模型权重的 Rust 示例](https://github.com/w1767178707/YOLO26-XiyiML/blob/v0.1.0/examples/native.rs)

## 测试与文档

在完整源码根目录运行以下命令，检查 CPU 工作区并生成本地 API 文档。[工作区结构](docs/workspace.md) · [测试说明](docs/testing.md)

```sh
cargo test --workspace --all-targets --locked --offline
cargo test --workspace --doc --locked --offline
cargo doc --locked --offline --no-deps --open
```

## 许可证

框架代码采用 Apache License 2.0，SEMEION 数据采用 CC BY 4.0，Fashion-MNIST 数据采用 MIT 许可证。查阅[许可证全文](LICENSE)和 `datasets/` 中的数据来源与署名。

**简体中文** · [English](README.en.md)
