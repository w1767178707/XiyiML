# 希夷（XiyiML）v0.1.3-alpha

**简体中文** · [English](README.en.md) · [项目主页](https://w1767178707.github.io/XiyiML/) · [下载 v0.1.3-alpha](https://github.com/w1767178707/XiyiML/releases/tag/v0.1.3-alpha)

希夷是用纯 Rust 构建的人工智能研究框架，在 CPU 上提供张量、自动求导、模型训练和推理。运行库零第三方依赖，禁止使用 `unsafe`。默认权重格式为 **SafeTensors**。

## 从真实数据开始

[下载可离线构建的示例工程](https://github.com/w1767178707/XiyiML/releases/download/v0.1.3-alpha/xiyiml-0.1.3-alpha-examples.zip) · [全部任务与复现记录](docs/real-world.md) · [序列与文本](docs/real-sequences.md) · [脉冲语音与时序](docs/real-spikes.md)

**先跑一个不需要下载数据的模型。** 安装 Rust 工具链后解压示例 ZIP，在包含 `Cargo.toml` 的目录运行以下两条命令。第一条用 SEMEION 手写数字训练去噪自编码器，保存并核对权重。第二条启动独立进程，从指定文件加载模型。源码 ZIP 和解压的独立 crate 也支持这些命令。

```sh
cargo run --release --locked --offline --example real_vision -- denoise train data runs/denoise.safetensors
cargo run --release --locked --offline --example real_vision -- denoise eval data runs/denoise.safetensors
```

留出集含 319 张未参与训练的图像。参考运行中，输入均方误差约为 0.199，重构后约为 0.117。训练末尾的 `reload_exact=true` 表示重载后的所有预测值与保存前相同。

| 想完成的任务 | 示例 | 本机单线程 CPU 实测 |
|---|---|---|
| 衣物图像分类 | [卷积网络与 PLIF](examples/real_vision.rs) | 完整 Fashion-MNIST，10,000 张测试图分别答对 8,757 和 8,407 张 |
| 回归与分类 | [表格模型](examples/real_tabular.rs) | 机翼噪声 MAE 1.694 dB，籽粒分类 39/42 |
| 序列和语言建模 | [Mamba-3、GRU、Transformer、LSTM](examples/real_sequences.rs) | 客流预测 MAE 15.38 千人，垃圾短信 F1 为 0.898 |
| 神经形态语音与时序 | [IF、LIF、PLIF](examples/real_spikes.rs) | SHD 语音识别 1,796/2,264，气温预测 MAE 1.737 °C |
| 比较神经元响应 | [30 种固定编码配置](examples/real_tabular/cells.rs) | 同一籽粒划分，训练线性读出层，答对 21 至 39 条，共 42 条 |

**复现全部实验。** 使用 Python 3.11+ 标准库准备外部数据，训练与评估均由 Rust 执行。第一步需联网，后两步可离线。Windows 可将 `python` 换成 `py -3.11`。仅需库或命令行时，可直接跳到下方的安装说明。

```sh
python tools/real_world.py --prepare-only
python tools/real_world.py --offline --out runs/first
python tools/real_world.py --offline --out runs/first --eval
```

11 份完整数据源、13 个训练任务和 30 组读出实验共生成 43 份权重。运行记录在 `runs/first/train.json` 和 `runs/first/eval.json`。再次训练时请换一个空目录。[参考运行的损失、耗时和 SHA-256](docs/real-results.json) 可用于复查。请将原始数据和运行目录保存在本地。

## 选择下载文件

| 想做什么 | 下载什么 |
| --- | --- |
| 跑完整训练实验，直接修改模型 | `xiyiml-0.1.3-alpha-examples.zip` |
| 在 Windows x86_64 安装命令行工具 | `xiyiml-0.1.3-alpha-windows-x86_64.msi` |
| 在 Ubuntu 或 Debian x86_64 安装 | `xiyiml_0.1.3.alpha-1_amd64.deb` |
| 免安装运行 | Windows 的 `-portable.zip` 或 Linux 的 `.tar.gz` 便携包，均附许可证。也可下载对应平台的单个可执行文件 |
| 阅读、修改或直接编译框架和 CLI | `xiyiml-0.1.3-alpha-source.zip` |
| 在现有 Rust 项目中使用库 | [crates.io 上的 xiyiml](https://crates.io/crates/xiyiml/0.1.3-alpha)、离线库包 `xiyiml-0.1.3-alpha.crate` 或源码 ZIP |

CLI 自带完整的 Rust 库源码和一个可运行的训练示例。运行 CLI、查看权重和试跑示例只需要对应平台的二进制。编译自己的 Rust 模型才需要 Rust 工具链。同目录的 `SHA256SUMS` 给出了发布文件的 SHA-256 校验值。

## 1. 启动 CLI

选择以下任一方式。命令中的 `$xiyi` 指向你选择的可执行文件。

### Windows 安装包或免安装版

双击 MSI 完成当前用户安装。在 PowerShell 中定位默认安装的程序。

```powershell
$xiyi = "$env:LOCALAPPDATA\Programs\XiyiML\xiyiml.exe"
& $xiyi --version
```

使用便携 ZIP 时，在下载目录运行。

```powershell
Expand-Archive .\xiyiml-0.1.3-alpha-windows-x86_64-portable.zip -DestinationPath .\xiyiml-portable
$xiyi = (Resolve-Path .\xiyiml-portable\xiyiml.exe).Path
& $xiyi --version
```

下载单个 EXE 时，将 `$xiyi` 设为 `(Resolve-Path .\xiyiml-0.1.3-alpha-windows-x86_64.exe).Path`。MSI 可通过 Windows“已安装的应用”卸载。

### Linux 安装包或免安装版

在 Ubuntu 或 Debian 的下载目录安装本地 DEB，随后可以从任意目录使用 `xiyiml`。下方命令使用 GitHub Releases 的文件名。

```sh
sudo apt install ./xiyiml_0.1.3.alpha-1_amd64.deb
xiyi=xiyiml
"$xiyi" --version
```

便携版是静态 x86_64 Linux 程序，也可在 Alpine 上运行。

```sh
tar -xzf xiyiml-0.1.3-alpha-linux-x86_64.tar.gz
xiyi="$PWD/xiyiml-0.1.3-alpha-linux-x86_64/xiyiml"
"$xiyi" --version
```

如果下载的是单文件，在该文件所在目录运行。

```sh
chmod +x xiyiml-0.1.3-alpha-linux-x86_64
xiyi="$PWD/xiyiml-0.1.3-alpha-linux-x86_64"
"$xiyi" --version
```

卸载 DEB 使用 `sudo apt remove xiyiml`。你创建的项目和权重属于自己的工作目录。

### 从源码直接构建并启动

解压源码 ZIP，进入 `xiyiml-0.1.3-alpha` 目录。项目采用 Rust 2024 edition，固定工具链为 Rust 1.100.1。首次编译前安装 rustup。Windows 还需要 MSVC 构建工具及 Windows SDK，Ubuntu 最小安装可用 `sudo apt install gcc libc6-dev` 准备链接器和开发文件。[安装 rustup](https://rustup.rs/) · [Windows 构建工具](https://visualstudio.microsoft.com/visual-cpp-build-tools/)

```sh
rustup toolchain install 1.100.1 --profile minimal --component rustfmt --component clippy
cargo build --release --locked --offline
cargo build --release --locked --offline --manifest-path cli/Cargo.toml
cargo run --release --locked --offline --manifest-path cli/Cargo.toml -- --version
cargo run --release --locked --offline --manifest-path cli/Cargo.toml -- demo train from-source.safetensors
cargo run --release --locked --offline --manifest-path cli/Cargo.toml -- demo predict from-source.safetensors
```

这些命令依次构建库和 CLI，显示版本 `XiyiML 0.1.3-alpha`，再从源码启动训练和推理。首次运行会生成 `from-source.safetensors`，预测输出为 `5.0000`。当前 workspace 的默认输出位于根目录。Windows PowerShell 中设置 `$xiyi = (Resolve-Path .\target\release\xiyiml.exe).Path`，Linux 中设置 `xiyi="$PWD/target/release/xiyiml"`。

## 2. 训练、查看权重、独立推理

在可写目录运行下列三条命令。内置示例使用三个样本拟合 `y = 2x + 1`，以 SGD 训练线性层，将参数写入新文件，然后在另一个进程里重建模型、加载权重并预测 `x = 2`。

**Windows PowerShell**

```powershell
& $xiyi demo train demo.safetensors
& $xiyi inspect demo.safetensors
& $xiyi demo predict demo.safetensors
```

**Linux**

```sh
"$xiyi" demo train demo.safetensors
"$xiyi" inspect demo.safetensors
"$xiyi" demo predict demo.safetensors
```

`inspect` 只读取 SafeTensors 文件头。这个模型含有 `bias`（F64，形状 `[1]`）和 `weight`（F64，形状 `[1, 1]`），最后的预测值为 **`5.0000`**。重复训练时请换用新文件名，`demo train` 会保护已有文件。`demo predict` 使用内置线性模型的结构，`inspect` 也可查看其他兼容权重文件。使用 `--help` 查看命令，`--license` 查看许可证全文。

## 3. 创建自己的离线 Rust 项目

在可写目录创建一个新项目。Windows 用 `& $xiyi new my-model`，Linux 用 `"$xiyi" new my-model`。安装好上文的 Rust 工具链后运行。

```sh
cd my-model
cargo run --offline
```

应用会生成 `linear.safetensors` 并输出 `5.0000`。`src/model.rs` 定义训练数据、线性层、SGD 和推理逻辑，`src/main.rs` 负责保存与加载。可以从这里修改模型。完整库在 `vendor/xiyiml/`，通过相对路径引用，整个项目可以移动，也可在卸载 CLI 后继续构建。

### 从任意目录运行模型

安装 Rust 工具链后，用 `init-model` 在自己选择的位置创建独立 Rust 程序。模型的层、训练数据和优化器都可以在这个文件里修改。在可写目录执行以下命令，Linux 的 `xiyi` 沿用第 1 步的设置。

```sh
"$xiyi" init-model "my models/regressor.rs"
"$xiyi" train "my models/regressor.rs" "saved weights/run 1.safetensors"
"$xiyi" predict "my models/regressor.rs" "saved weights/run 1.safetensors"
```

Windows PowerShell 使用第 1 步选定的程序。

```powershell
& $xiyi init-model "my models/regressor.rs"
& $xiyi train "my models/regressor.rs" "saved weights/run 1.safetensors"
& $xiyi predict "my models/regressor.rs" "saved weights/run 1.safetensors"
```

源码和权重可以分别使用绝对路径或相对于当前终端的路径，文件名和扩展名都可自定。`init-model` 和 `train` 会创建缺少的父目录。新建的模型默认读写 SafeTensors 权重。

CLI 离线编译模型，并向它的 `main` 传入操作名和权重路径。首次编译后会复用构建缓存，可用 `XIYIML_CACHE_DIR` 指定缓存目录。已有工程里的 `src/model.rs` 如果只提供 `train` 和 `predict` 两个函数，可将它移到任意目录，在训练和预测命令末尾加 `--module`。带其他 Cargo 依赖的模型可用其工程的 `cargo run --manifest-path` 运行。

### 使用随包数据集训练

| 数据集 | 离线可用的内容 | 训练样例工程 |
| --- | --- | --- |
| SEMEION | 全部 1,593 张 16 × 16 二值手写数字图像 | [手写数字分类](https://github.com/w1767178707/XiyiML/tree/v0.1.3-alpha/tutorials/semeion) |
| Fashion-MNIST | 官方训练集抽取 1,000 张、测试集抽取 200 张，十类均衡 | [服饰分类](https://github.com/w1767178707/XiyiML/tree/v0.1.3-alpha/tutorials/fashion-mnist) |

安装版和便携版均可生成可编辑的训练工程。PowerShell 中将下列命令的 `"$xiyi"` 换成 `& $xiyi`。

```sh
"$xiyi" new digits --example semeion
cargo run --release --offline --manifest-path digits/Cargo.toml -- train digits.safetensors
cargo run --release --offline --manifest-path digits/Cargo.toml -- predict digits.safetensors
"$xiyi" new fashion --example fashion-mnist
cargo run --release --offline --manifest-path fashion/Cargo.toml -- train clothes.safetensors
cargo run --release --offline --manifest-path fashion/Cargo.toml -- predict clothes.safetensors
```

使用完整的 60,000 张训练图和 10,000 张测试图时，解压全量 Fashion-MNIST 数据包，将环境变量 `XIYIML_FASHION_MNIST_DIR` 设为包含四个未压缩 IDX 文件的目录，再运行服饰分类工程。库函数 `datasets::load_mnist_idx` 也接受分别指定的、未压缩的 MNIST 格式图像和标签文件路径。[完整 Fashion-MNIST 数据包](https://github.com/w1767178707/XiyiML/releases/download/v0.1.3-alpha/xiyiml-fashion-mnist-idx.zip) · [Torchvision 数据集](https://docs.pytorch.org/vision/stable/datasets.html)

## 4. 接入已有 Rust 应用

当前工作区源码可用 `cargo run --locked --offline -p xiyiml-cli -- datasets` 查看视觉、文本和音频数据集及相应的 Rust 入口。AG_NEWS 和 YESNO 的样例工程分别用 `new <目录> --example ag-news` 和 `new <目录> --example yesno` 创建。[数据集与训练](docs/datasets.md) · [CPU 算子对照](docs/ann-operators.md) · [工作区结构](docs/workspace.md)

在应用根目录运行以下命令，从 crates.io 添加此版本的库并下载依赖，随后即可离线运行示例。

```sh
cargo add xiyiml@=0.1.3-alpha
cargo fetch --locked
```

离线接入时，将源码 ZIP 解压到应用的同级目录，也可用 `tar -xf xiyiml-0.1.3-alpha.crate` 解出同名库目录。在应用的 `Cargo.toml` 中将以下依赖项合入已有的 `[dependencies]` 节。目录位置不同时调整 `path`。

```toml
[dependencies]
xiyiml = { path = "../xiyiml-0.1.3-alpha", version = "=0.1.3-alpha" }
```

要在自己的应用中使用第 2 步的训练结果，将 `demo.safetensors` 放到应用根目录，创建 `examples/predict.rs`，写入以下代码。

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

在应用根目录运行 `cargo run --offline --example predict`，应得到 `5.0000`。这里的 `[1, 1]` 表示一个样本、一个输入特征。

保存模型使用 `save_weights`，加载时先构建参数名称、形状和数据类型匹配的模型。`Tensor::new` 与 `Linear::new` 默认使用 F64。使用 F32 时，输入、目标及训练和推理模型都应选择 F32。要恢复优化器和训练进度，使用 `checkpoint::save_training_checkpoint_with_metadata` 保存完整检查点。

在解压后的框架目录运行以下命令，可以直接体验 F32 权重部署，并生成本地 API 手册。

```sh
cargo run --release --locked --offline --example deploy_weights -- export model.safetensors
cargo run --release --locked --offline --example deploy_weights -- predict model.safetensors
cargo doc --locked --offline --no-deps --open
```

## CPU 能力

[Mamba-3 建模与训练](docs/mamba3.md)介绍如何堆叠 SISO 或 MIMO 混合层、处理变长序列并缓存逐步推理状态。可直接运行 `cargo run --release --example mamba3 -- train mamba3.safetensors`，再将 `train` 改成 `predict` 验证重载。

[事件数据与语音](docs/snn-events.md) · [Transformer 脉冲转换](docs/snn-conversion.md) · [监测与算量统计](docs/snn-stats.md)

CPU 支持 IF、LIF、PIF、PLIF、QIF、EIF、AdEx、Izhikevich、IFB、基于突触电导的神经元和可训练的脉冲响应模型 SRM。Hodgkin–Huxley、Wang–Buzsáki、Morris–Lecar 和 Hindmarsh–Rose 模型可输出完整状态轨迹，支持通过时间反向传播训练突触权重。

[脉冲网络指南](docs/snn.md) 还介绍了双向发放、谐振、门控与并行脉冲神经元，以及脉冲 RNN、GRU 和 LSTM。可以读取本地 N-MNIST、CIFAR10-DVS 和 DVS128 Gesture 事件文件，按时间或事件数分帧，使用替代梯度、在线训练或 STDP 学习。二值脉冲卷积可按发放密度选择稀疏计算，带残差和拼接的网络可用显式计算图标定与转换。

可以用平均发放率做分类，也可以用 `TemporalCrossEntropy` 在每个时间步监督模型。下面的示例用 Adam 训练事件序列分类器，保存 SafeTensors 权重，然后在独立进程加载权重并分类。

```sh
cargo run --release --locked --offline --example spiking_classifier -- train spiking.safetensors
cargo run --release --locked --offline --example spiking_classifier -- predict spiking.safetensors
```

使用从本源码构建的 CLI，运行 `xiyiml new my-spiking --example spiking` 可生成同一个离线项目。模型可以将线性层与脉冲层放在同一个 `Sequential` 中。流式推理也可以逐步传入新电流，并保留上一步的膜电位。[脉冲网络训练与状态管理](docs/snn.md)

已有 [N-MNIST](https://www.garrickorchard.com/datasets/n-mnist) 事件文件时，可直接训练 PLIF 投票网络。将路径替换成解压后的训练集和测试集目录，保留各数字类别的子目录。下面两条命令分别训练 8 轮和从磁盘加载权重评估。

```sh
cargo run --release --locked --offline --example spiking_events -- train ./Train digits.safetensors 8
cargo run --release --locked --offline --example spiking_events -- eval ./Test digits.safetensors
```

运行 `xiyiml new my-events --example spiking-events` 可生成可编辑的独立项目。[模型指南](docs/snn.md) 还提供脉冲 VGG、ResNet、SEW-ResNet、Spikformer、自定义多状态神经元与分层耗时统计的用法。

研究连续放电时间时，可直接传入稀疏时间戳，用 Tempotron、SRM 或事件卷积训练。在线模型可以逐帧更新参数或累积梯度。[连续时间、在线训练和网络交换示例](docs/snn.md#连续时间放电--continuous-time-spikes) 包括反向传播、OTTT VGG 和 NIR 文件读写。支持导出脉冲、膜电位与事件帧的 SVG 图。

[流式示例](docs/snn.md#切换执行模式--switching-execution-modes) 展示单步执行、重置和梯度截断。长序列可用[多状态重算](docs/snn.md#多状态重算--checkpointing-multiple-states)控制内存开销。支持本地 SHD 与 SSC 听觉事件、逐通道阈值校准和带反馈的多端口 NIR 图。

| 范围 | 当前实现 |
| --- | --- |
| 张量与求导 | F16、BF16、F32、F64、I64、Bool，视图、广播、反向求导、Jacobian、Hessian 和向量积 |
| 建模 | 线性层、卷积、归一化、嵌入、循环网络、注意力与 Transformer，以及变长序列和 KV 缓存 |
| 训练 | SGD、Adam、AdamW 等优化器，学习率调度、混合精度、数据加载、梯度累积、验证、早停与断点续训 |
| 推理与研究工具 | SafeTensors 权重互换、INT8 量化、CPU 性能分析、稀疏运算、线性代数、FFT 与概率分布 |

批训练和早停可参考回归示例，跨进程部署可参考权重示例。[回归训练](examples/regression.rs) · [权重部署](examples/deploy_weights.rs)

在程序入口调用 `xiyiml::cpu::set_num_threads(4)?` 可以将并行计算内核限制为最多四个线程。内核按工作量决定是否分片，小输入通常在调用线程上完成。数据预取线程数由 `ParallelLoaderConfig::workers` 单独设置。多进程训练时，用 `DistributedDataParallel` 包装整个模型，再传给 `train::fit`，训练器会在每次参数更新前同步梯度。[并行接口与运行条件](docs/ann-operators.md)

在源码或库包目录执行 `cargo run --locked --offline --example cpu_operators`，可试用原地 ReLU、双线程前向与反向传播、GRU 状态和 FP8 点积。示例中 FP8 点积的结果为 `1.25`。[示例源码](examples/cpu_operators.rs)

## 验证发行版

源码 ZIP 包含 workspace 测试、示例和 PyTorch 数值对照数据。在解压目录执行以下命令可离线复验。crates.io 库包也附带公共库的测试。[测试说明](docs/testing.md)

```sh
cargo test --workspace --all-targets --locked --offline
cargo test --workspace --doc --locked --offline
```

## 许可证

框架代码采用 Apache License 2.0，SEMEION 数据采用 CC BY 4.0，Fashion-MNIST 数据采用 MIT 许可证。数据来源、抽样方式与署名见随包 datasets 目录。[许可证全文](LICENSE)
