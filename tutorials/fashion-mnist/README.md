# Fashion-MNIST 服饰分类

**简体中文** · [English](README.en.md) · [XiyiML v0.1.7-alpha](../../README.md)

把一张 28 × 28 图像归入十个服饰类别之一。随包子集沿用 Fashion-MNIST 原始训练集和测试集的划分，每类各取 100 张训练图像、20 张测试图像，共 1,000 张训练图像和 200 张测试图像。

F32 网络先展平图像，再依次执行 `Linear(784, 32) → Tanh → Linear(32, 10)`。训练使用交叉熵和 SGD，学习率为 0.12，每批最多 64 张图像，共训练 8 轮。

## 离线运行

已有[完整源码](../../README.md)时，直接进入 `tutorials/fashion-mnist`，跳过下面的建项目命令。模型定义见 [model.rs](model.rs)。

已安装 XiyiML CLI 和 Rust 工具链时，也可以在新目录创建独立工程。生成的模型源码位于 `src/main.rs`。

```sh
xiyiml new my-fashion --example fashion-mnist
cd my-fashion
```

在选定的项目目录中依次运行以下命令，两次使用同一个权重路径。

```sh
cargo run --release --offline -- train "my clothing model.safetensors"
cargo run --release --offline -- predict "my clothing model.safetensors"
```

`train` 将权重保存为 SafeTensors 文件，`predict` 在另一个进程中重新加载权重。两次输出的 `Test images` 都应显示相同的正确数和 200 张样本总数，首张图像的预测也应一致。

## 直接运行单个 Rust 文件

已安装 CLI 和 Rust 时，可以复制模型源码并改名。请先创建输出目录，按实际位置修改下方路径。路径中有空格时请保留引号。

```sh
xiyiml train "/path/to/clothing classifier.rs" "/path/to/results/fashion.safetensors"
xiyiml predict "/path/to/clothing classifier.rs" "/path/to/results/fashion.safetensors"
```

## 使用完整数据集

下载 [IDX 压缩包](https://github.com/w1767178707/XiyiML/releases/download/v0.1.7-alpha/xiyiml-fashion-mnist-idx.zip)或从 [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) 获取数据，把下列四个文件解压到同一目录。

```text
train-images-idx3-ubyte
train-labels-idx1-ubyte
t10k-images-idx3-ubyte
t10k-labels-idx1-ubyte
```

在执行训练和预测的同一终端中设置目录。Windows 使用 PowerShell，Linux 和 macOS 使用 POSIX shell。

```powershell
$env:XIYIML_FASHION_MNIST_DIR = "D:\Datasets\Fashion"
```

```sh
export XIYIML_FASHION_MNIST_DIR="/path/to/fashion"
```

换用新的权重文件名，重复上面的训练和预测命令。此时模型会使用 60,000 张训练图像和 10,000 张测试图像。清除 `XIYIML_FASHION_MNIST_DIR` 即可恢复使用随包子集。
