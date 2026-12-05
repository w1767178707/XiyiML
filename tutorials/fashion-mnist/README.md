# Fashion-MNIST 服饰分类 · Clothing classification

本项目默认使用随包的均衡子集。十个服饰类别各有 100 张训练图像和 20 张测试图像，来自 Fashion-MNIST 的原始训练与测试划分。示例将像素输入 F32 两层网络，使用 Tanh、交叉熵与 SGD，保存 SafeTensors 权重，再加载权重评估测试集。

使用发布版 CLI 可在任意目录运行 `xiyiml new my-fashion --example fashion-mnist`，进入 `my-fashion` 后执行下方命令。使用源码 ZIP 时，可直接在本教程目录执行。

Generate a standalone project with `xiyiml new my-fashion --example fashion-mnist` and enter it, or run the commands from this directory in the source tree. The offline sample contains 1,000 training images and 200 test images. The first command fits a two-layer network and saves its weights. The second reloads that file and reports test accuracy.

```sh
cargo run --release --offline -- train "my clothing model.safetensors"
cargo run --release --offline -- predict "my clothing model.safetensors"
```

使用已安装的 CLI 和 Rust 工具链，也可将 `model.rs` 移至任意目录并改名。示例权重和源码均可使用绝对或相对路径。

With the CLI and Rust installed, the same source file can be renamed and run from any directory. Quote paths containing spaces.

```sh
xiyiml train "/path/to/clothing classifier.rs" "/path/to/results/fashion.safetensors"
xiyiml predict "/path/to/clothing classifier.rs" "/path/to/results/fashion.safetensors"
```

## 使用完整数据 · Full dataset

将 `XIYIML_FASHION_MNIST_DIR` 设为已解压 IDX 文件所在的目录，再运行相同的命令。权重路径的父目录应已存在。完整数据包括 60,000 张训练图像和 10,000 张测试图像。[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)

Set `XIYIML_FASHION_MNIST_DIR` to the directory containing all four extracted IDX files. Use `$env:XIYIML_FASHION_MNIST_DIR = "D:\Datasets\Fashion"` in PowerShell or `export XIYIML_FASHION_MNIST_DIR="/path/to/fashion"` in a POSIX shell. Run the same training and prediction commands.

```text
train-images-idx3-ubyte
train-labels-idx1-ubyte
t10k-images-idx3-ubyte
t10k-labels-idx1-ubyte
```
