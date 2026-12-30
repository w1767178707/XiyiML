# Semeion 手写数字分类

**简体中文** · [English](README.en.md) · [XiyiML v0.1.7-alpha](../../README.md)

使用随包的完整 Semeion 数据集识别 16 × 16 手写数字。示例以随机种子 17 打乱 1,593 张图像，将其中 1,274 张用于训练，319 张留作评估。

F32 分类器先展平图像，再用 `Linear(256, 10)` 输出十个数字类别的分数。训练使用交叉熵和 SGD，学习率为 0.15，每批最多 64 张图像，共训练 12 轮。

## 离线运行

已有[完整源码](../../README.md)时，直接进入 `tutorials/semeion`，跳过下面的建项目命令。模型定义见 [model.rs](model.rs)。

已安装 XiyiML CLI 和 Rust 工具链时，也可以在新目录创建独立工程。生成的模型源码位于 `src/main.rs`。

```sh
xiyiml new my-digits --example semeion
cd my-digits
```

在选定的项目目录中依次运行以下命令，两次使用同一个权重路径。

```sh
cargo run --release --offline -- train "my digit model.safetensors"
cargo run --release --offline -- predict "my digit model.safetensors"
```

`train` 将权重保存为 SafeTensors 文件，`predict` 在另一个进程中重新加载权重。两次输出的 `Held-out digits` 都应显示相同的正确数和 319 张样本总数，首张图像的预测也应一致。

## 直接运行单个 Rust 文件

已安装 CLI 和 Rust 时，可以复制模型源码并改名。请先创建输出目录，按实际位置修改下方路径。路径中有空格时请保留引号。

```sh
xiyiml train "/path/to/my digits.rs" "/path/to/results/digits.safetensors"
xiyiml predict "/path/to/my digits.rs" "/path/to/results/digits.safetensors"
```
