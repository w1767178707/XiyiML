# Semeion 手写数字 · Handwritten digits

本项目使用随包提供的完整 Semeion 数据集。固定随机种子将 1,593 张 16×16 手写数字图像划分为 1,274 个训练样本和 319 个留出样本。线性分类器以交叉熵和 SGD 训练，导出 F32 SafeTensors 权重。预测命令单独加载权重，在同一留出集上报告正确数。

使用发布版 CLI 可在任意目录运行 `xiyiml new my-digits --example semeion`，进入 `my-digits` 后执行下方命令。使用源码 ZIP 时，可直接在本教程目录执行。

Generate a standalone project with `xiyiml new my-digits --example semeion` and enter it, or run the commands from this directory in the source tree. The example fits a linear classifier, saves F32 weights, and evaluates the same seeded holdout split in a separate process.

```sh
cargo run --release --offline -- train "my digit model.safetensors"
cargo run --release --offline -- predict "my digit model.safetensors"
```

已安装 CLI 和 Rust 工具链时，可将 `model.rs` 复制并改名，使用自己的源码和权重路径。路径含空格时请加引号。

With the CLI and Rust installed, you can move and rename the source file. Supply the same weight path when predicting.

```sh
xiyiml train "/path/to/my digits.rs" "/path/to/results/digits.safetensors"
xiyiml predict "/path/to/my digits.rs" "/path/to/results/digits.safetensors"
```
