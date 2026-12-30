# Fashion-MNIST clothing classification

[简体中文](README.md) · **English** · [XiyiML v0.1.7-alpha](../../README.en.md)

Classify a 28 × 28 image into one of ten clothing categories. The bundled subset uses Fashion-MNIST’s original split with 100 training images and 20 test images per class, giving 1,000 training images and 200 test images.

The F32 network flattens each image and applies `Linear(784, 32) → Tanh → Linear(32, 10)`. It trains for eight epochs with cross-entropy and SGD, using a learning rate of 0.12 and batches of up to 64 images.

## Run offline

With the [full source](../../README.en.md), open a terminal in `tutorials/fashion-mnist` and skip the project creation commands. Edit [model.rs](model.rs) to change the classifier.

If you have the XiyiML CLI and Rust toolchain installed, you can instead create a standalone project in a new directory. The generated project uses `src/main.rs`.

```sh
xiyiml new my-fashion --example fashion-mnist
cd my-fashion
```

From the chosen project directory, run both commands with the same weight path.

```sh
cargo run --release --offline -- train "my clothing model.safetensors"
cargo run --release --offline -- predict "my clothing model.safetensors"
```

`train` saves the weights in SafeTensors format. `predict` starts a fresh process and loads those weights. Check that both runs report the same number correct out of 200 under `Test images` and the same first prediction.

## Run a single Rust file

With the CLI and Rust installed, you can copy and rename the model source. Replace the sample paths below, create the output directory first and quote paths that contain spaces.

```sh
xiyiml train "/path/to/clothing classifier.rs" "/path/to/results/fashion.safetensors"
xiyiml predict "/path/to/clothing classifier.rs" "/path/to/results/fashion.safetensors"
```

## Use the full dataset

Download the [IDX archive](https://github.com/w1767178707/XiyiML/releases/download/v0.1.7-alpha/xiyiml-fashion-mnist-idx.zip) or get the data from [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist). Extract all four files into one directory.

```text
train-images-idx3-ubyte
train-labels-idx1-ubyte
t10k-images-idx3-ubyte
t10k-labels-idx1-ubyte
```

Set the directory in the same shell for both commands. Use PowerShell on Windows or the POSIX shell on Linux and macOS.

```powershell
$env:XIYIML_FASHION_MNIST_DIR = "D:\Datasets\Fashion"
```

```sh
export XIYIML_FASHION_MNIST_DIR="/path/to/fashion"
```

Repeat the training and prediction commands with a new weight filename. The model now uses 60,000 training images and 10,000 test images. Unset `XIYIML_FASHION_MNIST_DIR` to return to the bundled subset.
