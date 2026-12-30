# Semeion handwritten digits

[简体中文](README.md) · **English** · [XiyiML v0.1.7-alpha](../../README.en.md)

Classify 16 × 16 handwritten digits using the full Semeion dataset included with XiyiML. A shuffle with seed 17 divides 1,593 images into 1,274 training images and 319 held-out images.

The F32 classifier flattens each image and applies `Linear(256, 10)`. It trains for 12 epochs with cross-entropy and SGD, using a learning rate of 0.15 and batches of up to 64 images.

## Run offline

With the [full source](../../README.en.md), open a terminal in `tutorials/semeion` and skip the project creation commands. Edit [model.rs](model.rs) to change the classifier.

If you have the XiyiML CLI and Rust toolchain installed, you can instead create a standalone project in a new directory. The generated project uses `src/main.rs`.

```sh
xiyiml new my-digits --example semeion
cd my-digits
```

From the chosen project directory, run both commands with the same weight path.

```sh
cargo run --release --offline -- train "my digit model.safetensors"
cargo run --release --offline -- predict "my digit model.safetensors"
```

`train` saves the weights in SafeTensors format. `predict` starts a fresh process and loads those weights. Check that both runs report the same number correct out of 319 under `Held-out digits` and the same first prediction.

## Run a single Rust file

With the CLI and Rust installed, you can copy and rename the model source. Replace the sample paths below, create the output directory first and quote paths that contain spaces.

```sh
xiyiml train "/path/to/my digits.rs" "/path/to/results/digits.safetensors"
xiyiml predict "/path/to/my digits.rs" "/path/to/results/digits.safetensors"
```
