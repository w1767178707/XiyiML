# XiyiML (希夷) v0.1.2-alpha

[简体中文](README.md) · **English** · [Project homepage](https://w1767178707.github.io/XiyiML/en/) · [Download v0.1.2-alpha](https://github.com/w1767178707/XiyiML/releases/tag/v0.1.2-alpha)

XiyiML is a pure Rust AI research framework for CPU tensors, automatic differentiation, model training, and inference. The runtime has no third-party dependencies and forbids `unsafe` code. **SafeTensors** is the default weight format.

## Choose a download

| Goal | Release file |
| --- | --- |
| Install the CLI on Windows x86_64 | `xiyiml-0.1.2-alpha-windows-x86_64.msi` |
| Install on Ubuntu or Debian x86_64 | `xiyiml_0.1.2.alpha-1_amd64.deb` |
| Run without installing | The Windows `-portable.zip` or Linux `.tar.gz` includes the executable and license. You can also download the standalone executable for your platform |
| Build or modify the framework and CLI | `xiyiml-0.1.2-alpha-source.zip` |
| Use the library in an existing Rust application | [xiyiml on crates.io](https://crates.io/crates/xiyiml/0.1.2-alpha), the offline `xiyiml-0.1.2-alpha.crate` package, or the source ZIP |

The CLI embeds the complete Rust library source and a runnable training example. The platform binary is all you need to run the CLI, inspect weights, or try the example. Compiling your own Rust model requires a Rust toolchain. The accompanying `SHA256SUMS` lists the SHA-256 digest for each release file.

## 1. Start the CLI

Choose one of the following options. The commands use `$xiyi` to refer to the executable you selected.

### Windows installer or portable binary

Double-click the MSI to install for the current user. In PowerShell, run the program from its default location.

```powershell
$xiyi = "$env:LOCALAPPDATA\Programs\XiyiML\xiyiml.exe"
& $xiyi --version
```

For the portable ZIP, run these commands from the download directory.

```powershell
Expand-Archive .\xiyiml-0.1.2-alpha-windows-x86_64-portable.zip -DestinationPath .\xiyiml-portable
$xiyi = (Resolve-Path .\xiyiml-portable\xiyiml.exe).Path
& $xiyi --version
```

For the standalone EXE, set `$xiyi` to `(Resolve-Path .\xiyiml-0.1.2-alpha-windows-x86_64.exe).Path`. To uninstall the MSI, open **Installed apps** in Windows.

### Linux installer or portable binary

On Ubuntu or Debian, install the local DEB from the download directory. You can then run `xiyiml` from any directory. The command uses the GitHub Releases filename. For a locally built DEB, replace `0.1.2.alpha` in the filename with `0.1.2~alpha`.

```sh
sudo apt install ./xiyiml_0.1.2.alpha-1_amd64.deb
xiyi=xiyiml
"$xiyi" --version
```

The portable archive contains a static x86_64 Linux executable that also runs on Alpine.

```sh
tar -xzf xiyiml-0.1.2-alpha-linux-x86_64.tar.gz
xiyi="$PWD/xiyiml-0.1.2-alpha-linux-x86_64/xiyiml"
"$xiyi" --version
```

For the standalone Linux binary, run these commands in its directory.

```sh
chmod +x xiyiml-0.1.2-alpha-linux-x86_64
xiyi="$PWD/xiyiml-0.1.2-alpha-linux-x86_64"
"$xiyi" --version
```

Remove the DEB with `sudo apt remove xiyiml`. Your model projects and weight files live in your working directories.

### Build and run directly from source

Extract the source ZIP and enter `xiyiml-0.1.2-alpha`. The project uses the Rust 2024 edition and pins Rust 1.100.1. Install rustup before your first build. Windows also needs the MSVC build tools and Windows SDK. On minimal Ubuntu installations, `sudo apt install gcc libc6-dev` supplies the system linker and development files. [Install rustup](https://rustup.rs/) · [Windows build tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)

```sh
rustup toolchain install 1.100.1 --profile minimal --component rustfmt --component clippy
cargo build --release --locked --offline
cargo build --release --locked --offline --manifest-path cli/Cargo.toml
cargo run --release --locked --offline --manifest-path cli/Cargo.toml -- --version
cargo run --release --locked --offline --manifest-path cli/Cargo.toml -- demo train from-source.safetensors
cargo run --release --locked --offline --manifest-path cli/Cargo.toml -- demo predict from-source.safetensors
```

These commands build the library and CLI, print `XiyiML 0.1.2-alpha`, then train and run inference directly from source. The first run writes `from-source.safetensors` and predicts `5.0000`. The current workspace builds into the root target directory. Set `$xiyi = (Resolve-Path .\target\release\xiyiml.exe).Path` in Windows PowerShell, or `xiyi="$PWD/target/release/xiyiml"` on Linux.

## 2. Train, inspect weights, and run inference

Run the three commands below in a writable directory. The built-in example fits `y = 2x + 1` to three samples using SGD, saves the linear layer’s parameters, then constructs a fresh model in another process to predict the value at `x = 2`.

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

`inspect` reads only the SafeTensors header. This model has `bias` (F64, shape `[1]`) and `weight` (F64, shape `[1, 1]`). The final prediction is **`5.0000`**. Choose a new filename to train again. `demo train` protects existing files. `demo predict` uses the built-in linear model architecture. `inspect` also works with other compatible weight files. Use `--help` for commands and `--license` for the license text.

## 3. Create an offline Rust project

Create a new project in a writable directory with `& $xiyi new my-model` on Windows or `"$xiyi" new my-model` on Linux. Once the Rust toolchain described above is installed, run the project.

```sh
cd my-model
cargo run --offline
```

The application writes `linear.safetensors` and prints `5.0000`. Edit `src/model.rs` to change the training data, layer, optimizer, or prediction logic. `src/main.rs` handles saving and reloading. The complete library lives in `vendor/xiyiml/` and uses a relative path dependency. You can move the whole project or continue building it after uninstalling the CLI.

### Run a model from any directory

With the Rust toolchain installed, use `init-model` to create a standalone Rust program at a path of your choice. Edit the layers, data and optimizer in that file. Run the following commands from a writable directory. Linux users can set `xiyi` as in step 1.

```sh
"$xiyi" init-model "my models/regressor.rs"
"$xiyi" train "my models/regressor.rs" "saved weights/run 1.safetensors"
"$xiyi" predict "my models/regressor.rs" "saved weights/run 1.safetensors"
```

In PowerShell, use the executable selected in step 1.

```powershell
& $xiyi init-model "my models/regressor.rs"
& $xiyi train "my models/regressor.rs" "saved weights/run 1.safetensors"
& $xiyi predict "my models/regressor.rs" "saved weights/run 1.safetensors"
```

Choose the source and weight paths independently. Both accept absolute paths or paths relative to the current directory, with any filename or extension. `init-model` and `train` create missing parent directories. The generated model reads and writes SafeTensors weights by default.

The CLI compiles the model offline and passes the action and weights path to its `main`. Subsequent runs reuse the build cache. Set `XIYIML_CACHE_DIR` to choose its location. If an existing project's `src/model.rs` only defines `train` and `predict`, you can move it anywhere and append `--module` to both commands. For models with additional Cargo dependencies, use their own manifest with `cargo run --manifest-path`.

### Train on bundled datasets

| Dataset | Included offline | Sample project |
| --- | --- | --- |
| SEMEION | All 1,593 binary 16 × 16 handwritten digits | [Handwritten digit classification](https://github.com/w1767178707/XiyiML/tree/v0.1.2-alpha/tutorials/semeion) |
| Fashion-MNIST | 1,000 training and 200 test images, balanced across the ten original classes | [Fashion classification](https://github.com/w1767178707/XiyiML/tree/v0.1.2-alpha/tutorials/fashion-mnist) |

Generate an editable project with the installed or portable CLI. In PowerShell, replace `"$xiyi"` with `& $xiyi`.

```sh
"$xiyi" new digits --example semeion
cargo run --release --offline --manifest-path digits/Cargo.toml -- train digits.safetensors
cargo run --release --offline --manifest-path digits/Cargo.toml -- predict digits.safetensors
"$xiyi" new fashion --example fashion-mnist
cargo run --release --offline --manifest-path fashion/Cargo.toml -- train clothes.safetensors
cargo run --release --offline --manifest-path fashion/Cargo.toml -- predict clothes.safetensors
```

For all 60,000 training and 10,000 test images, extract the full Fashion-MNIST ZIP and set `XIYIML_FASHION_MNIST_DIR` to the directory containing the four uncompressed IDX files before running the fashion project. The library also accepts individual uncompressed MNIST-format image and label paths via `datasets::load_mnist_idx`. [Full Fashion-MNIST ZIP](https://github.com/w1767178707/XiyiML/releases/download/v0.1.2-alpha/xiyiml-fashion-mnist-idx.zip) · [Torchvision datasets](https://docs.pytorch.org/vision/stable/datasets.html)

## 4. Use XiyiML in an existing Rust application

In this source workspace, run `cargo run --locked --offline -p xiyiml-cli -- datasets` to find vision, text and audio readers. Generate editable training projects with `new <directory> --example ag-news` or `new <directory> --example yesno`. [Dataset guide](docs/datasets.md) · [CPU operator coverage](docs/ann-operators.md) · [Workspace layout](docs/workspace.md)

Run these commands from your application root to add the exact library version from crates.io and fetch the dependencies for the offline example below.

```sh
cargo add xiyiml@=0.1.2-alpha
cargo fetch --locked
```

For offline use, extract the source ZIP beside your application, or unpack the library with `tar -xf xiyiml-0.1.2-alpha.crate`. Both give you a directory named `xiyiml-0.1.2-alpha`. Add the dependency below to the existing `[dependencies]` section of your application’s `Cargo.toml`. Adjust `path` if you use a different layout.

```toml
[dependencies]
xiyiml = { path = "../xiyiml-0.1.2-alpha", version = "=0.1.2-alpha" }
```

To use the model trained in step 2 in your own application, place `demo.safetensors` at the application root and create `examples/predict.rs` with the following code.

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

Run `cargo run --offline --example predict` from the application root. It should print `5.0000`. The shape `[1, 1]` represents one sample with one input feature.

Use `save_weights` to export a model. Build the receiving model with matching parameter names, shapes, and data types. `Tensor::new` and `Linear::new` default to F64. For F32, select F32 for the inputs, targets, training model, and inference model. To resume the optimizer and training progress, save a full checkpoint with `checkpoint::save_training_checkpoint_with_metadata`.

From the extracted framework directory, try F32 deployment and generate the local API reference.

```sh
cargo run --release --locked --offline --example deploy_weights -- export model.safetensors
cargo run --release --locked --offline --example deploy_weights -- predict model.safetensors
cargo doc --locked --offline --no-deps --open
```

## CPU capabilities

| Area | Available features |
| --- | --- |
| Tensors and differentiation | F16, BF16, F32, F64, I64, and Bool, views, broadcasting, reverse-mode differentiation, Jacobians, Hessians, and vector products |
| Models | Linear, convolutional, normalization, embedding, recurrent, and attention layers, Transformers, variable-length sequences, and KV caches |
| Training | SGD, Adam, AdamW, learning-rate scheduling, mixed precision, data loading, gradient accumulation, validation, early stopping, and checkpoint recovery |
| Inference and research | SafeTensors weight exchange, INT8 quantization, CPU profiling, sparse operations, linear algebra, FFTs, and probability distributions |

For minibatch training and early stopping, see the regression example. For deployment in separate processes, see the weights example. [Regression](examples/regression.rs) · [Weight deployment](examples/deploy_weights.rs)

Run `cargo run --locked --offline --example cpu_operators` inside the extracted source or crate to try in-place ReLU, a forward and backward pass on two CPU workers, GRU state and an FP8 dot product. The FP8 example prints `1.25`. [Example source](examples/cpu_operators.rs)

## Verify the release

The source ZIP ships workspace tests, examples and PyTorch reference data. Run these commands from the extracted directory to reproduce the checks offline. The crates.io package also includes the public library’s tests. [Testing guide](docs/testing.md)

```sh
cargo test --workspace --all-targets --locked --offline
cargo test --workspace --doc --locked --offline
```

## License

The framework code uses Apache License 2.0. SEMEION uses CC BY 4.0 and Fashion-MNIST uses the MIT license. The bundled datasets directory includes provenance, sampling details, and attribution. [License text](LICENSE)
