# XiyiML (希夷) v0.1.7-alpha

[简体中文](https://github.com/w1767178707/XiyiML/blob/v0.1.7-alpha/README.md) · **English** · [Project homepage](https://w1767178707.github.io/XiyiML/en/) · [Releases](https://github.com/w1767178707/XiyiML/releases/tag/v0.1.7-alpha) · [crates.io](https://crates.io/crates/xiyiml/0.1.7-alpha) · [API](https://docs.rs/xiyiml/0.1.7-alpha/xiyiml/)

XiyiML is a Rust framework for research with artificial neural networks (ANNs) and spiking neural networks (SNNs). Both use the same tensors, automatic differentiation, training interfaces and SafeTensors weight files. The default CPU library has no third-party crate dependencies and forbids `unsafe` code.

**New in v0.1.7-alpha** Choose a Vulkan GPU by its capabilities, pause a spiking simulation between blocks, or let individual samples finish at different steps. This release also corrects integration, reset and gradient calculations for continuous-time Izhikevich neurons on GPUs with F64 support.

The [CPU library on crates.io](https://crates.io/crates/xiyiml/0.1.7-alpha) includes multicompartment Hodgkin–Huxley (HH) neurons. Get the [full source](https://github.com/w1767178707/XiyiML/releases/download/v0.1.7-alpha/xiyiml-0.1.7-alpha-source.zip) for the Vulkan extension, CLI and GPU examples.

| Goal | Where to start |
| --- | --- |
| Train your first model | Follow the offline denoising example below using bundled handwritten digits |
| Inspect weights or create a project | Try the [digit classifier](https://github.com/w1767178707/XiyiML/blob/v0.1.7-alpha/tutorials/semeion/README.en.md) or [clothing classifier](https://github.com/w1767178707/XiyiML/blob/v0.1.7-alpha/tutorials/fashion-mnist/README.en.md) with the Windows or Linux CLI |
| Define a network in Rust | [CPU operators](docs/ann-operators.md) · [Spiking networks](docs/snn.md) · [Datasets](docs/datasets.md) |
| Train a custom model on CPU and GPU | [Multiple inputs, outputs and gradients](docs/portable-training.md) · [Spiking models](docs/snn-gpu-graphs.md) · [Device limits](docs/gpu-coverage.md) |
| Fit a multicompartment HH model | [Morphology and synapses](docs/snn.md#hh-cable) · [Fit voltage traces on CPU or GPU](docs/gpu.md#hh-cable-training) |
| Run a custom spiking neuron | [Rust callbacks and device loops](docs/snn-flex-callback.md) · [Compact F16 and BF16 training](docs/gpu-precision.md) · [Check recorded device outputs](docs/snn-hardware.md#逐帧核对外部设备输出) |
| Work with GPU tensors | [Async readback](docs/portable-training.md#分开提交计算和读取结果) · [Dynamic windows](docs/portable-training.md#按设备张量决定多轴窗口) · [Verify training hardware](docs/distributed-training.md#在部署机器上验证训练) |
| Transfer a model or resume training | [PyTorch graph exchange](docs/graph-exchange.md) · [ONNX exchange](docs/graph-exchange.md#双向转换-onnx) · [GPU checkpoints](docs/gpu-resume.md) |
| Detect objects in your own photo | [YOLO26-XiyiML](https://github.com/w1767178707/YOLO26-XiyiML) · [Instructions and sample predictions](#application-example) |

## 1. Train your first model

Download the [example project](https://github.com/w1767178707/XiyiML/releases/download/v0.1.7-alpha/xiyiml-0.1.7-alpha-examples.zip) for this tutorial, or the [full source](https://github.com/w1767178707/XiyiML/releases/download/v0.1.7-alpha/xiyiml-0.1.7-alpha-source.zip) for all examples, the CLI and the optional GPU module. Verify the archive with `SHA256SUMS` from the same release, then open a terminal in the extracted folder containing `Cargo.toml`.

Install [rustup](https://rustup.rs/) and a system linker. On Windows, install the [MSVC build tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with the Windows SDK. On Ubuntu, install `gcc` and `libc6-dev`. The initial toolchain installation needs an internet connection.

```sh
rustup toolchain install 1.100.1 --profile minimal --component rustfmt --component clippy
```

This autoencoder reconstructs handwritten digits from noisy SEMEION images. The data ships with the project. Both commands work offline without Python.

```sh
cargo run --release --locked --offline --example real_vision -- denoise train data runs/denoise.safetensors
cargo run --release --locked --offline --example real_vision -- denoise eval data runs/denoise.safetensors
```

The training command prints `reload_exact=true` when every prediction matches after reloading the saved weights. The second command opens `runs/denoise.safetensors` in a new process and evaluates the model. [Read the model and data preparation code](examples/real_vision.rs).

The autoencoder compresses 256 pixels to 40 features through a 128-unit layer, then reconstructs 256 pixels through another 128-unit layer. In the v0.1.4-alpha reference run on 319 held-out images, mean squared error (MSE) fell from 0.198925 for the noisy inputs to 0.117293 for the reconstructions.

### Example models and results

[All tasks and reproduction steps](docs/real-world.md) · [Sequences and text](docs/real-sequences.md) · [Spoken digits and time series](docs/real-spikes.md) · [Run log and weight SHA-256 hashes](docs/real-results.json)

We trained each example on one CPU thread with v0.1.4-alpha and evaluated the saved weights in a separate process. Results apply to the documented data splits. Section 7 shows how to use the task IDs below.

| Task | Data and model architecture | Held-out result |
| --- | --- | --- |
| `denoise` | SEMEION denoising autoencoder, 256 → 128 → 40 → 128 → 256 | MSE 0.117293 |
| `cnn` | Fashion-MNIST, 4×4 convolution (stride 4, 12 channels) → 64 dense units → 10 classes | 8,757/10,000, 87.57% |
| `plif` | Fashion-MNIST, four horizontal strips → 128 PLIF units → mean firing rates → 10 classes | 8,407/10,000, 84.07% |
| `airfoil` | Airfoil noise regression, MLP with 32 and 16 hidden units | Mean absolute error (MAE) 1.694 dB |
| `seeds` | Three wheat varieties, MLP with 32 and 16 hidden units | 39/42, macro F1 0.9129 |
| `skin` | Binary classification of individual BGR pixels, MLP with 32 and 16 hidden units | 48,168/48,222, 99.89% |
| `air` | Monthly passenger forecasts, Mamba-3 → flatten → linear regression | MAE 15.382 thousand passengers |
| `power` | Electricity demand, 24 time points → 8-unit GRU → two classes | 992/1,029, 96.40% |
| `sms` | Message classification, 16-dimensional embeddings → two-head Transformer → mean readout | Accuracy 97.36%, spam F1 0.8978 |
| `alice` | Next-character prediction, 16-dimensional embeddings → 24-unit LSTM → linear layer | Perplexity 10.6867 |
| `semeion` | Handwritten digits, four frames → 96 IF units → flatten → 10 classes | 292/319, 91.54% |
| `weather` | Melbourne daily low forecasts, 32 LIF units → linear regression | MAE 1.737 °C |
| `shd` | SHD spoken digits, 12 frames → 96 PLIF units → 20 classes | 1,796/2,264, 79.33% |
| `cells` | Same wheat split, 30 fixed encoders → 14 features → linear readout | 21 to 39 correct out of 42 |

## 2. Install and use the CLI

A prebuilt executable is sufficient for the built-in demo and weight inspection. Install the Rust toolchain from section 1 to compile your own models.

| Distribution | Instructions |
| --- | --- |
| Windows x86-64 | Run the MSI installer or extract the portable ZIP. The default installation path is `%LOCALAPPDATA%\Programs\XiyiML\xiyiml.exe` |
| Debian / Ubuntu x86-64 | Run `sudo apt install ./xiyiml_0.1.7.alpha-1_amd64.deb` from the download directory |
| Portable Linux x86-64 | Extract `-linux-x86_64.tar.gz` and run `./xiyiml --version` from the extracted directory |
| Full source | Run the command below from the source root to build the CLI and check its version |

```sh
cargo run --release --locked --offline --manifest-path cli/Cargo.toml -- --version
```

The following commands use the executable built from source. For a packaged installation, change the first line to point to your executable. The Windows default is `$xiyi = "$env:LOCALAPPDATA\Programs\XiyiML\xiyiml.exe"`. For the DEB, use `xiyi=xiyiml`.

**Windows PowerShell**

```powershell
$xiyi = (Resolve-Path .\target\release\xiyiml.exe).Path
& $xiyi demo train demo.safetensors
& $xiyi inspect demo.safetensors
& $xiyi demo predict demo.safetensors
```

**Linux / macOS shell**

```sh
xiyi="$PWD/target/release/xiyiml"
"$xiyi" demo train demo.safetensors
"$xiyi" inspect demo.safetensors
"$xiyi" demo predict demo.safetensors
```

`demo train` fits `y = 2x + 1` and creates a new weight file. Choose an unused filename if you repeat the demo. `inspect` reads the SafeTensors header and lists parameter names, types and shapes. `demo predict` loads the built-in model and prints `5.0000` for `x = 2`.

## 3. Create an offline Rust project

Keep the `$xiyi` setting from section 2. In a writable directory, run `& $xiyi new my-model` in PowerShell or `"$xiyi" new my-model` on Linux or macOS. Choose a project directory that does not already exist.

```sh
cd my-model
cargo run --offline
```

Edit `src/model.rs` to change the network, training data and optimizer. `src/main.rs` saves and loads `linear.safetensors`. The project uses the local CPU library in `vendor/xiyiml/`, so you can move the directory as a unit. Add `--example semeion`, `--example fashion-mnist` or `--example spiking` to the `new` command to choose a template. Run `xiyiml datasets` to list other datasets and readers.

You can also edit a single Rust file. These commands create the model source, compile and train it, then load its weights for prediction. In PowerShell, replace `"$xiyi"` at the start of each line with `& $xiyi`.

```sh
"$xiyi" init-model models/regressor.rs
"$xiyi" train models/regressor.rs runs/regressor.safetensors
"$xiyi" predict models/regressor.rs runs/regressor.safetensors
```

## 4. Use XiyiML in an existing Rust application

Run `cargo add xiyiml@=0.1.7-alpha` in your Rust project to use the CPU library from crates.io. The [`.crate` on GitHub](https://github.com/w1767178707/XiyiML/releases/download/v0.1.7-alpha/xiyiml-0.1.7-alpha.crate) contains the same standalone CPU package for offline use.

For a local dependency, extract the full source archive or the standalone `.crate` next to your application directory. Merge the dependency below into your application’s `Cargo.toml` and adjust the path as needed.

```toml
[dependencies]
xiyiml = { path = "../xiyiml-0.1.7-alpha", version = "=0.1.7-alpha" }
```

Copy `demo.safetensors` from section 2 into the application root and create `examples/predict.rs`. Parameter names, shapes and data types must match the saved weights.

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

Run `cargo run --offline --example predict` from the application root. The shape `[1, 1]` represents one sample with one feature. `Tensor::new` and `Linear::new` default to F64. To use F32, convert both the model and its floating-point inputs.

## 5. Build ANNs and SNNs

Run the following examples from the full source root.

- **ANNs** use `Sequential` to combine linear layers, convolutions and activations. Explore [regression](examples/regression.rs), [weight deployment](examples/deploy_weights.rs) and [Mamba-3 sequence modeling](docs/mamba3.md).
- **SNNs** can include `SpikingLayer` in the same `Sequential` model. The example below projects two-channel event sequences into LIF neurons with a learned time constant and uses mean firing rates for classification.

```sh
cargo run --release --locked --offline --example spiking_classifier -- train spiking.safetensors
cargo run --release --locked --offline --example spiking_classifier -- predict spiking.safetensors
```

Reset neuron state between independent sequences. You can carry membrane voltage between consecutive chunks of a single sequence. See [state and training](docs/snn.md), [event framing](docs/snn-events.md) and [ANN-to-SNN conversion](docs/snn-conversion.md).

### Model dendrites and synapses with HH

Use `HhMorphology` to connect somas and dendrites, then add synapses to `HhCable`. Each compartment has its own membrane and ion channel parameters. You can fit these parameters to voltage traces, carry state between time windows and train continuous geometry parameters. For higher derivatives on the CPU, enable `with_higher_order(true)`.

To grow or prune branches between training stages, use `HhModelEdit` to resize adjacent linear layers and migrate optimizer history for retained compartments. Gradients stop at the edit. See [building a circuit](docs/snn.md#hh-cable), [editing multiple layers](docs/snn.md#编辑多层模型) and [staged GPU training](docs/gpu.md#多层-hh-和相邻投影).

### Exchange inference graphs with PyTorch

Use `ForwardGraph::save_exchange` to store the graph and weights in a single SafeTensors file. Reload it with `nn::GraphArchive::load`. This example exports a convolutional classifier and runs it with a different batch size.

```sh
cargo run --release --locked --offline --example graph_exchange -- export-cnn images.safetensors 1
cargo run --release --locked --offline --example graph_exchange -- predict-cnn images.safetensors 3
```

The [Python helper](tools/xiyi_graph.py) requires PyTorch and SafeTensors. Use `load_graph` to read a Rust export or `export_graph` to trace a trusted local PyTorch model. The format supports linear layers, convolutions, BatchNorm2d in evaluation mode, pooling and selected branch and shape operations. See the [graph exchange guide](docs/graph-exchange.md) for the full list.

## 6. Switch between CPU and Vulkan GPU

The full source tree includes `crates/xiyiml-gpu` with its own Cargo workspace and lockfile. The standalone CPU library, CLI-generated offline projects and examples ZIP omit this module. You need a GPU and driver with Vulkan compute support. Fetch dependencies online once to build the extension offline.

```sh
cargo fetch --locked --manifest-path crates/xiyiml-gpu/Cargo.toml
cargo run --release --locked --offline --manifest-path crates/xiyiml-gpu/Cargo.toml --example placement
cargo run --release --locked --offline --manifest-path crates/xiyiml-gpu/Cargo.toml --example placement -- --gpu
```

The `placement` example uses `model.on(device)?` with the same F32 parameters and inputs in both runs. The first run selects CPU. The `--gpu` flag selects Vulkan for the second run.

To choose a device, inspect `Gpu::adapter_profiles()?` before creating a context. `Gpu::new()?` tries discrete GPUs first. For double precision, use `Gpu::select_adapter(|p| p.shader_f64)?`. The same F32 API works across compatible Vulkan devices. Check [driver requirements](docs/gpu.md) and [test your hardware](docs/distributed-training.md#在部署机器上验证训练) before choosing a precision mode.

The [fit_cable example](https://github.com/w1767178707/XiyiML/blob/v0.1.7-alpha/crates/xiyiml-gpu/examples/fit_cable.rs) fits synthetic voltage traces for two neurons connected by a synapse. Run it with `cpu` first, then replace `cpu` with `gpu` to use Vulkan. Add `--implicit` for the fully implicit solver or `--geometry` to train morphology parameters.

```sh
cargo run --release --locked --offline --manifest-path crates/xiyiml-gpu/Cargo.toml --example fit_cable -- cpu
```

**Custom models** can define branches, gates and residual connections with `ForwardGraph` in `Module::forward_graph`. Use `device.bind_module(&model)?` if the model borrows layers. This example trains a classifier on the GPU, saves its weights, then reloads them on the CPU and checks the predicted classes. Choose an unused output filename.

```sh
cargo run --release --locked --offline --manifest-path crates/xiyiml-gpu/Cargo.toml --example custom -- custom.safetensors
```

For **multiple inputs and custom losses**, build a graph with `ForwardGraph::build_multi` and reuse subgraphs with `call_graph` or `call_module`. Bind it with `device.bind_graph(&graph)?`. Use `forward_multi` for all outputs, `vjp` for input and parameter gradients, `step_objective` for a scalar objective or `step_gradients` to supply a gradient for each output.

For **custom layers and higher derivatives**, use `GpuRegistry::register_graph` to express a layer in terms of supported operations. The graph supplies Jacobian-vector products (JVPs) and Hessian-vector products (HVPs) automatically. Raw `GpuOperator` callbacks still need explicit higher-order rules. The CPU library provides `autograd::module_vjp`, `module_jvp` and `module_hessian_vector_product` directly. See the [custom scaling layer and joint derivatives](docs/portable-training.md#自定义模型和二阶导数).

**Precision and device support** `device.bind(&model)?` selects precision from the weights. F32 models can use I64 embedding indices. F64 graphs require `shaderFloat64`, F64 inputs and F64 weights. Check [operator coverage](docs/gpu-coverage.md) before binding. Use `gpu.bind_sequence_f64` to train on time-major sequences of different lengths in one Adam session.

On an F32 `Accelerated` model, call `supports_training()` to check training support. Unsupported layers cause a binding error. If you explicitly select `hybrid`, graphs containing CPU layers support inference only. Call `sync_to_cpu()?` before reusing the original CPU model after training. See the [GPU guide](docs/gpu.md).

- [Spiking graphs](docs/snn-gpu-graphs.md) support trainable spiking cross-attention. Online training through time (OTTT) can update per frame or sum frame gradients with `step_accumulated` for one SGD update. [Checkpoints](docs/gpu-resume.md) preserve voltages, traces and locked dropout masks.
- For variable-length inference, `bind_masked_loop` retains the stop mask between calls to `advance()`. The host schedules blocks. When several outputs change shape, [resolve their dimensions together](docs/snn-flex-callback.md#按设备给出的秩和轴长精确分配) before allocating the final buffers.
- [Distributed training](docs/distributed-training.md) supports microbatches and optimizer sharding. Communication runs through the host, and each GPU holds a full model replica. Autoregressive inference can use a fixed-capacity [KV cache](docs/gpu-decode.md).

## 7. Reproduce real-data tasks

[Vision and tabular data](docs/real-world.md) · [Sequences and text](docs/real-sequences.md) · [Spoken digits and time series](docs/real-spikes.md)

From the full source or examples project root, use the Python 3.11+ standard library to prepare external datasets. Rust handles CPU training and evaluation. The first command downloads and verifies data. The other two train and evaluate offline using the cache. On Windows you can replace `python` with `py -3.11`.

```sh
python tools/real_world.py --prepare-only
python tools/real_world.py --offline --out runs/first
python tools/real_world.py --offline --out runs/first --eval
```

Use an empty output directory for each training run. The scripts write `runs/first/train.json` and `runs/first/eval.json`. Keep the data cache and run directories private because they may contain source text.

### Run individual examples

Use `--prepare-only` above to prepare the data. You can skip that step for `denoise` in section 1 and `semeion` below, which use bundled data. For full Fashion-MNIST, you can also [download the IDX archive](https://github.com/w1767178707/XiyiML/releases/download/v0.1.7-alpha/xiyiml-fashion-mnist-idx.zip) and extract it to `data/fashion`.

```sh
cargo run --release --locked --offline --example real_vision -- cnn train data runs/cnn.safetensors
cargo run --release --locked --offline --example real_tabular -- seeds train data runs/seeds.safetensors
cargo run --release --locked --offline --example real_tabular -- cells train data runs/cells
cargo run --release --locked --offline --example real_sequences -- train data/sequences sms
cargo run --release --locked --offline --example real_spikes -- shd data/spikes runs/spikes
```

- For [vision](examples/real_vision.rs) and [tabular data](examples/real_tabular.rs), the task ID precedes `train`. Replace `cnn` with `plif` or `seeds` with `airfoil` or `skin` and change the weight filename accordingly. The [30 encoders](examples/real_tabular/cells.rs) use `cells` and an output directory. Replace `train` with `eval` to evaluate saved weights.
- For [sequences and text](examples/real_sequences.rs), the last argument can be `air`, `power`, `sms` or `alice`. Omit it to run all four. Replace `train` with `eval` to load weights from the same directory.
- For [spiking models](examples/real_spikes.rs), replace `shd` with `semeion`, `weather` or `all`. Append `eval` to evaluate saved weights.

The full workflow covers 11 data sources, 13 training tasks and 30 readout experiments, producing 43 weight files. Check the splits and evaluation metrics first. Versions, platforms and floating-point rounding can affect weight hashes.

## Application example

[**YOLO26-XiyiML**](https://github.com/w1767178707/YOLO26-XiyiML) is a standalone Rust application for object detection, instance segmentation, human pose estimation, oriented object detection and semantic segmentation. It uses XiyiML for training and inference and SafeTensors for checkpoints and deployment weights. The network runs on the CPU by default, with optional Vulkan support for forward and backward passes.

These three models process the same image from the COCO8 validation set.

| Object detection | Instance segmentation | Human pose estimation |
| :---: | :---: | :---: |
| ![Bounding boxes around a person and an umbrella](https://raw.githubusercontent.com/w1767178707/YOLO26-XiyiML/v0.1.0/docs/prediction.png) | ![Separate masks for the person and the umbrella](https://raw.githubusercontent.com/w1767178707/YOLO26-XiyiML/v0.1.0/docs/images/segment.png) | ![Body keypoints connected by a skeleton](https://raw.githubusercontent.com/w1767178707/YOLO26-XiyiML/v0.1.0/docs/images/pose.png) |

Download the executable for your platform and the detector weights `yolo26n.safetensors` from the [YOLO26-XiyiML release](https://github.com/w1767178707/YOLO26-XiyiML/releases/tag/v0.1.0). Put the executable in `bin/` and the weights in `weights/`. Place `photo.jpg` alongside those two directories and run the command for your platform.

| Platform | Command |
| --- | --- |
| Windows x64 · PowerShell | `.\bin\yolo26.exe predict source=photo.jpg out=results` |
| Linux x86-64 · Bash | `chmod +x bin/yolo26 && ./bin/yolo26 predict source=photo.jpg out=results` |

Open `results/` to see the annotated image and `predictions.json`. To use Vulkan, append `device=gpu` to the prediction command.

[Fine-tune a model on your own data](https://github.com/w1767178707/YOLO26-XiyiML/blob/v0.1.0/README.en.md#training-and-deployment) · [Read and write model weights in Rust with XiyiML](https://github.com/w1767178707/YOLO26-XiyiML/blob/v0.1.0/examples/native.rs)

## Tests and documentation

Run these commands from the full source root to test the CPU workspace and generate local API documentation. See the [workspace layout](docs/workspace.md) and [testing guide](docs/testing.md).

```sh
cargo test --workspace --all-targets --locked --offline
cargo test --workspace --doc --locked --offline
cargo doc --locked --offline --no-deps --open
```

## License

The framework code uses Apache License 2.0. SEMEION data uses CC BY 4.0 and Fashion-MNIST data uses the MIT license. See the [license](LICENSE) and the source and attribution notices in `datasets/`.

[简体中文](README.md) · **English**
