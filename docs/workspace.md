# XiyiML workspace

从仓库根目录构建。八个成员共用根目录的 `Cargo.lock`、Rust 工具链和 `target/`。应用通过 `xiyiml` 访问张量、模型、数据集和 SafeTensors。

| 成员 | 职责 | 库入口 |
| --- | --- | --- |
| `xiyiml-core` | 公共错误类型、数据类型、数值精度转换和可复现随机数 | `src/foundation.rs` |
| `xiyiml-cpu-ann` | CPU 数值内核、张量和自动求导、神经网络、训练推理和权重 I/O | `src/cpu_ann.rs` |
| `xiyiml-cpu-snn` | CPU 脉冲神经元、替代梯度、跨时间步训练和发放率读出 | `src/snn/mod.rs` |
| `xiyiml-datasets` | 官方数据格式的本地读取器、随包数据和样本到张量的转换 | `src/dataset_api.rs` |
| `xiyiml` | 向应用提供稳定公共 API，重导出后端与数据集 | `src/lib.rs` |
| `xiyiml-cli` | 命令行、源码运行器和离线项目生成 | `cli/src/main.rs` |
| `semeion-digits`、`fashion-mnist-classifier` | 可运行的训练与推理工程 | `tutorials/` |

```sh
cargo build --workspace --locked --offline
cargo test --workspace --all-targets --locked --offline
cargo test --workspace --doc --locked --offline
cargo run -p xiyiml-cli --locked --offline -- datasets
```

四个内部库的 manifest 位于 `crates/`。数据集和脉冲神经元复用 CPU 后端的 `Tensor` 和自动微分图，后端依赖核心库的公共数值类型。在核心库单独执行 `cargo test -p xiyiml-core` 即可验证公共数值层。

源码 ZIP 保留 workspace。离线 SDK 和 crates.io 库包使用相同的模块源码。在 Windows 执行 `py -3.11 packaging/source.py artifacts/dist`，在 Linux 执行 `python3 packaging/source.py artifacts/dist`，即可生成源码 ZIP 与独立库包。需要检查提交给注册表的工程时，可附加 `--registry-source artifacts/registry` 将它写入新目录。测试和数值对照数据的运行方法见[测试说明](testing.md)。

The workspace has eight members and one lockfile. Applications import the public `xiyiml` crate. The spiking backend and dataset readers share the CPU tensor type and automatic differentiation graph. The CPU tensor backend depends on the core crate for shared types, precision conversions, errors and randomness. The CLI and training projects consume the public API.

## 可选 GPU 扩展 · Optional GPU extension

`crates/xiyiml-gpu` 是希夷的可选加速模块，通过路径依赖复用根目录的 `xiyiml`。`Accelerate` 为现有模型添加 `accelerate(&gpu)`，通过 `Sequential` 和自定义 `ForwardGraph` 的操作与配置选择设备内核。它有独立的 Cargo 工作区和锁文件，默认 CPU 构建和离线测试不会解析 GPU 依赖。完整源码包含扩展，单独的 CPU crate 和离线 SDK 不包含扩展。[构建、训练与实机验证](gpu.md)

`crates/xiyiml-gpu` is an optional accelerator that depends on the root `xiyiml` crate by path. The `Accelerate` extension trait adds `accelerate(&gpu)` to existing models and uses the layers and operations of `Sequential` and user-defined `ForwardGraph` programs to select device kernels. Its separate workspace and lockfile keep GPU dependencies out of offline CPU builds and tests. The extension ships in the full source tree. The standalone CPU crate and offline SDK omit it. [Build, train and verify on hardware](gpu.md)
