# XiyiML workspace

从仓库根目录构建。七个成员共用根目录的 `Cargo.lock`、Rust 工具链和 `target/`。应用继续依赖 `xiyiml`，现有的张量、模型、数据集和 SafeTensors 导入路径保持兼容。

| 成员 | 职责 | 库入口 |
| --- | --- | --- |
| `xiyiml-core` | 公共错误类型、数据类型、数值精度转换和可复现随机数 | `src/foundation.rs` |
| `xiyiml-cpu-ann` | CPU 数值内核、张量和自动求导、神经网络、训练推理和权重 I/O | `src/cpu_ann.rs` |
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

三个内部库的 manifest 位于 `crates/`，通过 `[lib].path` 指向唯一实现。生产依赖从数据集到 CPU 后端、从 CPU 后端到核心库单向流动。数据集和应用共享同一个 `Tensor` 类型和计算图。公共数值类型在核心库实现，CPU 专用的模型和反向传播放在后端。在核心库单独执行 `cargo test -p xiyiml-core` 即可验证公共数值层。

源码 ZIP 保留 workspace。离线 SDK 和 crates.io 库包使用相同的模块源码。在 Windows 执行 `py -3.11 packaging/source.py artifacts/dist`，在 Linux 执行 `python3 packaging/source.py artifacts/dist`，即可生成源码 ZIP 与独立库包。需要检查提交给注册表的工程时，可附加 `--registry-source artifacts/registry` 将它写入新目录。测试和数值对照数据的运行方法见[测试说明](testing.md)。

The workspace has seven members and one lockfile. Applications import the public `xiyiml` crate. The dataset readers use the CPU backend's tensor type directly, and the backend depends on the core crate for shared types, precision conversions, errors and randomness. The CLI and training projects consume the public API. Use the commands above to build the workspace, run all targets and doctests, or inspect the dataset catalog.
