# 运行发行版测试 · Testing a release

源码 ZIP 和 Git 标签包含整个 workspace 的测试、示例和对照数据。解压源码并进入包含根 `Cargo.lock` 的目录，执行以下命令。安装固定版本的 Rust 工具链后，两条命令均可离线运行。

The source ZIP and Git tag include the workspace tests, examples and reference fixtures. Run these commands from the workspace root after installing its pinned Rust toolchain.

```sh
cargo test --workspace --all-targets --locked --offline
cargo test --workspace --doc --locked --offline
```

从 crates.io 或 GitHub 下载的 `.crate` 也包含公共库的集成测试和对应参考值。解压后运行下列命令。CLI 和 workspace 成员之间的集成测试在源码 ZIP 中运行。应用使用 `cargo add` 引入库时，Cargo 只构建应用所需的目标。

The published crate ships the public library’s integration tests and reference values. Run the commands below inside the unpacked crate. The workspace ZIP also exercises the CLI and cross-crate type compatibility. Cargo builds only the required dependency targets when you use the library in an application.

```sh
cargo test --all-targets --locked --offline
cargo test --doc --locked --offline
```

## 核验公开接口 · Verify the public API contracts

以下命令从源码目录或解压的 `.crate` 运行。脚本核对原审计中 1,666 个入口的路径和历史源码位置，运行清单指定的集成测试，并逐条检查 1,017 个标准 trait 方法的运行时调用记录。如需与原始报告逐项复核，可传入 `--baseline <public-api.tsv>`。

From the source tree or unpacked crate, run the verifier to check all 1,666 entries against the original audit fingerprint, execute their integration tests and validate the runtime trace for 1,017 standard trait methods. Use `--baseline <public-api.tsv>` to compare paths and historical source locations with a copy of the original audit.

```sh
python tools/verify_api_contracts.py --output api-contract-report.json
```

## 复查 PyTorch 对照 · Reproducing the comparisons

在完整源码工作区中使用带 Gloo 的 PyTorch 2.16 CPU、NumPy、safetensors 和 expecttest。以下命令在临时副本中重新生成 PyTorch 参考数据，再运行 Rust 库集成测试。命令保留原工作区的固定参考文件，需要本机回环通信及已缓存的 Cargo 依赖。独立使用 SpikingJelly 等外部参考库的数据仍读取仓库内置值。

From a full checkout, use a Python environment with PyTorch 2.16 CPU including Gloo, NumPy, safetensors and expecttest. The command regenerates the PyTorch reference suites in an isolated directory and runs the Rust library tests against them. It uses local loopback connections and cached Cargo dependencies. Suites requiring separate reference frameworks such as SpikingJelly retain their committed fixtures.

```sh
python tools/check_torch_cpu.py --jobs 3
```

`tests/fixtures/ann_parity_generator.py` 还使用 PyTorch 2.16 的内部 CPU MXFP8 参考工具，后续升级 PyTorch 时需重新确认这个接口。FlexAttention、变长注意力、InterArea 与低精度算子的对照方式见[算子清单](ann-operators.md)。

The MXFP8 oracle uses PyTorch 2.16 internal testing utilities. Check their availability when changing the reference version. The [operator inventory](ann-operators.md) describes the CPU reference paths for FlexAttention, packed attention, InterArea and low-precision operations.

数值对照测试从 `tests/fixtures/` 读取固定输入、输出和梯度。需要重新生成数据时，使用对应的 Python 脚本并安装脚本导入的参考库。循环层用例覆盖 RNN、GRU、LSTM，比较输出、最终状态、一阶梯度与 Hessian 向量积。固定输入的测试覆盖 F32 与 F64，并使用各自的误差容限。

The regression tests read checked-in reference values. Python and the reference libraries are needed only to regenerate them. The recurrent fixtures cover outputs, final states, gradients and Hessian-vector products at F32 and F64 with dtype-specific tolerances.

```sh
python tools/generate_recurrent_options_reference.py
cargo test --locked --offline --test recurrent_options --test packed
```

本版新增算子的专项测试可单独运行。并行测试会在本机启动第二个操作系统进程，检查分片前向、梯度同步、非等长批次及同步归一化。DDP 的平均梯度及优化器更新使用 PyTorch 原生双进程 Gloo 结果；同步归一化使用合并批次的 CPU BatchNorm 作参考。低精度测试同时使用原生 CPU FP8 矩阵乘法参考值、位编码及缩放布局参考值。原地测试还检查共享存储、版本和失败时的行为。

To run the new operator tests separately, use the commands below. The parallel suite starts a second local process. The low-precision suite checks native CPU FP8 multiplication as well as byte encodings and scale layouts. The in-place tests check gradients, alias visibility and rejected updates.

```sh
cargo test --locked --offline --test inplace_activations --test scaled_operators --test parallel_operators
cargo test --locked --offline --test distributed_training --test bulk_batches
python tools/generate_inplace_reference.py
python tests/fixtures/scaled_operators_generator.py
python tools/generate_parallel_cpu.py --gloo
```

双 rank 的 Trainer 回归使用不同大小的数据分片，检查训练、验证、梯度累积和回调停止。批数据回归检查重复索引的梯度、整数边界、负零和浮点 NaN 的原始位。两个测试均从公共 Rust 接口运行。

The distributed trainer test uses unequal local sample counts and checks the pooled update, validation metrics, accumulation and coordinated stopping. The batching tests exercise repeated indices, gradients and exact storage bits through the public API.

入口覆盖清单使用 PyTorch 2.16.0 文档。它和数值对照是两项独立检查。下载目录需要联网，也可将上游的两个 Markdown 文件放入同一目录，再传入 `--sources <directory>`。[算子清单与 CPU 语义](ann-operators.md)

The inventory checks the public Rust API against the PyTorch 2.16.0 documentation. To run it offline, put the two upstream Markdown files in one directory and pass `--sources <directory>`. Individual numerical tests identify their reference implementation and supported inputs. [Operator inventory](ann-operators.md)

```sh
python tools/audit_ann_operators.py
```
