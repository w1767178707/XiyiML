# 分布式训练与 GPU 内存管理

按每个进程可用的设备、优化器状态大小和激活占用选择训练方式。

| 场景 | 入口 | 数据与状态 |
| --- | --- | --- |
| CPU 多进程，已有训练器 | `nn::DistributedDataParallel` | 每个进程维护完整模型及优化器，训练器同步梯度 |
| CPU 多进程，按样本数加权 | `nn::ShardedOptimizer::adam` 或 `sgd` | 按桶分配更新责任，每个进程只为本地参数片维护优化器状态 |
| 单机多 GPU | `xiyiml_gpu::DataParallel::new` 或 `from_graph` | 每个设备维护一份模型，默认在本机汇总梯度并执行设备端 SGD |
| 每个进程有一张或多张 GPU | `DataParallel::with_sharded_optimizer` | 在 CPU 上分片更新 SGD、Adam 或 AdamW，再把更新后的权重写回设备 |
| 单次前向或反向占用过大 | `train_batch_microbatched` | 限制每卡每轮样本数，整个批次只做一次更新 |

GPU 接口位于完整源码中的独立 crate `crates/xiyiml-gpu`。使用 `DataParallel` 管理 F32 副本，使用 `DataParallel64` 管理 F64 副本。前向和反向仍需要完整的模型副本。

## 在部署机器上验证训练

从仓库根目录运行以下命令。工具仅依赖 Python 3 标准库，默认由 Cargo 编译并运行指定的 Rust 测试。命令互相独立。只有一张卡时也可以执行精度检查。

`inventory` 可在编译前查看本机 Vulkan 驱动声明的精度特性和同型号设备候选。这个可选命令需要系统已安装 `vulkaninfo`，不会启动训练或连接其他主机。

```powershell
python tools/check_training_hardware.py --report inventory.json inventory
```

- `status=observed` 表示已枚举硬件。`declared_features` 只记录驱动明确列出的值，缺少的字段表示未知。`matrix_extensions` 记录相关 Vulkan 扩展，`cooperative_matrix_stages` 在可读取时给出协作矩阵支持的着色器阶段。排查时一并检查驱动版本和子组大小。即使 `shaderBFloat16CooperativeMatrix` 为真，仍需确认目标矩阵尺寸、输入与累加类型组合以及实际执行结果。查询或测试中报告 `VK_ERROR_DEVICE_LOST` 时，该次结果标记为失败，即使子进程退出码为零。
- `inventory` 和 `precision` 报告的 `precision_execution` 只描述本次命令。只读枚举时三个字段均为 `not_tested`。在 `precision` 中，`shader_f16` 可为 `passed`、`failed` 或 `unverified`。紧凑 BF16、FP8 测试不会执行原生协作矩阵，所以 `native_bf16_matrix` 和 `native_fp8_matrix` 保持 `not_tested`。历史实验结果需要单独核对。
- `same_model_candidates` 按厂商编号、设备编号、类型和名称分组，只将具有不同有效设备 UUID 的适配器列为候选。报告不保存 UUID。候选为空时可能缺少足够的身份信息，可继续执行 `pair`。候选编号来自 `vulkaninfo`，与 XiyiML 优先独显的设备顺序可能不同，请勿直接作为 `rank --device` 参数。

用以下命令实际运行 XiyiML 的训练和精度检查。

```powershell
python tools/check_training_hardware.py precision
python tools/check_training_hardware.py pair --model NVIDIA
python tools/check_training_hardware.py loopback
```

- `precision` 在首选硬件上检查 Vulkan 的 `SHADER_F16` 特性并实际运行半精度矩阵乘法，再检查 F16、BF16 的紧凑存储和 FP8 编解码及乘法。没有 `SHADER_F16` 时，即使 Rust 的拒绝用例通过，原生 F16 仍标为未验证。紧凑格式通过只确认数值与存储语义，原生 BF16、FP8 矩阵指令和专用硬件吞吐仍需额外实测。
- `pair` 需要两个不同且型号相同的 Vulkan 适配器，省略 `--model` 时接受任意同型号组合。它会核对分片训练、分类和多输出更新。
- `loopback` 在回环地址启动两个进程，各用本机设备 0、1。可使用异构设备。该结果只覆盖单机。

退出码 0 表示所选测试通过、设备枚举成功或离线报告一致，1 表示编译或验证出错，2 表示参数无效或必要的工具、设备、特性缺失。输出中的 `UNVERIFIED` 项不能作为通过证据。原生 BF16 和 FP8 指令是额外列出的未验证项，不影响 `precision` 已执行项目的退出码。

在子命令前加 `--report 文件名` 可保存带版本的 JSON 报告，例如 `python tools/check_training_hardware.py --report precision.json precision`。读取报告时检查本次退出码、`schema`（`xiyiml.training-hardware.v1`）、`mode` 和 `status`。各项结果在 `checks` 中，`unverified` 列出当前模式无法证明的能力。缺少同型号双卡会得到 `unverified`，编译错误或结果不符会得到 `failed`。命令行参数错误发生在生成报告前。

已预编译测试程序时，可把二进制文件按套件名放入同一目录，在子命令前传入 `--bin-dir <目录>`。例如 Windows 的 `pair` 读取 `data_parallel.exe`，`precision` 读取 `amp.exe`、`packed16.exe` 和 `quantization.exe`，`loopback` 与 `rank` 读取 `sharded_training.exe`。请使用同一源码版本的可信构建。

### 双机分片训练

先在每台机器运行 `python tools/check_training_hardware.py --help` 并准备同一版本的源码与依赖。也可以提前在每台机器执行 `cargo test --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --test sharded_training --no-run`，避免首轮编译耗时超过 90 秒的会合超时。

仅在互信、隔离的网络上使用 `--trusted`。进程组传输明文且不认证对端。将下面两条命令中的 `192.0.2.10` 都替换为秩 0 主机的具体内网 IP，端口须相同。先在秩 0 主机运行第一条命令，再在另一台机器运行第二条。每条命令只启动本机一个训练进程。

```powershell
python tools/check_training_hardware.py --report rank0.json rank --rank 0 --device 0 --coordinator 192.0.2.10:29450 --trusted --run-id trial-001
python tools/check_training_hardware.py --report rank1.json rank --rank 1 --device 0 --coordinator 192.0.2.10:29450 --trusted --run-id trial-001
```

两个进程以 9 和 5 个样本训练，检查无效标签回滚和三步分片 AdamW 的损失、参数与预测，参照为 CPU 全批量结果。若在同一台机器的两个终端分别运行，改用 `127.0.0.1:29450` 并去掉 `--trusted`，秩 1 可改用本机设备 1。单机测试只确认本地路径。

双机对照前同步时钟，每次运行给两端指定同一个全新的 `--run-id`。将两个 JSON 文件放到同一目录后，在该目录下指定脚本路径运行离线核对。例如文件在仓库根目录时执行

```powershell
python tools/check_training_hardware.py --report comparison.json compare-ranks rank0.json rank1.json
```

每个 `rank` 进程应只输出一次该秩的设备名称和一次匹配的完成确认。重复、冲突或空白设备记录会导致核验失败。`compare-ranks` 仅读取本地报告，要求同次运行、同一非回环协调地址、两个不同主机名、执行时间重叠、秩 0 和 1 分别通过。主机名采用不区分大小写的短名称，完整 IP 地址按地址值比较，拒绝回环地址。输出文件不能覆盖任一输入，包括通过硬链接指向的同一文件。

退出码 0 和 `consistent` 只表示记录一致。`unverified` 仍包含 `distinct_physical_hosts`。容器也可使用不同主机名，请结合真实机器清单和运行日志确认后再记录双机实测结果。报告含主机名、地址及设备型号，分享前请检查内容。可以用 `python -B tools/test_check_training_hardware.py -v` 离线检查报告逻辑。

## 选择同型号 GPU

`Gpu::available_devices()?` 只枚举设备。调用 `Gpu::matching_group("RTX", 2)?` 可一次打开两个型号相同、名称包含 RTX 的 Vulkan 适配器。名称条件不区分大小写，空字符串接受任意型号。匹配同时检查厂商编号、设备编号、名称及设备类型。设备不足会返回可用设备列表，不会重复打开同一个适配器填补空位。

在有同型号双卡的 Windows 主机上，可用以下 PowerShell 命令验证不等长分片、参数同步、多输出训练与分类更新。设置 `XIYIML_SAME_GPU` 会强制要求同型号适配器，默认测试使用前两个 Vulkan 适配器，允许型号不同。

```powershell
$env:XIYIML_SAME_GPU = 'RTX'
try {
    cargo test --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --test data_parallel -- --ignored --nocapture
} finally {
    Remove-Item Env:XIYIML_SAME_GPU
}
```

## 在各设备上保留推理结果

使用现有副本处理单输入、单输出模型时，先按设备顺序在各自的 GPU 上放置输入。各分片可以有不同的批量大小。

```rust
let parallel = xiyiml_gpu::DataParallel::new(&model, &devices)?;
let inputs = [devices[0].upload(&first)?, devices[1].upload(&second)?];
let outputs = parallel.forward_shards(&[&inputs[0], &inputs[1]])?;
```

返回值按设备顺序排列，每个张量留在原来的 GPU。若已经分别绑定了 F32 模型，可直接调用 `xiyiml_gpu::data_parallel(replicas, inputs)`。函数会先校验分片数和设备归属，副本之间的权重一致性由调用方维护。F64 用 `upload_f64` 配合 `DataParallel64::forward_shards`。

## 进程组与集合通信

各进程使用相同的协调端地址和 `world_size`，每个进程分配唯一的 `rank`，范围为 `0..world_size`。秩 0 监听，其余进程在超时前重试。每个进程只创建一次进程组，后续训练步复用连接。

```rust
use std::{net::SocketAddr, time::Duration};
use xiyiml::{Result, nn::CpuProcessGroup};

fn join(addr: SocketAddr, rank: usize, world: usize) -> Result<CpuProcessGroup> {
    let group = CpuProcessGroup::connect(addr, rank, world, Duration::from_secs(60))?;
    group.barrier("ready")?;
    Ok(group)
}
```

| 方法 | 各进程传入 | 各进程得到 |
| --- | --- | --- |
| `barrier(tag)` | 同一个标签 | 所有进程抵达后继续 |
| `broadcast_f64(tag, values)` | 秩 0 提供数据，其他秩可传空切片 | 秩 0 的数据 |
| `all_reduce_sum_tagged(tag, values)` | 等长切片 | 逐元素求和 |
| `reduce_scatter_sum(tag, values)` | 等长切片，长度须为进程数的整数倍 | 求和后属于当前秩的连续片段 |
| `all_gather(tag, values)` | 等长片段 | 按秩从小到大拼接的结果 |

所有进程须以相同顺序调用，使用一致的标签、操作和长度。接口是阻塞式的。进程组的克隆共享同一连接，应用需要保证调用顺序。求和按秩顺序以 F64 累加，秩 0 负责汇总和分发。该拓扑适合小规模进程组，协调端的带宽与内存会限制扩展能力。

### 跨主机连接与信任边界

- `connect` 和 `from_listener` 仅限回环地址。单机测试使用 `127.0.0.1` 和系统分配的端口。
- 在已隔离、所有节点相互信任的网络中，各秩可以显式使用 `connect_trusted(addr, rank, world, timeout)`。协调端地址应指向秩 0 的具体接口，所有工作进程都要能访问这一地址和端口。也可以将已绑定的具体接口交给 `from_trusted_listener`。两种入口都拒绝通配地址。
- 底层使用明文 TCP，不提供身份认证、加密或防篡改。秩号、标签及模型形状校验仅用于发现协议错误。不要把监听端口暴露给不可信网络。需要跨越信任边界时，由部署方使用经过认证和加密的隧道，或用 `from_workers` 和 `from_coordinator` 接入受保护的 TCP 连接。
- 超时、协议冲突或分片更新中途失败后应停止整组任务、重建进程组并从一致状态恢复。集合通信无法保证进程崩溃或设备丢失时的跨机原子提交。当前没有弹性成员管理、自动重试更新和分布式优化器检查点。

## CPU 分片训练

每个进程先构建同一结构的模型，包括相同的参数注册名称、形状、类型和可训练标记。绑定时从秩 0 同步初始参数与持久缓冲区。以下函数在每个进程中调用一次，`batches` 是该进程的本地批次。

```rust
use xiyiml::{
    Result, Tensor, loss,
    nn::{CpuProcessGroup, Linear, Module, ShardedOptimizer},
    optim::AdamConfig, random::Rng,
};

fn train_cpu(group: CpuProcessGroup, batches: &[(Tensor, Vec<usize>)]) -> Result<Linear> {
    let model = Linear::new(32, 8, true, &mut Rng::new(7))?;
    let mut optimizer =
        ShardedOptimizer::adam(&model, group, AdamConfig::default(), 262_144)?;
    for (x, labels) in batches {
        optimizer.zero_grad();
        loss::cross_entropy(&model.forward(x)?, labels)?.backward()?;
        optimizer.step(labels.len())?;
    }
    Ok(model)
}
```

本地损失应取平均值。所有进程执行相同次数的更新，各自传入正的样本数。一次全局更新使用 `sum(n_r * g_r) / sum(n_r)`。样本数可以不同。一个参数在某个进程上未参与计算时，该进程贡献零梯度。所有进程都未使用的参数跳过衰减、动量与参数步数更新。也可按 `optimizer.parameters()` 的顺序提供 `step_with_gradients`，这会保留模型已有的叶子梯度。

`step` 自行同步梯度。不要先调用 `DistributedDataParallel::sync_gradients` 再传入同一批次。分片优化器要求非空、独立存储的连续 F32 或 F64 叶子。修改外部权重、类型或冻结状态后需要重新绑定。运行统计量只在初始化时同步，后续更新需由模型或调用者协调。

最后一个构造参数是整个桶的元素数，向上取整为进程数的整数倍。大矩阵可跨桶，尾桶只补齐通信所需的元素。每桶先 reduce-scatter 本地均值的加权梯度，拥有者用原生优化器更新参数片，再 all-gather 发布新权重。候选值按原始 dtype 暂存，通过所有桶的检查后交换到模型中。`local_elements()` 只统计本地更新片的实际元素数。`bucket_count()` 报告桶数。小桶缩小单次通信缓冲区，也会增加通信往返。每个进程仍会临时持有完整的候选权重。

## GPU 分片与微批

每个进程用 `Gpu::available_devices()` 查看本机顺序，用 `Gpu::at_index(i)` 选择本机设备。跨主机时，本机设备序号和全局进程秩独立分配。例如两台各有一张卡的机器都可以使用设备 0。

```rust
use xiyiml::{
    DType, Result, Tensor,
    nn::{CpuProcessGroup, Linear, Module, ShardedOptimizer},
    optim::AdamConfig, random::Rng,
};
use xiyiml_gpu::{DataParallel, Gpu};

fn train_gpu(group: CpuProcessGroup, devices: &[Gpu], x: &Tensor, labels: &[usize]) -> Result<f64> {
    let model = Linear::new(32, 8, true, &mut Rng::new(7))?;
    model.to_dtype(DType::F32)?;
    let config = AdamConfig {
        decoupled_weight_decay: true,
        weight_decay: 0.01,
        ..AdamConfig::default()
    };
    let optimizer = ShardedOptimizer::adam(&model, group, config, 262_144)?;
    let mut runner = DataParallel::new(&model, devices)?.with_sharded_optimizer(optimizer)?;
    let loss = runner.train_batch_microbatched(x, labels, 0.001, 64)?;
    runner.sync_to_cpu()?;
    Ok(loss)
}
```

绑定优化器时，设备权重由已同步的 CPU 模型初始化。每次训练调用传入当步学习率。先在本进程所有 GPU 上提交前向和反向，再批量回读各卡损失与参数梯度。各进程在 CPU 上协同更新并把权重写回本地设备。这样无需为每张卡分别分配 Adam 的一阶与二阶矩，但每步都需要主机传输。与普通 GPU SGD 相比，分片模式下 CPU 模型始终保留最新权重。

- `step` 接受每卡一个驻留输入及分类或 MSE 目标。`step_with_loss` 支持多输入多输出图，回调返回本地样本数、标量平均损失和每个输出的梯度。回调中的序号是本地设备序号。
- 分类接口按第 0 轴切分输入。每个进程的样本总数至少应为本地 GPU 数。微批的最后一轮允许仅部分设备参与。一轮结束后释放对应的设备梯度，再执行下一轮。只有整批成功才更新一次。要求样本彼此独立。含运行统计或随机流的层会被拒绝。
- `train_batch_profiled(x, labels, lr, max_rows)` 与微批接口一样会更新权重，额外返回每张卡在计算局部损失后、反向前采集的最大已分配字节数。用 `usize::MAX` 表示不限制每卡行数。比较两种设置时，从相同权重开始。
- `Gpu::allocator_bytes()` 返回当前已分配和已预留字节数，驱动不支持时返回 `None`。这些值可能包括主机可映射缓冲区，无法代表物理显存驻留量或整步峰值。`Gpu::trim_memory()` 清理操作缓存及可复用的回读缓冲区，返回释放的回读缓冲字节数。活跃张量与绑定计划继续有效。

## 离线复现

从仓库根目录运行，GPU 测试需要两张可用的 Vulkan 硬件设备。

```powershell
cargo test --offline --locked --test sharded_training --test distributed_training --test parallel_operators --test snn_distributed --test snn_launch
cargo test --offline --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --test data_parallel --test sharded_training -- --ignored --nocapture --test-threads=1
```

CPU 测试启动三个回环进程，核对分片 AdamW 与完整模型的更新、空分片、缺失梯度和失败回滚。GPU 测试使用两个回环进程，每个进程选择一张卡，以 9 和 5 个样本连续训练三步，并与 CPU 全批 AdamW 对照。另一项测试在同一进程中分别用完整分片和每卡最多 64 行的微批处理 1,025 个样本，打印分配器快照并核对更新结果。验证范围限于单机回环和本机硬件，尚未在不同物理主机上实测。
