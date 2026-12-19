# 分布式训练与 GPU 内存管理

按每个进程可用的设备、优化器状态大小和激活占用选择训练方式。

| 场景 | 入口 | 数据与状态 |
| --- | --- | --- |
| CPU 多进程，已有训练器 | `nn::DistributedDataParallel` | 每个进程维护完整模型及优化器，训练器同步梯度 |
| CPU 多进程，按样本数加权 | `nn::ShardedOptimizer::adam` 或 `sgd` | 按桶分配更新责任，每个进程只为本地参数片维护优化器状态 |
| 单机多 GPU | `xiyiml_gpu::DataParallel::new` 或 `from_graph` | 每个设备维护一份模型，默认在本机汇总梯度并执行设备端 SGD |
| 每个进程有一张或多张 GPU | `DataParallel::with_sharded_optimizer` | 在 CPU 上分片更新 SGD、Adam 或 AdamW，再把更新后的权重写回设备 |
| 单次前向或反向占用过大 | `train_batch_microbatched` | 限制每卡每轮样本数，整个批次只做一次更新 |

GPU 接口位于完整源码中的独立 crate `crates/xiyiml-gpu`。GPU 训练使用 F32 权重。所有模式下，前向和反向仍需要完整的模型副本。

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
