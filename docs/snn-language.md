# 脉冲语言模型训练与逐词推理

## CPU 循环网络

在仓库根目录运行以下命令。示例使用 `local_ranks(2, ...)`，在本机两个线程上创建独立模型，通过回环 TCP 的 `CpuProcessGroup` 同步。语料和词表直接放在示例里，无需下载。

```sh
cargo run --example snn_language
```

默认执行训练、保存、读取、生成，并在结束后删除临时断点。指定路径可以保留模型。当目标文件已存在时，下列命令直接读取断点推理。

```sh
cargo run --example snn_language -- snn-language.safetensors
```

### 数据流

1. `LanguageModelConfig::new(词表大小, 隐藏层宽度)` 默认使用词嵌入、单层脉冲 GRU 和词表投影。通过 `kind` 选择 `RnnKind::Vanilla`、`Gru` 或 `Lstm`，用 `layers` 调整层数。模型输入为 `I64 [batch, time]`，输出为 `[batch, time, vocabulary]`。
2. `shard_range` 将五条不等长序列分给两个 rank。每个 rank 创建模型并包装为 `DistributedDataParallel`，由框架同步初始权重。
3. `config.train_step(&mut model, &mut adam, &rows)?` 自动生成右移一词的标签和右侧填充掩码。每个 rank 至少提供一个样本，每个样本至少包含两个合法词 ID。局部梯度先按有效目标数量缩放，再由 DDP 求均值。返回全局平均交叉熵、困惑度和有效词数。
4. 示例用 `config.distributed_adam(...)` 管理分布式模型、Adam 和词表。所有进程一起调用 `trainer.save(...)`，仅 rank 0 写入训练权重、Adam 状态、训练步数和词表。恢复推理时新建相同配置的 `build_streaming` 模型，再调用 `load_training_checkpoint_with_metadata`。训练与推理的参数路径相同。推理前切换到 `eval` 并进入 `no_grad`。
5. 每个新提示词先调用 `reset_net` 清空旧状态，随后每次只输入一个词，取最后一维的最大值作为下一词。模型保留层间隐藏状态，LSTM 还保留细胞状态。训练断点中没有会话历史。

示例使用全模型复制的数据并行，各 rank 的训练步数需保持一致。训练接口每次从独立窗口开始。当前没有为语言模型实现多机模型分片或推理服务，示例也没有验证大规模训练的扩展效率。

## Vulkan 单卡和多卡

GPU 示例使用 F32 词嵌入、PLIF 神经元和线性词表投影。它与上面的 CPU GRU 示例使用同一份语料，两种架构的断点请分开保存。GPU 示例需要仓库中的 `crates/xiyiml-gpu`。

```sh
cargo run --manifest-path crates/xiyiml-gpu/Cargo.toml --example snn_language -- --devices
cargo run --manifest-path crates/xiyiml-gpu/Cargo.toml --example snn_language -- plif.safetensors 8
cargo run --manifest-path crates/xiyiml-gpu/Cargo.toml --example snn_language -- plif.safetensors
```

第一条命令列出设备。第二条命令新建或恢复断点，追加八步并保存。第三条命令在断点存在时只做推理，路径不存在时会训练 32 步并保存。不传参数则在内存中训练和推理。默认选择一张可用的 Vulkan 卡。在 PowerShell 中用 `$env:XIYIML_GPUS = "0,1"` 选择本机两张不同的卡，用 `Remove-Item Env:XIYIML_GPUS` 恢复默认设置。

在自己的训练循环里，先用 `DistributedLanguage::plif_adam` 创建会话。以下片段中的 `group` 来自 `local_ranks` 或 `TcpRank`，每路的 `rows` 只含本进程的样本，每张卡至少一条序列。

```rust
use xiyiml::snn::distributed::DistributedLanguage;
use xiyiml_gpu::DataParallel;

let mut trainer = DistributedLanguage::plif_adam(
    group, &words, 24, 17, 0.02, Some(path),
)?;
{
    let (model, mut update) = trainer.split_for_backend();
    let mut net = DataParallel::new(model, &devices)?;
    for _ in 0..8 {
        let metrics = net.train_language_batch(&mut update, &rows)?;
        println!("{} 个有效目标，交叉熵 {:.4}", metrics.valid_tokens, metrics.loss);
    }
}
trainer.save(path)?;
```

GPU 在各自的分片上计算前向、掩码交叉熵和时间反传。每张卡和每个进程按有效目标词数加权。每步读回局部梯度，在主机上同步梯度并执行各进程复制的 Adam，再把更新后的权重写回各卡。CPU 也可用同一个 PLIF 会话的 `train_step` 读写断点。GPU 逐词推理使用 `spike_stream()` 保留膜电位，切换提示词时调用 `reset()`。训练断点不包含提示词的膜状态。

## 独立进程和断点续训

两个示例都支持 `--tcp 断点路径 追加步数 [--trusted]`。在两个终端分别执行相同的 PowerShell 片段，第二个终端把 `RANK` 改为 `1`。本例只绑定本机回环地址。

```powershell
$env:MASTER_ADDR = "127.0.0.1"
$env:MASTER_PORT = "29530"
$env:WORLD_SIZE = "2"
$env:RANK = "0"
cargo run --example snn_language -- --tcp gru.safetensors 4
```

GPU 模式沿用以上四个环境变量。每个终端根据本机的 `--devices` 输出选择设备，例如在同一台双卡机器上分别指定 `0` 和 `1`。

```powershell
$env:XIYIML_GPUS = "0"
cargo run --manifest-path crates/xiyiml-gpu/Cargo.toml --example snn_language -- --tcp plif.safetensors 4
```

所有进程使用相同的架构、词表、进程总数和追加步数，rank 编号从零开始。示例有五条序列，进程总数至多为五。各进程再次运行相同命令会从 rank 0 的文件恢复并追加训练。rank 0 将断点广播给其余进程，因此无需共享文件系统。错误词表、缺失参数或不一致的训练步数会导致恢复失败。

`MASTER_ADDR` 必须是具体 IP，不能用通配地址。默认连接仅允许回环。跨主机使用明文 TCP 时，所有进程都需要显式传入 `--trusted`，并处于可信的隔离网络中。它不提供身份验证和加密。也可以使用单独配置的、经过身份验证的回环隧道。

## 沿隐藏通道切分 PLIF

当每个进程都放不下完整嵌入表时，可以直接创建 `ParallelLanguage`。它按隐藏通道切分词嵌入、输出投影和相应的 Adam 一阶、二阶矩。例如九个通道交给两个进程时，各自负责五列、四列。rank 0 单独持有投影偏置，PLIF 的标量衰减参数由所有进程共同更新。隐藏宽度至少等于进程数。

| 训练方式 | 每个进程的输入 | 每个进程保留的参数 |
| --- | --- | --- |
| `DistributedLanguage` 数据并行 | 本进程负责的部分样本 | 全部参数和 Adam 状态 |
| `ParallelLanguage` 张量并行 | 所有进程使用同一批样本 | 本进程负责的列、相应的优化器状态和共享衰减参数 |

以下代码在每个进程内执行。`group` 可以由前面的 TCP 启动方式提供。已有的完整 PLIF 会话可以调用 `trainer.into_tensor_parallel()?`，在当前进程组内切分已有权重和 Adam 历史。这个转换会短暂同时持有完整参数和分片。直接使用 `new` 或 `load` 可以避开这部分内存。

```rust
use xiyiml::snn::distributed::ParallelLanguage;

let words = ["开始", "脉冲", "电位", "结束"];
let rows: &[&[usize]] = &[&[0, 1, 2, 3], &[0, 2, 3]];
let mut shard = ParallelLanguage::new(group.clone(), &words, 9, 17, 0.01)?;
let metrics = shard.train_step(rows)?;
println!("{:?}  loss={:.5}", shard.hidden_range(), metrics.loss);
shard.save("snapshots/step-1")?;
drop(shard);
let mut shard = ParallelLanguage::load(group.clone(), &words, 9, "snapshots/step-1")?;
shard.train_step(rows)?;
```

所有进程一起保存，每个进程只写自己的 `rank-N.nfg`。快照目录可以是共享目录，也可以是各进程的本地目录。每次保存请使用新目录，已有同名分片时会拒绝写入。保存中断后应换一个新目录重试。恢复要求相同的进程总数、rank 映射、隐藏宽度和词表顺序。读取时会检查文件校验和、分片范围、快照标识、训练步数、学习率与共享参数。各进程必须从同一次成功保存的快照读取。

### 每个张量并行进程绑定一张 GPU

可以从同一份分片断点切换到 GPU。将本进程的 Vulkan 设备传给 `DataParallel::new`，此处只绑定一个本地副本。保持绑定跨步骤复用。

```rust
use xiyiml_gpu::DataParallel;

{
    let (model, mut update) = shard.split_for_backend();
    let mut gpu = DataParallel::new(model, std::slice::from_ref(&device))?;
    for _ in 0..8 {
        gpu.train_language_shard(&mut update, rows)?;
    }
}
shard.save("snapshots/step-10")?;
```

各卡记录本地前向并保留反传所需的状态。主机归约局部 logits，计算带填充掩码的交叉熵，并把输出梯度交还各卡。局部权重梯度回到本进程的 Adam，共享衰减参数的梯度在更新前求和。跨进程还要核对输入和提交状态。每个进程仍需容纳完整的 `[batch, time, vocabulary]` logits，通信路径经过主机。

### 独立会话和请求队列

`shard.decoder()?` 为每个请求创建独立的膜状态。`step(id)` 接收一个词并返回全词表 logits。`generate(&prompt, limit, eos)` 在开始时重置状态，只返回新生成的词 ID，遇到 EOS 后停止并保留该 ID。多进程下所有 rank 必须以同一顺序执行相同的请求。

也可以调用 `serve`。所有进程都进入该方法，仅 rank 0 读取请求和执行回复回调。可以将应用的有界队列接入迭代器。请求迭代器结束时所有进程退出，回复回调的错误也会同步给其他进程。

```rust
use xiyiml::snn::distributed::LanguageRequest;

let jobs = vec![LanguageRequest {
    prompt: vec![0, 1],
    max_new_tokens: 8,
    eos: Some(3),
}];
shard.decoder()?.serve(jobs, |ids| {
    println!("{ids:?}");
    Ok(())
})?;
```

该接口串行处理已有应用的请求。应用负责监听、访问控制、请求大小和等待时间限制。请求等待和回复耗时需适配进程组超时。对于 GPU 逐词推理，每个请求单独创建一个 `spike_stream`，将本地部分 logits 交给 `logits_with` 完成归约。

```rust
let local = device.accelerate(shard.local_model())?;
let mut stream = local.spike_stream()?;
let logits = shard.logits_with(0, |id| {
    let token = xiyiml::Tensor::from_i64(vec![id as i64], [1, 1])?;
    stream.forward(&device.tokens(&token)?)?.to_cpu()
})?;
```

当前切分接口针对 F32 PLIF 语言模型。跨进程数重分片、流水线调度、异步请求合批及真实多机扩展效率仍需单独验证。

## 验证

```sh
cargo test --test snn_language --test snn_language_tcp --test snn_language_parallel --test snn_distributed --test snn_launch
cargo test --manifest-path crates/xiyiml-gpu/Cargo.toml --test snn_language -- --include-ignored --test-threads=1 --nocapture
```

CPU 测试覆盖循环单元、独立进程重启、词表与快照检查、变长样本、两路与三路张量并行、独立解码会话和请求队列。GPU 测试将数据并行参数、损失和逐词推理与 CPU PLIF 全批训练对照，覆盖无效批次和跨进程重启，还检查了张量并行反传及推理归约。可用两张卡时使用前两张，只有一张时两个进程共享同一物理设备。回环测试不能验证真实跨主机网络或大模型扩展效率。
