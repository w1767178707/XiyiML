# XiyiML 训练能力与通用框架差距

本页对应 `0.1.7-alpha`。crates.io 提供独立 CPU 库。可选的 Vulkan 模块随 GitHub 仓库与完整源码包提供。

XiyiML 适合用 Rust 研究 ANN、SNN、混合模型及自定义目标。可以用同一段训练代码切换 CPU 和 GPU，也可以直接管理设备张量。CPU 使用动态图，Vulkan 执行已编译的设备图。多机通信需在可信网络部署，跨主机性能与故障恢复尚待实测。

## 十项能力

| 需求 | 原有基础 | 当前实现与适用边界 | 必要性 |
| --- | --- | --- | --- |
| P0 自定义损失与外部梯度 | 图训练内置交叉熵、MSE，部分算子有反向接口 | 标量图用 `step_objective` 自动反传。自定义回调 `step_with_loss` 返回标量和各输出梯度。`step_gradients` 接受上游梯度。`vjp` 可单独取回设备梯度。支持 SGD 与 Adam 系列 | 多任务、检测与自定义目标的基础 |
| P0 多输入、多输出 | 单入口，可分支、合并 | CPU 与 GPU 共用 `ForwardGraph::build_multi` 和 `forward_multi`，支持重排及重复输出。CPU 可用 `autograd::gradients` 联合求导。GPU 多端口执行要求全设备图 | 查询和记忆分离、多头模型需要 |
| P0 设备端 EMA | CPU 模型平均、专用在线学习状态 | F32 使用 `model.ema`，F64 使用 `runner.ema_f64`，均在设备端更新，支持共享层去重、临时切换、权重导出与 EMA 续训 | 对需要稳定评估权重的训练很有用，按需启用 |
| P0 跨步求导 | 特定循环层、神经元有状态接口 | CPU `unroll` 和 CPU/GPU `unrolled` 支持显式状态、完整及截断 BPTT。GPU 按固定步数展开 | 流式模型和自定义循环单元需要 |
| P1 自定义 GPU 算子 | 已有内置层和图组合 | 用 [`register_graph`](portable-training.md#自定义模型和二阶导数) 声明可微表达式，或为 F32 设备回调实现 `GpuOperator`。原始回调的高阶规则需另行提供。尚无任意 WGSL 插件 ABI | 自定义模块接入需要，优先复用现有图 |
| P1 脉冲交叉注意力 | 已有注意力和脉冲自注意力 | `SpikingCrossAttention` 支持双输入、不同长度和特征宽度、可训练投影、PLIF 及代理梯度 | 适合多模态及事件融合，普通分类器可省略 |
| P1 SNN 完整模型图 | 原有评估态图及单层训练 | [19 种缩小配置](snn-gpu-graphs.md)验证训练态 VJP、SGD 及运行状态，另测反馈 SNAS、逐帧归一化、OTTT VGG 在线更新与跨帧恢复，以及 SpikeDHS 三分支搜索 | 脉冲模型需要分别检查前向、梯度、统计量与时间状态 |
| P1 稀疏脉冲训练 | 位压缩上传、解包和前向投影 | `GpuSpikeLinear::vjp` 和 `step_gradients` 直接从位压缩输入计算权重梯度，输入导数保持稠密以支持静默神经元。限二值线性投影及 SGD | 针对二值稀疏输入，未覆盖通用稀疏卷积和事件反传 |
| P2 [混合精度](gpu-precision.md) | CPU AMP、GPU AMP 和紧凑 16 位图 | GPU AMP 保留 F32 主权重，支持 SGD、Adam 系列和[分组优化器](gpu-optimizers.md)。紧凑图可用 F16/BF16 存储权重、激活和梯度，支持 SGD、Adam、AdamW、AMSGrad、分组调度、紧凑 Adam 续训、动态损失缩放及[带运行统计的归一化](gpu-packed-ops.md) | 部分节点临时用 F32，紧凑图尚未覆盖所有状态层和自定义内核 |
| P2 多 GPU | 单机同步 SGD | [分布式训练](distributed-training.md)支持主机端集合通信、按样本加权、分片更新和微批。独立进程实测使用 NVIDIA 与 Intel 两张显卡。设备均保留完整模型 | 可用于多进程研究，仍需考虑主机传输和全模型内存 |

## 按任务选择入口

| 要做的事 | 入口与边界 |
| --- | --- |
| 用同一段程序核对 CPU、GPU 的一阶梯度 | [便携训练](portable-training.md)使用 `Device::bind_graph` 与 `ModelRunner::vjp`。使用 `RegressionLoss` 将 MSE、MAE、Huber 或 Smooth L1 放到图内。只用 CPU 时可直接调用 `autograd::module_vjp` |
| 运行可中断的设备训练 | [GPU 续训](gpu-resume.md)保存权重、运行统计、设备随机流、优化器及可选的缩放器、EMA 和训练循环状态。外部状态通过命名张量一起存放 |
| 训练有时间状态的模型 | [SNN 训练矩阵](snn-gpu-graphs.md)说明反馈、搜索和在线训练的入口，以及帧间状态何时保留梯度 |
| 限制设备每轮的样本量或分摊优化器 | [分布式训练与内存管理](distributed-training.md)说明多进程启动、可信网络要求、微批与显存采样 |
| 将推理模型交给 Python 或从 Python 导入 | [图交换](graph-exchange.md)以 SafeTensors 容器保存图和参数，两端都只接受已支持的节点 |
| 复用长前缀做增量解码 | [GPU KV 缓存](gpu-decode.md)预分配键值，支持共享 KV 头、分块预填充与回退 |

## 设备端标量训练

能用现有图算子表达的损失可以直接作为图的唯一标量输出。下例中预测值和目标都是形状相同的二维 F32 张量。输入、目标和权重常驻同一 GPU，损失在更新前计算。

```rust
use xiyiml::{Result, nn::{ForwardGraph, Linear}};
use xiyiml_gpu::{Gpu, GpuTensor};

fn train(gpu: &Gpu, layer: &Linear, x: &GpuTensor, target: &GpuTensor) -> Result<()> {
    let graph = ForwardGraph::build_multi(2, |g, inputs| {
        let y = g.apply(inputs[0], layer)?;
        let error = g.sub(y, inputs[1])?;
        let squared = g.square(error)?;
        let per_sample = g.sum_dim(squared, 1, false)?;
        Ok(vec![g.mean_dim(per_sample, 0, false)?])
    })?;
    let mut net = gpu.accelerate_graph(&graph)?;
    let mut ema = net.ema(0.99)?;
    {
        let mut opt = net.adam(Default::default())?;
        for _ in 0..10 {
            let _loss = opt.step_objective(&[x, target])?;
            ema.update()?;
        }
    }
    net.sync_to_cpu()
}
```

- 已有外部梯度时，每个输出都要提供同形状、同设备的梯度。重复输出会累加梯度。含 Dropout 等随机层时用 `step_with_loss`，避免先预测再单独执行一次不同的训练前向。回调中只构建设备表达式，不能读回主机。
- 需要检查或处理梯度时，先调用 `vjp`，再按 `parameter_ids()` 的次序使用 `apply_gradients` 执行 SGD。冻结或未连接的参数对应 `None`。
- 状态输入和状态输出都放在端口列表末尾，序列首维为时间。用 `cell.unrolled(steps, state_count, Some(k))?` 每 k 步截断状态梯度。传 `None` 保留完整时间依赖。截断梯度仍会构建指定长度的静态图，长序列应分段控制内存。
- EMA 只在优化器成功更新后调用。混合精度溢出跳步时跳过 EMA。`sync_to_cpu` 同步当前模型，`ema.save_weights` 导出平均权重，`ema.save` 保存平均器的续训状态。

## 通用 AI 框架仍缺什么

| 建议顺序 | 当前边界 | 下一步可验证目标 |
| --- | --- | --- |
| 1. 设备与自动求导统一 | CPU、F32 与 F64 设备图共用模型级 VJP、JVP 和 Hessian 向量积接口。F32/F64 支持[常驻 VJP、设备分支、动态循环与跨步求导](portable-training.md)。支持范围取决于[各后端的运算](gpu-coverage.md)。上传和读回仍会切断上游求导，任意动态图的高阶反传尚未覆盖 | 增加对动态形状、复合自定义反向和跨设备张量导数的验证 |
| 2. 恢复与内存 | 单设备模型支持续训。F32/F64 [分组训练](gpu-optimizers.md)可在同一检查点保存设备权重、历史、已注册的随机流以及调用方传入的调度器和训练进度 | 分布式分片检查点、不同进程数重分片、跨硬件恢复与峰值内存追踪 |
| 3. SNN 全模型 | 小尺寸训练步通过。F64 可在同一会话内处理[变长显式状态序列](gpu.md#带显式状态的-f64-循环)，[多层 HH 编辑](gpu.md#多层-hh-和相邻投影)按阶段重新绑定。SpikeDHS 选分支仍由 CPU 协调，稀疏训练以二值线性投影为主 | 覆盖生产尺寸、长时间训练、多阶段搜索、稀疏卷积和事件反传 |
| 4. 大规模训练 | 主机 TCP 集合通信，优化器分片更新后同步全量参数。多进程和双卡在一台机器上实测 | 跨物理主机压测与故障注入、设备直连集合通信、按层动态聚合与释放参数 |
| 5. 互操作与部署 | [ONNX 交换](graph-exchange.md)支持部分前馈模型和张量条件。静态归档会展开有界循环，`SequenceArchive` 在运行时执行嵌套或串联的 Loop 和 Scan。`gpu.bind_sequence` 将受支持的 F32 循环交给设备，嵌套外层可回退至主机。解码缓存为同长度的 F32 因果注意力 | 扩展标准模型格式、量化、变长请求、分页缓存、连续批处理与端到端服务验证 |

## 本地复现

GPU 需要 Vulkan 硬件和本地依赖缓存。双卡测试需要两块可用的硬件适配器。完整 SNN 条件和例外见[模型覆盖矩阵](snn-gpu-graphs.md)。

```sh
cargo test --workspace --offline --locked --all-targets --no-fail-fast
cargo test --manifest-path crates/xiyiml-gpu/Cargo.toml --offline --locked --lib --tests --no-fail-fast -- --include-ignored --test-threads=1
```

可单独参考[图梯度与 BPTT](../crates/xiyiml-gpu/tests/graph_gradients.rs)、[设备 EMA](../crates/xiyiml-gpu/tests/ema.rs)、[算子注册](../crates/xiyiml-gpu/tests/registered.rs)、[压缩脉冲训练](../crates/xiyiml-gpu/tests/packed_training.rs)、[混合精度](../crates/xiyiml-gpu/tests/amp.rs)和[多卡训练](../crates/xiyiml-gpu/tests/data_parallel.rs)。
