# GPU 支持矩阵 · GPU coverage

v0.1.7-alpha 源码中的可选 Vulkan 模块使用非空、稠密 F32 张量。事件和压缩脉冲有专用上传接口。下表区分设备运算、图训练和局部学习。接入方法见[双语指南](gpu.md)。

The optional Vulkan module in the v0.1.7-alpha source uses nonempty dense FP32 tensors with dedicated upload APIs for events and packed spikes. The tables distinguish device operations, graph training and local learning. See the [integration guide](gpu.md).

训练接口详见[十项训练能力与使用示例](framework-readiness.md)和[脉冲模型整图覆盖](snn-gpu-graphs.md)。

## 模型与训练 · Models and training

| 能力 / Capability | 接口 / API | 范围与限制 / Scope and limits |
|---|---|---|
| [自动融合 / Automatic fusion](gpu.md#查看自动融合--inspect-automatic-fusion) | `fusion_report`, `gated_mul`, `nn::SwiGlu` | 相邻投影和 ReLU、跨独立分支的门控乘法、可选残差及脉冲时间均值。广播门控可分步执行。 / Adjacent projection and ReLU, gated products across independent branches, optional residuals and spike means. Broadcast gates can run in separate steps. |
| [控制流 / Control flow](gpu.md#scalarflow) | `ScalarFlow`, `where_positive`, `flow_vjp` | 逐元素离散更新及四种固定步长求解器。可独立停止，状态与驱动可求导。 / Independent scalar updates and four fixed-step integrators. Per-element stopping with state and drive derivatives. |
| [卷积组合 / Image fusion](../crates/xiyiml-gpu/tests/conv_resize.rs) | `fusion_report().conv_resize_candidates` | 推理图可合并 1×1 卷积、可选 ReLU、两倍最近邻或双线性插值及可选填充。每组输入通道 ≤4，输出 ≤524288 个元素。运行时检查形状。 / Shape-checked inference fusion for 1×1 convolution, optional ReLU, 2× nearest or bilinear resize, and optional padding. Up to four input channels per group and 524288 output elements. |
| [群体编码 / Population coding](../crates/xiyiml-gpu/tests/population.rs) | `PopulationEncoder` | `Analog` 与 `Deterministic` 支持训练，输出为批次、时间、展平特征。标准差保持正值。Poisson 使用 CPU 随机采样。 / Trainable analog and deterministic encoding with batch-first output and flattened features. Keep standard deviations positive. Poisson sampling stays on the CPU. |
| [通用训练 / Portable training](portable-training.md) | `Device::bind_graph`, `ModelRunner::vjp`, `step_gradients`, `step_objective` | 共用主机张量接口。F32 和 F64 图可选常驻输入、输出和梯度。 / Portable first-order gradients use host tensors. Use resident tensors to avoid per-step transfers. |
| [回归目标 / Regression](portable-training.md) | `ForwardGraph::regression_loss` | MSE、MAE、Huber 与 Smooth L1，等形状非空输入，双侧梯度。 / Mean reduction with gradients for both equal-shaped inputs. |
| [训练恢复 / Resume](gpu-resume.md) | `save_checkpoint`, `load_checkpoint` | 设备权重、优化器、随机流、可选缩放器与 F32/F64 EMA。 / Device weights, optimizer, random streams, optional scaler and EMA. |
| [多进程 / Multi-process](distributed-training.md) | `DataParallel::with_sharded_optimizer`, `train_batch_microbatched` | 主机通信与参数分片更新。每张卡保留完整模型。 / Host collectives, sharded updates and full device replicas. |
| [增量解码 / Decoding](gpu-decode.md) | `GpuKvCache` | 固定容量的因果注意力，支持多查询头共享 KV。 / Fixed-capacity causal attention with shared KV heads. |
| [逐元素函数 / Elementwise functions](../crates/xiyiml-gpu/tests/scientific_graph.rs) | `logaddexp`, `logaddexp2`, `hypot`, `powf` | 二元函数支持广播与梯度归约。幂指数为标量常数。 / Binary functions support broadcasting and gradient reduction. Power uses a constant scalar exponent. |
| 整图加速 / Device graphs | `accelerate`, `accelerate_graph` | 支持 `Sequential`、`ForwardGraph`、实现 `Module::forward_graph` 的模型和 `Residual<Sequential>`。未注册的层会报错。 / Supports these containers and custom graph definitions. Unregistered layers raise an error. |
| [重复推理 / Repeated inference](../crates/xiyiml-gpu/examples/bound_inference.rs) | `bind_inference`, `bind_host`, `BoundInference`, `predict_many`, `forward_batches` | 固定输入形状、全设备执行。绑定主机批次后通过 `write_input` 更新内容。 / Fixed shape, device-only execution. Update a host-backed stream with `write_input`. |
| 混合推理 / Hybrid inference | `hybrid`, `hybrid_graph`, `cpu_layers` | 显式允许未注册层在 CPU 执行。跨设备传输分支所需的值。含 CPU 层的模型仅可推理。 / Opt in to CPU fallback for unregistered layers. Branches transfer required values. Models with CPU layers are inference-only. |
| 图训练 / Graph training | `supports_training`, `step`, `train_batch`, `adam` | 内置交叉熵支持 [C] 和 [N,C,...]，MSE 使用同形状目标。多输入输出、自定义损失和外部梯度使用 `forward_multi`、`step_objective`、`step_with_loss` 或 `vjp`。 / Built-in cross entropy accepts [C] and [N,C,...]. MSE uses matching shapes. Device graphs also support multiple inputs and outputs, scalar objectives and external gradients. |
| [训练计划 / Training plans](../crates/xiyiml-gpu/tests/pointwise_plan.rs) | `step_many`, `fusion_report().pointwise_eliminated` | 同一批多次 SGD 或 Adam 系列更新，最多每 16 步一次提交。连续一元运算最多 8 个合并前向和反向。 / Repeat SGD or Adam-family updates on one batch, up to 16 per submission. Fuse eligible chains of up to eight unary operations in forward and backward. |
| [分组训练 / Parameter groups](gpu-optimizers.md) | `GpuOptimizer`, `optimizer_by_name`, `one_cycle_groups_with_momentum` | F32/F64 模型可按名称分组，张量列表按索引分组。支持 SGD、Adam(W)、RMSprop、Adagrad、Adadelta、Adamax 与权重合并续训。 / F32 and F64 support named model groups, indexed tensor groups and joint checkpoints. |
| [图混合精度 / Autocast](gpu-precision.md) | `mixed_precision_step_as`, `mixed_precision_step_prepared` | F16/BF16 矩阵与卷积，主权重和存储为 F32。 / F16/BF16 rounding for matrix and convolution paths with F32 storage. |
| [紧凑训练 / Packed training](gpu-precision.md) | `accelerate16`, `upload16`, `GpuTensor16` | F16/BF16 卷积、池化、广播、带运行统计的归一化，支持 SGD、Adam 分组调度与恢复。[算子详情](gpu-packed-ops.md)。 / Packed convolution, pooling, broadcasting and normalization. Running statistics and some temporaries use F32. |
| [设备控制流 / Device control flow](portable-training.md) | `device_cond`, `device_while`, `device_until` | 固定形状，可选分批重放。 / Fixed shapes with optional chunked replay. |
| [动态循环 / Dynamic loops](portable-training.md) | `dynamic_while`, `while_vjp`, `while_vjp_f64` | 主机调度，可变状态尺寸与跨步梯度。 / Host scheduling, shape changes and gradients through time. |
| [设备动态循环 / Guarded loops](portable-training.md) | `device_dynamic_while`, `device_while_vjp`, `device_while_vjp_f64` | 传 `None` 按需录制，传 `Some(n)` 限制总步数，可跨块反传。 / Stream shape changes with optional step limits and backpropagate across chunks. |
| [动态模型交换 / Sequence archives](graph-exchange.md) | `bind_sequence`, `GpuSequence` | Loop 和 Scan 可在设备调度，支持严格模式和执行统计。 / Device scheduling for supported F32 Loop and Scan graphs with explicit fallback statistics. |
| [批量提交与重放 / Batch and replay](portable-training.md) | `batch`, `bind_replay` | F32/F64 常驻计算，支持 VJP。 / Typed F32/F64 resident programs including VJPs. |
| [主机控制流 / Eager control flow](portable-training.md) | `cond`, `while_loop` | 张量条件需同步一次。 / One scalar readback for a device predicate. |
| [参数与优化器 / Optimizers](../crates/xiyiml-gpu/tests/graph_adam.rs) | `AcceleratedAdam`, `sync_to_cpu`, `save_weights` | 全设备可训练模型支持 SGD、Adam、AdamW、AMSGrad。可复用同一 IF/PLIF 层的可训练标量。不同层的叶参数仍须独立存储。 / Train device-only models with SGD, Adam, AdamW and AMSGrad. Reusing an IF or PLIF layer shares its scalar. Distinct layers need independent leaf storage. |
| 常驻批次 / Resident batches | `samples`, `regression`, `sequential_batches`, `batches`, `train_epochs`, `fit` | 输入首维为样本，回归目标为二维。多轮沿用同一顺序。`train_epochs` 将均值保留在设备，`fit` 一次读回。 / Batch-first inputs and rank-two regression targets. Epochs reuse the specified order. Keep means on-device with `train_epochs` or read them once with `fit`. |
| 分类评估 / Classification | `GpuBatches::predict_classes`, `accuracy` | 分别读回每个样本的类别或一个正确计数。 / Read one index per sample or a single count of correct predictions. |

## GPU F32 与 PyTorch 对照 · GPU F32 parity

下面的入口按使用方式区分。设备张量的显式 VJP 需要调用者传入上游梯度。自动图只为已登记的节点组合导数。在训练图外执行的集合通信不能用设备命令重放。

Explicit VJPs take upstream gradients. Automatic graph differentiation composes the registered graph nodes. Host collectives run outside command replay.

| 范围 / Area | 入口 / Entry | 使用边界 / Limits |
| --- | --- | --- |
| [延迟初始化层](../crates/xiyiml-gpu/tests/torch_cuda.rs) / Lazy layers | `LazyLinear`、`LazyConv*`、`LazyConvTranspose*`、`LazyBatchNorm*`、`LazyInstanceNorm*` | 先调用 `materialize`，再绑定优化器和 GPU。/ Materialize before optimizer or GPU binding. |
| [归一化](../crates/xiyiml-gpu/tests/batch_norm.rs) / Normalization | `SyncBatchNorm`、`GpuTensor::sync_batch_norm` | 单进程可绑定图。训练时多进程按相同顺序显式调用，主机交换通道统计量，仿射梯度保留在本地。/ Multi-rank training stages channel statistics through the host. Affine gradients remain local. |
| [损失](../crates/xiyiml-gpu/tests/losses.rs) / Objectives | `xiyiml_gpu::losses`、`step_with_loss`、`GpuAdaptiveLogSoftmax` | 目标和类别权重作为常量，返回对模型输出的梯度。自适应分类器有独立训练接口。/ Targets and class weights are constants. Adaptive softmax has a separate training API. |
| [向量与概率](../crates/xiyiml-gpu/tests/torch_cuda.rs) / Vectors | `vector_norm`、`normalize`、`cosine_similarity`、`pairwise_distance`、`pdist`、`cdist`、`one_hot`、`gumbel_softmax` | 显式 VJP。one-hot 由已校验的整数 ID 生成 F32 指示矩阵。硬采样使用保存的软样本反传。/ One-hot indicators are F32. Hard sampling differentiates through the soft sample. |
| [图像与反池化](../crates/xiyiml-gpu/tests/vision_ops.rs) / Spatial | `grid_sample`、`affine_grid`、`interpolate_with_options`、`GpuMaxUnpool` | 支持采样输入和网格梯度。重叠反池化写入同一位置时取行主序最后一个窗口。/ Input and grid VJPs are available. The last window owns repeated unpool destinations. |
| [注意力](../crates/xiyiml-gpu/tests/attention_ext.rs) / Attention | `Gpu::varlen_attn`、`flex_attention`、`upload_block_mask` | 变长训练支持 GQA 和局部窗口，分页缓存用于推理。Flex 自定义分数使用稠密张量。/ Packed training supports GQA and local windows. Paged KV is for inference. Custom scores are dense. |
| [分组矩阵](../crates/xiyiml-gpu/tests/losses.rs) / Grouped matrices | `grouped_mm`、`grouped_mm_vjp` | 2D、3D 混合输入，分组以累计结束位置表示。/ Cumulative group ends for 2D and 3D inputs. |
| [可变激活和算术 / Mutable operations](../crates/xiyiml-gpu/tests/shared_updates.rs) | `InplaceMode`、`relu_`、`add_`、`fill_`、`copy_` | 默认隔离。共享模式让别名和已录制绑定看到写入。 / Opt in to shared writes for aliases and recorded inputs. |
| [低精度矩阵](../crates/xiyiml-gpu/tests/quantization.rs) / Packed operands | `quantization::{quantize_tensor, quantize_tensor_dual, scaled_mm, scaled_grouped_mm, scaled_addmm}` | 二维 FP8、FP4，K 轴分组，F32 累加。 / Optional F16 or BF16 rounding with F32 storage. |
| [设备动量](../crates/xiyiml-gpu/tests/momentum.rs) / SGD momentum | `GpuMomentum`、`Accelerated::apply_momentum_gradients` | 支持 F32、F64 张量列表和 F32 模型参数。 / Momentum, Nesterov, weight decay and dampening. |

### 复现 · Reproduction

使用安装了 PyTorch 2.16 CUDA 的 Python，从仓库根目录执行。三个检查脚本分别运行 Vulkan 测试并对照 CUDA。后续生成命令会更新本地测试样本。完整硬件测试包含双适配器用例。

Run from the repository root with PyTorch 2.16 CUDA. The three check scripts compare Vulkan against CUDA. The generators refresh local test fixtures. The full hardware suite includes two-adapter cases.

```sh
python -B tools/check_torch_gpu_models.py --report tensors.csv
python -B tools/check_torch_gpu_vision.py
python -B tools/check_torch_gpu_attention_ext.py
python -B crates/xiyiml-gpu/tests/fixtures/dropout_cuda.py
python -B tools/generate_gpu_losses.py
python -B tools/generate_gpu_optimizer.py
cargo test --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --tests -- --include-ignored --test-threads=1
```

同掩码对照不要求两个框架从相同种子产生相同随机序列。Hardsigmoid 的二阶参考避开拐点并用等价的分段线性表达式。变长注意力使用 CUDA F32 张量公式，分组乘法使用分组切片上的 CUDA 矩阵乘法。带符号权重的嵌入重整化遵循 CUDA 对幂次的处理，部分幂次与 CPU 结果不同。

Dropout checks use matched masks. The Hardsigmoid second derivative uses an equivalent clamp away from its kinks. Packed attention uses CUDA F32 tensor formulas. Grouped products use CUDA matrix products on matching slices. Embedding renormalization follows CUDA power semantics, which can differ from CPU for signed weights.

## 张量与神经网络 · Tensors and neural networks

| 能力 / Capability | 设备接口或层 / Device API or layer | 图训练与限制 / Graph training and limits |
|---|---|---|
| 矩阵乘法 / Matrix products | `GpuTensor::matmul`, `bmm`, `Linear`, `LinearRelu` | 图中用 `matmul`，支持向量、矩阵和广播反传。通用批量内核最多八个批次轴。`bmm` 要求三维且批量相等。 / Use `matmul` in graphs for vectors, matrices and broadcast gradients. The general batched kernel handles up to eight batch axes. `bmm` requires equal batches and rank three. |
| [矩阵重放 / Bound products](../crates/xiyiml-gpu/tests/gemm_stream.rs) | `bind_matmul`, `bind_matmul_host` | 固定形状推理复用输出，允许更换左侧主机输入。 / Reuse fixed-shape inference outputs, with optional host updates to the left operand. |
| [双线性层 / Bilinear](../crates/xiyiml-gpu/tests/bilinear.rs) | `nn::Bilinear`, `GpuTensor::bilinear`, `bilinear_vjp` | 单输入层计算 `B(x,x)`，左右特征维须相等。独立接口支持两个不同宽度的输入及其梯度。 / The one-input layer evaluates `B(x,x)` with equal feature widths. The tensor API supports distinct inputs of different widths and their gradients. |
| [图像块 / Image patches](../crates/xiyiml-gpu/tests/patches.rs) | `nn::Unfold`, `nn::Fold`, `unfold`, `fold`, `unfold_vjp`, `fold_vjp` | 支持步幅、填充、空洞和重叠累加，图训练自动反传。 / Graph gradients with stride, padding, dilation and overlap summation. |
| [缩放 / Resizing](../crates/xiyiml-gpu/tests/resample.rs) | `Upsample`, `UpsamplingNearest2d`, `UpsamplingBilinear2d`, `ForwardGraph` / `GpuTensor` | `interpolate` 支持 Nearest、NearestExact、Area（1D–3D）、Linear（1D）、Bilinear、Bicubic（2D）、Trilinear（3D）。`interpolate_antialias` 仅支持二维双线性和双三次。 / Graph gradients and explicit tensor VJPs for the modes and ranks listed here. Antialiasing is limited to 2D bilinear and bicubic. |
| [自定义图 / Custom graphs](../crates/xiyiml-gpu/tests/graph_ops.rs) | `ForwardGraph` | 支持正反向 / Forward and backward for `add`, `sub`, `mul`, `div`, `affine`, `matmul`, `reshape`, `transpose`, `permute`, `narrow`, `expand`, `concat`, `split_heads`, `merge_heads`, `sum_dim`, `mean_dim`. |
| 逐元素计算 / Elementwise | `ForwardGraph`, `GpuTensor` | `square`, `abs`, `neg`, `sqrt`, `rsqrt`, `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `asinh`, `acosh`, `atanh`, `erf`, `reciprocal`, `clamp`, `floor`, `ceil`, `round`, `sign`, `trunc`, `frac`, `minimum`, `maximum`. |
| 统计与前缀和 / Statistics and scans | `ForwardGraph`, `GpuTensor` | `var_dim`, `std_dim`, `logsumexp`, `cumsum`, `softmax`, `log_softmax`。图中的 `amin`、`amax` 对应设备 `min_dim`、`max_dim`。 / Graph `amin` and `amax` use device `min_dim` and `max_dim`. Direct `argmin` and `argmax` return host indices. |
| [Mamba3](../crates/xiyiml-gpu/tests/mamba_layer.rs) | `GpuMamba3`, `GpuMamba3State`, `GpuMamba3Vjp`, `GpuMamba3PackedVjp` | 支持整层图训练、SISO/MIMO 与流式状态。稠密与两种打包布局均支持初态、输入和参数梯度。 / Graph training, SISO/MIMO and streaming. Dense and both packed VJPs include input, parameter and initial-state gradients. |
| [变长批次 / Packed batches](../crates/xiyiml-gpu/tests/packed_recurrent.rs) | `GpuPackedSequence`, `GpuRecurrent`, [`GpuPackedSequence64`, `GpuRecurrent64`](../crates/xiyiml-gpu/tests/packed_recurrent64.rs) | RNN、GRU、LSTM 支持 `forward_packed` 与 `vjp_packed`。首末状态使用原批次顺序。 / Packed forward and gradients use original batch order for states. |
| [Mamba3 基础算子 / Primitives](../crates/xiyiml-gpu/tests/mamba.rs) | `heavy_tail_activation`, `mamba3_angles`, `mamba3_coefficients`, `mamba3_rotary` | 支持图训练、独立算子及输入梯度，含分组、初始角度和两种旋转布局。 / Standalone operations, input gradients and graph training, including grouped heads, initial angles and both rotary layouts. |
| 卷积 / Convolution | `GpuConvNd`, `ConvNd`, `Conv2d`, `ConvTranspose1d/2d/3d` | 支持一至三维卷积、转置卷积、分组、深度、空洞卷积及反向。 / Forward and backward for 1D–3D regular, transposed, grouped, depthwise and dilated convolution. |
| [填充与裁剪 / Padding and cropping](../crates/xiyiml-gpu/tests/pointwise_plan.rs) | `ForwardGraph::pad`, `GpuTensor::pad`, `pad_vjp` | 常量、反射、复制、循环，负数裁剪，末轴优先，结果须非空。 / Constant, reflect, replicate and circular padding with negative cropping, last axis first. Output must be nonempty. |
| [填充层 / Padding layers](../crates/xiyiml-gpu/tests/rearrange.rs) | `ZeroPad`, `ConstantPad`, `ReflectionPad`, `ReplicationPad`, `CircularPad` | 支持 1D–3D 的顺序模型与自定义图训练。反射、复制、循环要求通道在前，可带批次轴。 / Train sequential models and custom graphs with 1D–3D padding. Reflect, replicate and circular layers require channel-first input with an optional batch. |
| [可配置卷积 / Configured convolutions](../crates/xiyiml-gpu/tests/configured_conv.rs) | `ConfiguredConv<1/2/3>` | 支持有无批次轴、分组、步幅、膨胀、四种边界、ReLU 融合与反向。 / Batched and unbatched inputs, groups, strides, dilation, four boundary modes, fused ReLU and backward. |
| 池化 / Pooling | `pool_nd`, `adaptive_pool_nd`, `lp_pool_nd`, `*_backward` | 最大、平均、自适应及 Lp 池化可用对应一至三维层训练。用 `max_pool_nd_with_indices` 和 `adaptive_max_pool_nd_with_indices` 保存设备端反池化映射。 / Train with corresponding 1D–3D max, average, adaptive and Lp layers. Input gradients stay on-device. Use the indexed variants to retain a device unpool map. |
| [分数最大池化 / Fractional max pooling](../crates/xiyiml-gpu/tests/pooling.rs) | `FractionalMaxPool2d`, `FractionalMaxPool3d`, `GpuFractionalPool` | 图训练和设备随机流，显式采样时可取索引和反向结果。 / Graph training with a device RNG. Explicit samples expose indices and backward. |
| [前缀与极值 / Scans and extrema](../crates/xiyiml-gpu/tests/layout_coding.rs) | `cumprod`, `logcumsumexp`, `max_first`, `min_first` | 图前向与反向，首个并列极值取得梯度。 / Graph forward and backward with first-winner gradients for tied extrema. |
| [矩阵与形状 / Matrix and shape](../crates/xiyiml-gpu/tests/layout_coding.rs) | `tril`, `triu`, `diagonal`, `diag_embed`, `flatten_range`, `expect_rank` | 支持负轴和非空输出。设备张量另有 `diag`。 / Negative axes and nonempty outputs. Device tensors also expose `diag`. |
| [图形状变换 / Layout](../crates/xiyiml-gpu/tests/layout_coding.rs) | `flip`, `roll`, `rot90`, `select`, `unsqueeze`, `squeeze`, `diff`, `repeat`, `tile`, `repeat_interleave` | 前向和反向。重排最多八维，重复次数固定，差分需非空输出。 / Forward and backward. Reindex up to eight dimensions, use a fixed repeat count and keep difference outputs nonempty. |
| 图像与形状 / Rearrangement | `PixelShuffle`, `PixelUnshuffle`, `ChannelShuffle`, `Unflatten` | 图训练及推理。可直接调用同名的蛇形命名方法。 / Graph forward and backward, with direct tensor methods such as `pixel_shuffle` and `unflatten`. |
| 激活与归一化 / Activations and normalization | [`Activation`](../crates/xiyiml-gpu/src/map.rs), `LayerNorm`, `RmsNorm`, `Softmax`, `LogSoftmax`, `Softmax2d` | 包括 `Celu`、`Threshold`、`Hardshrink`、`Softshrink`。对应层支持反向。 / Includes CELU, threshold, soft and hard shrinkage with backward. |
| [门控与通道激活 / Gates and channel activations](../crates/xiyiml-gpu/tests/nonlinear.rs) | `Glu`, `Softmin`, `Tanhshrink`, `PRelu`, `RRelu`, `LocalResponseNorm` | 可在图中训练。前三个也有图函数。PReLU 斜率可共享或按通道训练，RReLU 的随机状态可同步到 CPU。 / All train in graphs. The first three also have graph functions. PReLU learns a shared slope or one per channel. RReLU can sync RNG state back to the CPU. |
| [随机失活 / Dropout](../crates/xiyiml-gpu/tests/dropout.rs) | `Dropout`, `ChannelDropout`, `AlphaDropout`, `FeatureAlphaDropout`, `snn::layer::Dropout` | 支持独立层训练与评估，SNN 掩码跨时间步共享。同步时写回随机数状态。 / Standalone layers support training and evaluation. Temporal dropout shares masks across frames. Synchronization restores the RNG state on the CPU. |
| 通道归一化 / Channel normalization | `GroupNorm`, `InstanceNorm1d/2d/3d` | 支持反向和可选仿射参数。实例归一化接受有或无批次轴的输入。启用跟踪后，训练更新运行统计量，`sync_to_cpu` 同步到原模型。 / Backward with optional affine parameters. Instance normalization supports batched and unbatched inputs. When tracking is enabled, training updates running statistics and `sync_to_cpu` copies them back. |
| 批归一化 / Batch normalization | [`BatchNorm1d/2d/3d`](../crates/xiyiml-gpu/tests/batch_norm.rs) | 支持反向、可选仿射、固定动量或累积平均。使用批统计时每通道至少两个值。`sync_to_cpu` 同步运行均值、方差和批次计数。 / Backward, optional affine parameters, fixed momentum or cumulative averaging. Batch statistics require two or more values per channel. Sync includes running mean, variance and batch count. |
| 循环层 / Recurrent layers | [`GpuRecurrent`](../crates/xiyiml-gpu/tests/recurrent.rs), `Rnn`, `Gru`, `Lstm`, `RnnCell`, `GruCell`, `LstmCell` | 图训练从零状态开始。支持多层、双向和 LSTM 投影。显式状态用 `forward_with_state` 和 `vjp_with_state`。图接口使用稠密输入，打包布局走专用接口。支持层间 dropout。稠密零初态图还支持二阶方向导数。 / Graph training starts from zero state. Stacked and bidirectional layers, LSTM projections and explicit state gradients are supported. Graphs take dense inputs. Use the packed methods for variable lengths. Interlayer dropout and dense zero-state HVPs are supported. |
| [注意力 / Attention](../crates/xiyiml-gpu/tests/attention_mask.rs) | `scaled_dot_product_attention_masked`, `scaled_dot_product_attention_masked_backward`, `upload_attention_mask` | 支持布尔和 F32 加性掩码、广播、分组查询和因果偏移。图中可用常量掩码，反向只计算 Q、K、V 梯度。 / Supports boolean and additive F32 masks, broadcasting, grouped queries and causal offsets. Graph masks are constant. Only Q, K and V receive gradients. |
| [词嵌入 / Embeddings](../crates/xiyiml-gpu/tests/embedding.rs) | `Embedding`, `EmbeddingBag`, `GpuEmbedding` | 已校验索引、填充、频率缩放、最大范数和稠密梯度。支持二维或一维带偏移的 I64 词袋、空袋、求和、均值和最大值。求和支持逐样本权重及其梯度。 / Checked IDs, padding, frequency scaling, max norm and dense gradients. Fixed or packed I64 bags support sum, mean and max. Sum bags also support per-sample weights and their gradients. |
| Transformer | [`MultiheadAttention`, `TransformerEncoderLayer`, `TransformerEncoder`](../crates/xiyiml-gpu/tests/transformer.rs) | 支持图训练、分组查询、前置或后置归一化。用 `ForwardGraph::decoder` 传入显式记忆分支。支持训练态 dropout、额外键值和零位置。 / Graph training, grouped queries and pre- or post-norm. Pass an explicit memory branch to `ForwardGraph::decoder`. Training supports dropout, bias key/value tokens and zero attention tokens. |

## 脉冲与时间序列 · Spiking and temporal operations

| 设备接口 / Device API | 支持范围 / Coverage | 图训练与限制 / Graph training and limits |
|---|---|---|
| `GpuNeuron` | IF, LIF, QIF, EIF, PLIF, 可学习增益 IF / learned-gain IF | `SpikingLayer` 支持序列及发放率反传、18 种替代梯度。`packed_spikes` 用于压缩读回。 / Sequence and rate gradients with 18 surrogates through `SpikingLayer`. Use `packed_spikes` for compact readback. |
| [标定与编码 / Calibration and coding](../crates/xiyiml-gpu/tests/coding.rs) | `ChannelVoltageScaler`, `AffineKBit`, `GaussianTuning` | 通道缩放、1–24 位仿射量化和直通梯度。高斯调谐输入为 [B,C,S]，输出为 [B,C×S×U]，未发放为正无穷。 / Channel scaling, 1–24 bit affine quantization with straight-through gradients. Gaussian tuning maps [B,C,S] to [B,C×S×U] with positive infinity for silence. |
| [DSR](../crates/xiyiml-gpu/tests/coding.rs) | `DsrNeuron`, `SpikingLayer<DsrNeuron>` | IF/LIF，阈值可训练。直接使用时按时间优先，封装层支持三种时间布局的序列和发放率，排除 Single 模式。 / IF and LIF with trainable thresholds. Direct calls use time-major inputs. The wrapper supports sequence and rate outputs in three layouts, excluding Single mode. |
| [少脉冲解码 / Few-spike decoding](../crates/xiyiml-gpu/tests/coding.rs) | `GpuFewSpike`, `FewSpikeNode`, `HgNode`, `OutlierAwareThresholdNode` | 图训练遵循单步语义。独立接口支持单步及 [K, …] 时间优先多步和对应 VJP。表固定，输入与时间累加须为有限 F32。 / Graphs train with single-step decoding. Use `multi_step` and `multi_step_vjp` for time-major [K, …] inputs. Tables are fixed. Inputs and frame sums must be finite F32. |
| `GpuStatefulNeuron` | AdEx, Izhikevich, IFB, Conductance, PIF, Hodgkin–Huxley, Wang–Buzsáki, Hindmarsh–Rose, Morris–Lecar | `SpikingLayer` 支持输入梯度，[TrainableHh](gpu.md#hh-training) 另支持三路共享电导、膜电压和脉冲读出。初态与轨迹梯度用显式 VJP。 / Input gradients through `SpikingLayer`. HH can also learn three shared conductance gains from voltages or spikes. Explicit VJPs cover initial states and trajectories. |
| [`GpuHhCable`](gpu.md#hh-cable-training) | 单区室群体、多区室树突与有向化学突触 / Populations, dendrites and graded synapses | 可训练膜参数、形态、轴向电导与突触时间常数。支持全隐式迭代、分支并行、F64 Adam、脉冲和电压的 Jacobian 与 Hessian 向量积。 / Implicit solves, parallel trees, F64 Adam and JVPs and HVPs for voltage and spike readouts. |
| [`HhTopology`](snn.md#训练树突连接概率) | F32 候选树混合 / Mixture of candidate trees | 共享权重和连接概率联合求导，支持序列与时间平均读出。 / Joint first derivatives of shared weights and topology logits for sequence and rate readouts. |
| [`HhGatedTree`](snn.md#学习已有树上的连接强度) | F32 轴向连接门控 / Edge gates | 一棵树中的连接概率、通道和可选几何参数联合训练。 / Joint gradients for edge probabilities, channels and optional geometry on a single tree. |
| [`GraphDirection`](gpu.md#组合图的二阶方向导数) | F32 组合图 / Composed graphs | 卷积、池化、随机层、归一化、缩放点积注意力、固定拓扑 HH、图表达式和提供高阶规则的回调。 / Joint HVPs cover supported graph expressions and callbacks with derivative rules. |
| [`ModelDirection`](portable-training.md#自定义模型和二阶导数) | CPU、F32、F64 / Portable derivatives | 支持的图节点可做 JVP、固定种子 HVP 和 MSE HVP。自定义层可用 `GpuRegistry::register_graph`。 / Define custom operators with supported primitives and use JVPs and HVPs on all three backends. |
| [`GpuHhTrainer`](gpu.md#编辑后延续-adam) | 动态编辑 / Editable HH | 单个 HH 层可在训练步间编辑区室和突触并保留 Adam 历史。 / Edit a single HH layer between steps while retaining Adam state. |
| [`Device::bind_graph_f64`](gpu.md#双精度训练和二阶求导) | 双精度计算图 / Double-precision graphs | 固定树 HH、卷积、激活、随机层、归一化、空间变换、嵌入、循环网络和注意力。 / Fixed-tree HH, convolutions, activations, stochastic layers, normalization, spatial transforms, embeddings, recurrent networks and attention. |
| [`DataParallel64`](gpu.md#双输入与数据并行) | 双精度数据并行 / F64 data parallelism | 多个 Vulkan 上下文，主机 F64 归约和可选 TCP 进程组。 / Per-device SGD with sample-weighted host reduction and an optional TCP process group. |
| [`GpuTensor64` 与 `losses::double`](gpu.md#自定义双精度损失) | 双精度设备张量与训练目标 / Resident F64 tensors and losses | `upload_f64`、`tokens_f64`、`step_with_loss_f64`。支持自定义损失和多输出梯度。 / Custom objectives and explicit gradients in model output order. |
| `GpuSrm` | 脉冲响应模型 / Spike response model | 支持输入、复位和阈值三个核的梯度。分段状态经显式接口传递。 / Gradients for input, reset and threshold kernels. Pass chunk states through the explicit API. |
| [权重标准化和时间注意力 / Weight standardization and temporal attention](../crates/xiyiml-gpu/tests/snn_layers.rs) | `snn::layer::{WsLinear, WsConv2d, TemporalWiseAttention}` | 图训练可更新标准化权重与可选增益，每个输出的输入元素数须大于 1。时间注意力支持 `[B,T,F]` 和 `[B,T,C,H,W]`。 / Graph training supports weights and optional gain with fan-in above one. Temporal attention accepts the two batch-first layouts shown here. |
| [时序归一化 / Temporal normalization](../crates/xiyiml-gpu/tests/temporal_norm.rs) | `BatchNormThroughTime`, `TemporalEffectiveBatchNorm` | BNTT 支持 `TimeMajor`、`TimeLast` 和 `BatchFirst`，可只用前若干步。TEBN 需要固定步数的 `[B,T,C,...]`。 / BNTT accepts the three layouts and sequence prefixes. TEBN requires a fixed number of time steps in batch-first layout. Both support graph training. |
| `GpuTemporal` | `Delay`, `VotingLayer`, `SynapseFilter`, `NeuNorm`, `Psn`, `SpikingLayer<Psn>` | 支持图训练与显式 `vjp`。PSN 支持稠密、掩码和滑窗。每次调用从新序列开始。 / Graph training and explicit `vjp`. Dense, masked and sliding PSN. Each call starts a fresh sequence. |
| [`upload_events`, `upload_event_batch`](../crates/xiyiml-gpu/tests/events.rs) | 事件分帧 / Event framing | CPU 分桶，每个事件上传一个 u32 索引。GPU 累加为稠密帧。组批要求分辨率与帧数相同。 / CPU binning sends one u32 index per event. GPU accumulation produces dense frames. Batches require matching resolutions and frame counts. |
| [`MultiDimensionalAttention`](../crates/xiyiml-gpu/tests/layout_coding.rs) | 训练图接受 `[B,T,C,H,W]`，可任意组合时间、通道和空间门控。 / Train with any nonempty combination of temporal, channel and spatial gates on `[B,T,C,H,W]`. |
| [`SpikeCoding`](../crates/xiyiml-gpu/tests/layout_coding.rs), `multi_level_spike_count`, `spike_count_to_binary`, `temporal_bin_sum` | 时间轴在前，计数输入有限。支持图训练、尾部分箱和直通梯度。 / Time-major finite counts, graph training, partial final bins and straight-through gradients. |
| `upload_spikes`, `GpuPackedSpikes`, [`GpuSpikeLinear::forward_neuron`](../crates/xiyiml-gpu/examples/spike_projection.rs) | 按位压缩的二值脉冲 / Bit-packed binary spikes | 可直接线性投影或在设备上解包。压缩线性投影支持 `vjp` 与 `step_gradients`。 / Packed linear projections support backward and SGD without unpacking the input. |
| [在线梯度 / Online gradients](../crates/xiyiml-gpu/tests/placement_online.rs) | `GpuFptt`, `GraphFptt` | SGD，显式状态回调或确定性图上的交叉熵与均方误差。 / SGD with an explicit state callback or deterministic graphs using cross entropy or MSE. |
| [局部学习 / Local learning](../crates/xiyiml-gpu/tests/plasticity.rs) | `GpuStdp::linear`, `GpuStdp::conv`, `GpuStdp::from_conv` | STDP、MSTDP、MSTDPET 支持稠密与一至三维普通卷积突触，调制限仿射形式。 / Dense and regular 1D–3D convolutional STDP, MSTDP and MSTDPET with affine modulation. Local updates are separate from graph gradients. |

图中的时序层不接受 `StepMode::Single`。需要跨调用保留状态时，使用提供显式状态的神经元接口。 / Temporal graph layers exclude `StepMode::Single`. For streaming, use neuron APIs with explicit state.

## 设备重放与投影 · Device replay and projections

- [多输入重放及状态回传](gpu.md#bound-compute)支持多个输出和显式梯度。绑定时固定 Rust 分支。/ [Multi-input replay and feedback](gpu.md#bound-compute) accept multiple outputs and explicit gradients. Rust branches are fixed at capture time.
- [转置乘法](../crates/xiyiml-gpu/tests/projected_scores.rs)可直接使用 `a.matmul_transposed(&b)?`。推理图中，如果转置和乘积都只有一个消费者，三维等批次、批数大于 1、左矩阵不超过 16 行时，可将末两维转置、乘积和按行求和或平均合并。训练保留原图。/ Use `a.matmul_transposed(&b)?` for a transposed right operand. Inference may also fuse the row sum or mean for single-use, rank-three products with identical batch counts above one and up to 16 rows on the left. Training preserves the original graph.
- [单帧梯度](../crates/xiyiml-gpu/tests/compute_replay.rs)支持显式初态和终态种子。32 步 IF 及输入衰减 LIF 使用 Sigmoid 替代梯度时，反向在每个线程内部保留电位。/ Single-frame gradients accept initial state and terminal seeds. For 32-step IF and input-decaying LIF with sigmoid surrogates, each lane retains its own voltage trace.

## 仍需 CPU 的示例 · Examples requiring CPU support

- 无法表达为已支持张量运算的耦合方程、任意 Rust 动态控制流、双精度图未覆盖的 F64 运算及 GPU 未注册的层可留在 CPU。 / Keep coupled equations outside the supported tensor operations, arbitrary Rust control flow, unsupported double-precision operations and unregistered layers on CPU.
- GPU 图仅对已注册节点执行反向传播。跨设备复制会切断 CPU 自动求导图。 / GPU graphs differentiate registered nodes. Transfers detach CPU autograd history.

[图与批量矩阵测试 / Graph and batch tests](../crates/xiyiml-gpu/tests/batched.rs) · [池化 / Pooling](../crates/xiyiml-gpu/tests/pooling.rs) · [时序层 / Temporal layers](../crates/xiyiml-gpu/tests/temporal.rs) · [注意力示例 / Attention example](../crates/xiyiml-gpu/examples/graph_attention.rs)
