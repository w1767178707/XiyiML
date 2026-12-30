# CPU 神经网络算子对照

希夷 `0.1.7-alpha` 源码中的单机 CPU 后端，按 PyTorch 2.16.0 官方目录核对。下表列出卷积、池化、填充、激活、归一化、循环、Transformer、线性层、Dropout、嵌入、距离、损失、视觉、通道重排和函数式接口。目录中涉及分布式、低精度硬件、基础类型和原地修改的项目也保留在表中。模型容器、初始化器、钩子、优化器、ATen 内部算子和第三方扩展不计入这两张表。[torch.nn 上游目录](https://github.com/pytorch/pytorch/blob/v2.16.0/docs/source/nn.md) · [torch.nn.functional 上游目录](https://github.com/pytorch/pytorch/blob/v2.16.0/docs/source/nn.functional.md)

本次共检查 281 个目录条目。281 项均可从 `xiyiml::nn` 或 `xiyiml::nn::functional` 访问。表中的 Rust 路径基于编译所得的 rustdoc。计数描述入口覆盖度，相同的计算会分别出现在层接口和函数式接口中。数值、梯度、存储行为和后端适用范围仍需分别判断。

### 容易混淆的输入和返回值

- `nn::RmsNorm::new(features, None)` 与 `nn::functional::rms_norm(x, shape, weight, None)` 依据计算精度选择默认 epsilon。F16、BF16 输入沿用 F32 的 epsilon，输出保持输入精度。显式传入 `1e-5` 的层继续使用指定值。
- GroupNorm 在分组数和通道数合法后，按批次大小、每组通道数与空间元素个数的乘积检查。乘积为 1 时返回错误。例如 `[1, 4, 1, 1]` 配 4 组会被拒绝，改为批量 2 则可以计算。
- 标量张量可以使用 `softmax_dim(0)` 和 `softmax_dim(-1)`。有限标量的结果为 1，输入梯度为 0。`nn::functional::linear` 支持一维权重，输出移除输入的最后一维。偏置合法性与输入秩和布局有关，参见[对应测试](../tests/cpu_dense_adaptive.rs)。
- 需要自适应最大池化的索引时，调用 `adaptive_max_pool1d_with_indices`、`adaptive_max_pool2d_with_indices`、`adaptive_max_pool3d_with_indices` 或对应层的 `forward_with_indices`。返回值为输出及同形状的 I64 索引张量。索引按每个通道的空间平面展平，重叠窗口的反向贡献会累加。

| 使用场景 | 当前语义 |
| --- | --- |
| 张量与梯度 | 网络主要使用 F64/F32，部分路径支持 F16/BF16。不同层支持的 dtype、空张量和高阶梯度取决于其底层算子。 |
| 卷积与池化 | 显式权重卷积支持分组、步长、膨胀及转置卷积。函数式常规/自适应池化接受带 batch 和省略 batch 的通道优先输入。自适应池化可以通过 `with_axes([None, Some(3)])` 保留输入高度。复数输入使用 `fft::ComplexTensor` 和 `functional::complex_conv{1,2,3}d` 或对应的转置卷积，实部和虚部均可求导。 |
| 归一化 | 函数式批归一化、实例归一化接受独立可选的偏置和缩放，以及成对提供的运行均值、方差。训练时需要独立可更新的缓冲区；评估使用运行统计。 |
| 插值与边缘 | `InterpolationOptions::scaled` 和 `::sized` 分别指定比例和输出尺寸，传给 `interpolate_with_options`。支持重新计算比例、Lanczos、InterArea 和抗锯齿选项，受空间维度和模式限制。浮点常数填充接受无穷大。反射填充同时裁剪另一端时仍使用原始输入边界。 |
| 注意力与 Transformer | `Transformer::forward_pair` 使用 batch-first、已经嵌入的源和目标张量，`forward_masked` 接受编码和解码掩码。`MultiheadAttention::with_extras` 支持附加可训练或全零 K/V。可选 `TransformerConfig::with_bias(false)`、无捕获激活函数和 `Transformer::from_modules`。自定义解码器通过 `forward_multi` 接收目标和编码器输出。RoPE 支持相邻配对和前后半配对，使用调用方提供的余弦、正弦表。 |
| 随机性与嵌入 | 随机层有显式随机状态。函数式 embedding bag 支持 sum、mean、max、padding、offsets 和逐样本权重，按模式校验组合，允许使用调用方自己的权重。可选 `embedding_with_max_norm`、`embedding_bag_with_max_norm` 和 `SparseEmbedding::forward_bags`。 |
| MoE 分组矩阵乘法 | `grouped_mm` 的二维×三维、三维×二维、二维×二维输入分别按行、列、内积维分组，三维×三维输入逐批相乘。CPU 参考路径支持相同的实浮点 dtype 和可重复的 I64 累计端点，允许空组，对未分配的结果行或列填零。用 `Tensor::from_i32` 导入上游 I32 端点，内部无损转成 I64。此入口未提供 FP8、硬件专用缩放、偏置或独立输出 dtype。 |
| 原地激活 | 八个带下划线的激活函数接收 `&mut Tensor`。推理支持可写视图；带梯度的训练要求独占的非叶张量。不可安全更新的别名、叶张量和重叠视图在写入前返回错误。`rrelu_` 接收显式随机数状态，本框架也支持 F16 训练。 |
| 循环层 | `RnnBase::sequence`、`packed_sequence` 共享 RNN、GRU 和 LSTM 的前向入口。状态类型由模型决定，LSTM 同时传递隐藏状态和细胞状态。 |
| 并行 | `DataParallel` 使用 CPU 线程和用户提供的副本构造函数处理批次，支持一阶反传。对支持函数式调用的模型，`forward_higher` 在同一线程依次执行分片以保留高阶求导图。`DistributedDataParallel` 和 `SyncBatchNorm` 使用本机 TCP 进程组。用 DDP 包装整个模型后，`fit`、`fit_with_options` 和 `fit_from_source` 自动按各进程的样本数加权，并在梯度裁剪和更新前同步。自行编写训练循环时，在反传后调用 `sync_gradients()`。所有进程应使用相同训练配置且执行相同数量的前向和更新，每批样本数可以不同。 |
| 低精度乘法 | `ScaledOperand` 借用 FP8 E4M3FN/E5M2 或打包 FP4 E2M1 字节，支持六种缩放策略和三种缩放表布局。CPU 以 F32 累加，再输出 F16、BF16 或 F32。偏置及乘加输入可求导，编码与缩放表作为常量。分组缩放可选择全矩阵缩放表，或使用 `with_grouped_scales` 为每组指定独立的表。 |
| 视觉任务 | 附加的检测框、抑制和 ROI 算子属于视觉任务扩展，单独测试。全表范围限于官方 `torch.nn` 和 `torch.nn.functional`。 |

### CPU 对照范围与使用限制

- `nn::flex_attention` 使用可复用的 `BlockMask` 过滤空块，分数回调接收二维分块和绝对位置，支持捕获可训练张量。与 PyTorch 的接口粒度有差异。无回调、无掩码时走现有 SDPA 路径。
- `nn::varlen_attn` 按累计长度读取紧凑序列，支持分组查询、局部窗口和右下对齐因果掩码。分页缓存、有效缓存长度和预分配输出限推理使用。训练参考来自逐序列 PyTorch CPU SDPA。FlexAttention 前向另与上游 CPU 入口比较，梯度使用等价的可微表达式。
- `functional::quantize_tensor` 及 `quantize_tensor_dual` 在 CPU 对 F16、BF16、F32 输入进行 MXFP8 软件编码，返回原始数据字节、缩放表和逻辑布局。默认按最后两轴的 1×32 块编码。双向模式要求 `Swizzle32_4_4` 和两轴长度都是 32 的倍数。单向平方块模式使用相同的重排布局。量化输出没有自动梯度。[上游量化内核](https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.quantize_tensor.html)有设备限制，CPU 字节对照使用 PyTorch 的参考实现。
- PyTorch 2.16 CPU 的 InterArea 只提供前向。XiyiML 的额外反向路径用前向基向量得到的矩阵转置验证。不同框架的随机数流也有区别，随机层测试使用相同掩码对照。
- 交叉熵和 NLL 的均值归约在有效标签全部忽略时返回 NaN，梯度为零。有效目标的权重和恰好为零时可能出现非有限梯度。Linear CE 在这条特殊路径会构造完整 logits。对软标签应由调用者保证非负和归一化。

[运行 CPU 行为对照](testing.md) · [专项回归](../tests/ann_cpu_parity.rs) · [可执行示例](../examples/cpu_operators.rs)

从源码根目录运行 `python tools/audit_ann_operators.py --check`，可从 rustdoc 复查下表。离线模式使用 `--sources DIR`，目录内需包含上游的 `nn.md` 和 `nn.functional.md`。

## torch.nn

核对 155 项，均可从 Rust 公共 API 访问。

| 官方类别 | PyTorch 入口 | 希夷入口 |
| --- | --- | --- |
| Convolution Layers | `Conv1d` | `nn::Conv1d` |
| Convolution Layers | `Conv2d` | `nn::Conv2d` |
| Convolution Layers | `Conv3d` | `nn::Conv3d` |
| Convolution Layers | `ConvTranspose1d` | `nn::ConvTranspose1d` |
| Convolution Layers | `ConvTranspose2d` | `nn::ConvTranspose2d` |
| Convolution Layers | `ConvTranspose3d` | `nn::ConvTranspose3d` |
| Convolution Layers | `LazyConv1d` | `nn::LazyConv1d` |
| Convolution Layers | `LazyConv2d` | `nn::LazyConv2d` |
| Convolution Layers | `LazyConv3d` | `nn::LazyConv3d` |
| Convolution Layers | `LazyConvTranspose1d` | `nn::LazyConvTranspose1d` |
| Convolution Layers | `LazyConvTranspose2d` | `nn::LazyConvTranspose2d` |
| Convolution Layers | `LazyConvTranspose3d` | `nn::LazyConvTranspose3d` |
| Convolution Layers | `Unfold` | `nn::Unfold` |
| Convolution Layers | `Fold` | `nn::Fold` |
| Pooling layers | `MaxPool1d` | `nn::MaxPool1d` |
| Pooling layers | `MaxPool2d` | `nn::MaxPool2d` |
| Pooling layers | `MaxPool3d` | `nn::MaxPool3d` |
| Pooling layers | `MaxUnpool1d` | `nn::MaxUnpool1d` |
| Pooling layers | `MaxUnpool2d` | `nn::MaxUnpool2d` |
| Pooling layers | `MaxUnpool3d` | `nn::MaxUnpool3d` |
| Pooling layers | `AvgPool1d` | `nn::AvgPool1d` |
| Pooling layers | `AvgPool2d` | `nn::AvgPool2d` |
| Pooling layers | `AvgPool3d` | `nn::AvgPool3d` |
| Pooling layers | `FractionalMaxPool2d` | `nn::FractionalMaxPool2d` |
| Pooling layers | `FractionalMaxPool3d` | `nn::FractionalMaxPool3d` |
| Pooling layers | `LPPool1d` | `nn::LpPool1d` |
| Pooling layers | `LPPool2d` | `nn::LpPool2d` |
| Pooling layers | `LPPool3d` | `nn::LpPool3d` |
| Pooling layers | `AdaptiveMaxPool1d` | `nn::AdaptiveMaxPool1d` |
| Pooling layers | `AdaptiveMaxPool2d` | `nn::AdaptiveMaxPool2d` |
| Pooling layers | `AdaptiveMaxPool3d` | `nn::AdaptiveMaxPool3d` |
| Pooling layers | `AdaptiveAvgPool1d` | `nn::AdaptiveAvgPool1d` |
| Pooling layers | `AdaptiveAvgPool2d` | `nn::AdaptiveAvgPool2d` |
| Pooling layers | `AdaptiveAvgPool3d` | `nn::AdaptiveAvgPool3d` |
| Padding Layers | `ReflectionPad1d` | `nn::ReflectionPad1d` |
| Padding Layers | `ReflectionPad2d` | `nn::ReflectionPad2d` |
| Padding Layers | `ReflectionPad3d` | `nn::ReflectionPad3d` |
| Padding Layers | `ReplicationPad1d` | `nn::ReplicationPad1d` |
| Padding Layers | `ReplicationPad2d` | `nn::ReplicationPad2d` |
| Padding Layers | `ReplicationPad3d` | `nn::ReplicationPad3d` |
| Padding Layers | `ZeroPad1d` | `nn::ZeroPad1d` |
| Padding Layers | `ZeroPad2d` | `nn::ZeroPad2d` |
| Padding Layers | `ZeroPad3d` | `nn::ZeroPad3d` |
| Padding Layers | `ConstantPad1d` | `nn::ConstantPad1d` |
| Padding Layers | `ConstantPad2d` | `nn::ConstantPad2d` |
| Padding Layers | `ConstantPad3d` | `nn::ConstantPad3d` |
| Padding Layers | `CircularPad1d` | `nn::CircularPad1d` |
| Padding Layers | `CircularPad2d` | `nn::CircularPad2d` |
| Padding Layers | `CircularPad3d` | `nn::CircularPad3d` |
| Non-linear Activations (weighted sum, nonlinearity) | `ELU` | `nn::Elu` |
| Non-linear Activations (weighted sum, nonlinearity) | `Hardshrink` | `nn::Hardshrink` |
| Non-linear Activations (weighted sum, nonlinearity) | `Hardsigmoid` | `nn::Hardsigmoid` |
| Non-linear Activations (weighted sum, nonlinearity) | `Hardtanh` | `nn::Hardtanh` |
| Non-linear Activations (weighted sum, nonlinearity) | `Hardswish` | `nn::Hardswish` |
| Non-linear Activations (weighted sum, nonlinearity) | `LeakyReLU` | `nn::LeakyRelu` |
| Non-linear Activations (weighted sum, nonlinearity) | `LogSigmoid` | `nn::LogSigmoid` |
| Non-linear Activations (weighted sum, nonlinearity) | `MultiheadAttention` | `nn::MultiheadAttention` |
| Non-linear Activations (weighted sum, nonlinearity) | `PReLU` | `nn::PRelu` |
| Non-linear Activations (weighted sum, nonlinearity) | `ReLU` | `nn::Relu` |
| Non-linear Activations (weighted sum, nonlinearity) | `ReLU6` | `nn::Relu6` |
| Non-linear Activations (weighted sum, nonlinearity) | `RReLU` | `nn::RRelu` |
| Non-linear Activations (weighted sum, nonlinearity) | `SELU` | `nn::Selu` |
| Non-linear Activations (weighted sum, nonlinearity) | `CELU` | `nn::Celu` |
| Non-linear Activations (weighted sum, nonlinearity) | `GELU` | `nn::Gelu` |
| Non-linear Activations (weighted sum, nonlinearity) | `Sigmoid` | `nn::Sigmoid` |
| Non-linear Activations (weighted sum, nonlinearity) | `SiLU` | `nn::Silu` |
| Non-linear Activations (weighted sum, nonlinearity) | `Mish` | `nn::Mish` |
| Non-linear Activations (weighted sum, nonlinearity) | `Softplus` | `nn::Softplus` |
| Non-linear Activations (weighted sum, nonlinearity) | `Softshrink` | `nn::Softshrink` |
| Non-linear Activations (weighted sum, nonlinearity) | `Softsign` | `nn::Softsign` |
| Non-linear Activations (weighted sum, nonlinearity) | `Tanh` | `nn::Tanh` |
| Non-linear Activations (weighted sum, nonlinearity) | `Tanhshrink` | `nn::Tanhshrink` |
| Non-linear Activations (weighted sum, nonlinearity) | `Threshold` | `nn::Threshold` |
| Non-linear Activations (weighted sum, nonlinearity) | `GLU` | `nn::Glu` |
| Non-linear Activations (other) | `Softmin` | `nn::Softmin` |
| Non-linear Activations (other) | `Softmax` | `nn::Softmax` |
| Non-linear Activations (other) | `Softmax2d` | `nn::Softmax2d` |
| Non-linear Activations (other) | `LogSoftmax` | `nn::LogSoftmax` |
| Non-linear Activations (other) | `AdaptiveLogSoftmaxWithLoss` | `nn::AdaptiveLogSoftmaxWithLoss` |
| Normalization Layers | `BatchNorm1d` | `nn::BatchNorm1d` |
| Normalization Layers | `BatchNorm2d` | `nn::BatchNorm2d` |
| Normalization Layers | `BatchNorm3d` | `nn::BatchNorm3d` |
| Normalization Layers | `LazyBatchNorm1d` | `nn::LazyBatchNorm1d` |
| Normalization Layers | `LazyBatchNorm2d` | `nn::LazyBatchNorm2d` |
| Normalization Layers | `LazyBatchNorm3d` | `nn::LazyBatchNorm3d` |
| Normalization Layers | `GroupNorm` | `nn::GroupNorm` |
| Normalization Layers | `SyncBatchNorm` | `nn::SyncBatchNorm` |
| Normalization Layers | `InstanceNorm1d` | `nn::InstanceNorm1d` |
| Normalization Layers | `InstanceNorm2d` | `nn::InstanceNorm2d` |
| Normalization Layers | `InstanceNorm3d` | `nn::InstanceNorm3d` |
| Normalization Layers | `LazyInstanceNorm1d` | `nn::LazyInstanceNorm1d` |
| Normalization Layers | `LazyInstanceNorm2d` | `nn::LazyInstanceNorm2d` |
| Normalization Layers | `LazyInstanceNorm3d` | `nn::LazyInstanceNorm3d` |
| Normalization Layers | `LayerNorm` | `nn::LayerNorm` |
| Normalization Layers | `LocalResponseNorm` | `nn::LocalResponseNorm` |
| Normalization Layers | `RMSNorm` | `nn::RmsNorm` |
| Recurrent Layers | `RNNBase` | `nn::RnnBase` |
| Recurrent Layers | `RNN` | `nn::Rnn` |
| Recurrent Layers | `LSTM` | `nn::Lstm` |
| Recurrent Layers | `GRU` | `nn::Gru` |
| Recurrent Layers | `RNNCell` | `nn::RnnCell` |
| Recurrent Layers | `LSTMCell` | `nn::LstmCell` |
| Recurrent Layers | `GRUCell` | `nn::GruCell` |
| Transformer Layers | `Transformer` | `nn::Transformer` |
| Transformer Layers | `TransformerEncoder` | `nn::TransformerEncoder` |
| Transformer Layers | `TransformerDecoder` | `nn::TransformerDecoder` |
| Transformer Layers | `TransformerEncoderLayer` | `nn::TransformerEncoderLayer` |
| Transformer Layers | `TransformerDecoderLayer` | `nn::TransformerDecoderLayer` |
| Linear Layers | `Identity` | `nn::Identity` |
| Linear Layers | `Linear` | `nn::Linear` |
| Linear Layers | `Bilinear` | `nn::Bilinear` |
| Linear Layers | `LazyLinear` | `nn::LazyLinear` |
| Dropout Layers | `Dropout` | `nn::Dropout` |
| Dropout Layers | `Dropout1d` | `nn::Dropout1d` |
| Dropout Layers | `Dropout2d` | `nn::Dropout2d` |
| Dropout Layers | `Dropout3d` | `nn::Dropout3d` |
| Dropout Layers | `AlphaDropout` | `nn::AlphaDropout` |
| Dropout Layers | `FeatureAlphaDropout` | `nn::FeatureAlphaDropout` |
| Sparse Layers | `Embedding` | `nn::Embedding` |
| Sparse Layers | `EmbeddingBag` | `nn::EmbeddingBag` |
| Distance Functions | `CosineSimilarity` | `nn::CosineSimilarity` |
| Distance Functions | `PairwiseDistance` | `nn::PairwiseDistance` |
| Loss Functions | `L1Loss` | `nn::L1Loss` |
| Loss Functions | `MSELoss` | `nn::MseLoss` |
| Loss Functions | `CrossEntropyLoss` | `nn::CrossEntropyLoss` |
| Loss Functions | `LinearCrossEntropyLoss` | `nn::LinearCrossEntropyLoss` |
| Loss Functions | `LinearCrossEntropyOptions` | `nn::LinearCrossEntropyConfig` |
| Loss Functions | `CTCLoss` | `nn::CtcLoss` |
| Loss Functions | `NLLLoss` | `nn::NllLoss` |
| Loss Functions | `PoissonNLLLoss` | `nn::PoissonNllLoss` |
| Loss Functions | `GaussianNLLLoss` | `nn::GaussianNllLoss` |
| Loss Functions | `KLDivLoss` | `nn::KlDivLoss` |
| Loss Functions | `BCELoss` | `nn::BceLoss` |
| Loss Functions | `BCEWithLogitsLoss` | `nn::BceWithLogitsLoss` |
| Loss Functions | `MarginRankingLoss` | `nn::MarginRankingLoss` |
| Loss Functions | `HingeEmbeddingLoss` | `nn::HingeEmbeddingLoss` |
| Loss Functions | `MultiLabelMarginLoss` | `nn::MultiLabelMarginLoss` |
| Loss Functions | `HuberLoss` | `nn::HuberLoss` |
| Loss Functions | `SmoothL1Loss` | `nn::SmoothL1Loss` |
| Loss Functions | `SoftMarginLoss` | `nn::SoftMarginLoss` |
| Loss Functions | `MultiLabelSoftMarginLoss` | `nn::MultiLabelSoftMarginLoss` |
| Loss Functions | `CosineEmbeddingLoss` | `nn::CosineEmbeddingLoss` |
| Loss Functions | `MultiMarginLoss` | `nn::MultiMarginLoss` |
| Loss Functions | `TripletMarginLoss` | `nn::TripletMarginLoss` |
| Loss Functions | `TripletMarginWithDistanceLoss` | `nn::TripletMarginWithDistanceLoss` |
| Vision Layers | `PixelShuffle` | `nn::PixelShuffle` |
| Vision Layers | `PixelUnshuffle` | `nn::PixelUnshuffle` |
| Vision Layers | `Upsample` | `nn::Upsample` |
| Vision Layers | `UpsamplingNearest2d` | `nn::UpsamplingNearest2d` |
| Vision Layers | `UpsamplingBilinear2d` | `nn::UpsamplingBilinear2d` |
| Shuffle Layers | `ChannelShuffle` | `nn::ChannelShuffle` |
| DataParallel Layers (multi-GPU, distributed) | `DataParallel` | `nn::DataParallel` |
| DataParallel Layers (multi-GPU, distributed) | `DistributedDataParallel` | `nn::DistributedDataParallel` |
| Utilities | `Flatten` | `nn::Flatten` |
| Utilities | `Unflatten` | `nn::Unflatten` |

## torch.nn.functional

核对 126 项，均可从 Rust 公共 API 访问。

| 官方类别 | PyTorch 入口 | 希夷入口 |
| --- | --- | --- |
| Convolution functions | `conv1d` | `nn::functional::conv1d` |
| Convolution functions | `conv2d` | `nn::functional::conv2d` |
| Convolution functions | `conv3d` | `nn::functional::conv3d` |
| Convolution functions | `conv_transpose1d` | `nn::functional::conv_transpose1d` |
| Convolution functions | `conv_transpose2d` | `nn::functional::conv_transpose2d` |
| Convolution functions | `conv_transpose3d` | `nn::functional::conv_transpose3d` |
| Convolution functions | `unfold` | `nn::functional::unfold` |
| Convolution functions | `fold` | `nn::functional::fold` |
| Pooling functions | `avg_pool1d` | `nn::functional::avg_pool1d` |
| Pooling functions | `avg_pool2d` | `nn::functional::avg_pool2d` |
| Pooling functions | `avg_pool3d` | `nn::functional::avg_pool3d` |
| Pooling functions | `max_pool1d` | `nn::functional::max_pool1d` |
| Pooling functions | `max_pool2d` | `nn::functional::max_pool2d` |
| Pooling functions | `max_pool3d` | `nn::functional::max_pool3d` |
| Pooling functions | `max_unpool1d` | `nn::functional::max_unpool1d` |
| Pooling functions | `max_unpool2d` | `nn::functional::max_unpool2d` |
| Pooling functions | `max_unpool3d` | `nn::functional::max_unpool3d` |
| Pooling functions | `lp_pool1d` | `nn::functional::lp_pool1d` |
| Pooling functions | `lp_pool2d` | `nn::functional::lp_pool2d` |
| Pooling functions | `lp_pool3d` | `nn::functional::lp_pool3d` |
| Pooling functions | `adaptive_max_pool1d` | `nn::functional::adaptive_max_pool1d` |
| Pooling functions | `adaptive_max_pool2d` | `nn::functional::adaptive_max_pool2d` |
| Pooling functions | `adaptive_max_pool3d` | `nn::functional::adaptive_max_pool3d` |
| Pooling functions | `adaptive_avg_pool1d` | `nn::functional::adaptive_avg_pool1d` |
| Pooling functions | `adaptive_avg_pool2d` | `nn::functional::adaptive_avg_pool2d` |
| Pooling functions | `adaptive_avg_pool3d` | `nn::functional::adaptive_avg_pool3d` |
| Pooling functions | `fractional_max_pool2d` | `nn::functional::fractional_max_pool2d` |
| Pooling functions | `fractional_max_pool3d` | `nn::functional::fractional_max_pool3d` |
| Attention Mechanisms | `scaled_dot_product_attention` | `nn::functional::scaled_dot_product_attention` |
| Non-linear activation functions | `threshold` | `nn::functional::threshold` |
| Non-linear activation functions | `threshold_` | `nn::functional::threshold_` |
| Non-linear activation functions | `relu` | `nn::functional::relu` |
| Non-linear activation functions | `relu_` | `nn::functional::relu_` |
| Non-linear activation functions | `hardtanh` | `nn::functional::hardtanh` |
| Non-linear activation functions | `hardtanh_` | `nn::functional::hardtanh_` |
| Non-linear activation functions | `hardswish` | `nn::functional::hardswish` |
| Non-linear activation functions | `relu6` | `nn::functional::relu6` |
| Non-linear activation functions | `elu` | `nn::functional::elu` |
| Non-linear activation functions | `elu_` | `nn::functional::elu_` |
| Non-linear activation functions | `selu` | `nn::functional::selu` |
| Non-linear activation functions | `celu` | `nn::functional::celu` |
| Non-linear activation functions | `leaky_relu` | `nn::functional::leaky_relu` |
| Non-linear activation functions | `leaky_relu_` | `nn::functional::leaky_relu_` |
| Non-linear activation functions | `prelu` | `nn::functional::prelu` |
| Non-linear activation functions | `rrelu` | `nn::functional::rrelu` |
| Non-linear activation functions | `rrelu_` | `nn::functional::rrelu_` |
| Non-linear activation functions | `glu` | `nn::functional::glu` |
| Non-linear activation functions | `gelu` | `nn::functional::gelu` |
| Non-linear activation functions | `logsigmoid` | `nn::functional::logsigmoid` |
| Non-linear activation functions | `hardshrink` | `nn::functional::hardshrink` |
| Non-linear activation functions | `tanhshrink` | `nn::functional::tanhshrink` |
| Non-linear activation functions | `softsign` | `nn::functional::softsign` |
| Non-linear activation functions | `softplus` | `nn::functional::softplus` |
| Non-linear activation functions | `softmin` | `nn::functional::softmin` |
| Non-linear activation functions | `softmax` | `nn::functional::softmax` |
| Non-linear activation functions | `softshrink` | `nn::functional::softshrink` |
| Non-linear activation functions | `gumbel_softmax` | `nn::functional::gumbel_softmax` |
| Non-linear activation functions | `log_softmax` | `nn::functional::log_softmax` |
| Non-linear activation functions | `tanh` | `nn::functional::tanh` |
| Non-linear activation functions | `sigmoid` | `nn::functional::sigmoid` |
| Non-linear activation functions | `hardsigmoid` | `nn::functional::hardsigmoid` |
| Non-linear activation functions | `silu` | `nn::functional::silu` |
| Non-linear activation functions | `mish` | `nn::functional::mish` |
| Non-linear activation functions | `batch_norm` | `nn::functional::batch_norm` |
| Non-linear activation functions | `group_norm` | `nn::functional::group_norm` |
| Non-linear activation functions | `instance_norm` | `nn::functional::instance_norm` |
| Non-linear activation functions | `layer_norm` | `nn::functional::layer_norm` |
| Non-linear activation functions | `local_response_norm` | `nn::functional::local_response_norm` |
| Non-linear activation functions | `rms_norm` | `nn::functional::rms_norm` |
| Non-linear activation functions | `normalize` | `nn::functional::normalize` |
| Linear functions | `linear` | `nn::functional::linear` |
| Linear functions | `bilinear` | `nn::functional::bilinear` |
| Dropout functions | `dropout` | `nn::functional::dropout` |
| Dropout functions | `alpha_dropout` | `nn::functional::alpha_dropout` |
| Dropout functions | `feature_alpha_dropout` | `nn::functional::feature_alpha_dropout` |
| Dropout functions | `dropout1d` | `nn::functional::dropout1d` |
| Dropout functions | `dropout2d` | `nn::functional::dropout2d` |
| Dropout functions | `dropout3d` | `nn::functional::dropout3d` |
| Sparse functions | `embedding` | `nn::functional::embedding` |
| Sparse functions | `embedding_bag` | `nn::functional::embedding_bag` |
| Sparse functions | `one_hot` | `nn::functional::one_hot` |
| Distance functions | `pairwise_distance` | `nn::functional::pairwise_distance` |
| Distance functions | `cosine_similarity` | `nn::functional::cosine_similarity` |
| Distance functions | `pdist` | `nn::functional::pdist` |
| Loss functions | `binary_cross_entropy` | `nn::functional::binary_cross_entropy` |
| Loss functions | `binary_cross_entropy_with_logits` | `nn::functional::binary_cross_entropy_with_logits` |
| Loss functions | `poisson_nll_loss` | `nn::functional::poisson_nll_loss` |
| Loss functions | `cosine_embedding_loss` | `nn::functional::cosine_embedding_loss` |
| Loss functions | `cross_entropy` | `nn::functional::cross_entropy` |
| Loss functions | `ctc_loss` | `nn::functional::ctc_loss` |
| Loss functions | `gaussian_nll_loss` | `nn::functional::gaussian_nll_loss` |
| Loss functions | `hinge_embedding_loss` | `nn::functional::hinge_embedding_loss` |
| Loss functions | `kl_div` | `nn::functional::kl_div` |
| Loss functions | `l1_loss` | `nn::functional::l1_loss` |
| Loss functions | `linear_cross_entropy` | `nn::functional::linear_cross_entropy` |
| Loss functions | `mse_loss` | `nn::functional::mse_loss` |
| Loss functions | `margin_ranking_loss` | `nn::functional::margin_ranking_loss` |
| Loss functions | `multilabel_margin_loss` | `nn::functional::multilabel_margin_loss` |
| Loss functions | `multilabel_soft_margin_loss` | `nn::functional::multilabel_soft_margin_loss` |
| Loss functions | `multi_margin_loss` | `nn::functional::multi_margin_loss` |
| Loss functions | `nll_loss` | `nn::functional::nll_loss` |
| Loss functions | `huber_loss` | `nn::functional::huber_loss` |
| Loss functions | `smooth_l1_loss` | `nn::functional::smooth_l1_loss` |
| Loss functions | `soft_margin_loss` | `nn::functional::soft_margin_loss` |
| Loss functions | `triplet_margin_loss` | `nn::functional::triplet_margin_loss` |
| Loss functions | `triplet_margin_with_distance_loss` | `nn::functional::triplet_margin_with_distance_loss` |
| Vision functions | `pixel_shuffle` | `nn::functional::pixel_shuffle` |
| Vision functions | `pixel_unshuffle` | `nn::functional::pixel_unshuffle` |
| Vision functions | `pad` | `nn::functional::pad` |
| Vision functions | `interpolate` | `nn::functional::interpolate` |
| Vision functions | `upsample` | `nn::functional::upsample` |
| Vision functions | `upsample_nearest` | `nn::functional::upsample_nearest` |
| Vision functions | `upsample_bilinear` | `nn::functional::upsample_bilinear` |
| Vision functions | `grid_sample` | `nn::functional::grid_sample` |
| Vision functions | `affine_grid` | `nn::functional::affine_grid` |
| DataParallel functions (multi-GPU, distributed) | `data_parallel` | `nn::functional::data_parallel` |
| Low-Precision functions | `ScalingType` | `nn::functional::ScalingType` |
| Low-Precision functions | `SwizzleType` | `nn::functional::SwizzleType` |
| Low-Precision functions | `ScalingAlgorithm` | `nn::functional::ScalingAlgorithm` |
| Low-Precision functions | `quantize_tensor` | `nn::functional::quantize_tensor` |
| Low-Precision functions | `quantize_tensor_dual` | `nn::functional::quantize_tensor_dual` |
| Low-Precision functions | `grouped_mm` | `nn::functional::grouped_mm` |
| Low-Precision functions | `scaled_mm` | `nn::functional::scaled_mm` |
| Low-Precision functions | `scaled_addmm` | `nn::functional::scaled_addmm` |
| Low-Precision functions | `scaled_addmm_` | `nn::functional::scaled_addmm_` |
| Low-Precision functions | `scaled_grouped_mm` | `nn::functional::scaled_grouped_mm` |
