# Transformer 脉冲转换与生成

## 从 PyTorch 的评估图导入

在项目根目录运行 Python 导出端，需要 PyTorch 和 safetensors。传入你信任的已构造模型，FX 跟踪会实际调用模型代码。文件中只保存权重和描述节点连接的元数据，Rust 端无需 Python 或 pickle。

```python
from tools.snn_bridge import export_ann
export_ann(model.eval(), "classifier.safetensors")
```

```rust
use xiyiml::{Result, Tensor, snn::conversion::{Calibration, ExternalAnn}};

fn compare(samples: &Tensor) -> Result<(Tensor, Tensor)> {
    let model = ExternalAnn::load("classifier.safetensors")?;
    let reference = model.forward(samples)?;
    let converted = model.convert(samples, Calibration::Max)?;
    let spikes = converted.rate(samples, 128)?;
    Ok((reference, spikes))
}
```

先用同一批预处理样本核对 `reference` 和 PyTorch 输出，再检查发放率近似误差。需要按批次校准时调用 `model.graph()?` 获取 `ConversionGraph` 和输出节点。

### 评估图覆盖范围

输入和输出各一个张量，参数和运行统计使用统一的 F32 或 F64。导出器不需要样例输入，也不会用样例批量和分辨率替换输入形状。一个模块被多次调用时，每次调用分别保存权重快照。旧版卷积与池化描述仍可读入。

| 类别 | 可用操作 |
| --- | --- |
| 仿射层 | Linear，Conv1d、Conv2d、Conv3d，含分组、膨胀、对称填充、`same` 和 `valid` |
| 归一化 | BatchNorm1d、BatchNorm2d、BatchNorm3d，使用训练后保存的均值和方差 |
| 激活和形状 | 非原地 ReLU、ReLU6，Flatten，静态正尺寸 Unflatten，ChannelShuffle，PixelShuffle 和 PixelUnshuffle |
| 池化和空间变换 | 部分 MaxPool2d、AvgPool2d，一至三维自适应平均和最大池化，四维 NCHW 最近邻及双线性插值 |
| 多路径图 | 广播加减乘、右侧常数加减乘、沿非批次正轴的 `torch.cat`、评估态 Identity 和 Dropout |
| 条件选择 | 可嵌套的 `torch.cond`，支持输入或中间张量的均值、总和、单轴长度与常数比较 |

### 可变空间尺寸

例如，在编码器和解码器合并之前，按旁路特征的当前尺寸插值。下面的 `skip.shape[-2:]` 在 Rust 执行时读取，每次调用可以传入不同的高和宽。

```python
class Merge(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = torch.nn.MaxPool2d(2)

    def forward(self, x):
        skip = torch.relu(x)
        branch = torch.nn.functional.interpolate(
            self.pool(skip), size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        return torch.cat((skip, branch), dim=1)
```

可指定固定输出尺寸、正整数缩放倍数或 `other.shape[-2:]`。不接受会改变取整语义的非整数缩放和抗锯齿。用 `y.reshape(y.shape[0], -1)` 或 `y.view(y.size(0), -1)` 展平批次之外的轴时，使用运行时批量。固定输入特征数的 Linear 层仍要求最后一维与权重相匹配。

### 动态条件

```python
import torch
from tools.snn_bridge import export_ann

class SelectByMean(torch.nn.Module):
    def forward(self, x):
        return torch.cond(
            x.mean() > 0,
            lambda t: torch.relu(t + 0.125),
            lambda t: torch.relu(t * 0.5 - 0.25),
            (x,),
        )

export_ann(SelectByMean().eval(), "select.safetensors")
```

- 允许 `x.mean()`、`x.sum()`、`x.size(d)` 或 `x.shape[d]` 使用 `>`、`>=`、`<`、`<=`、`==`、`!=` 与常数比较。`x` 可以是图输入或中间张量。归约覆盖整个张量，每批选择一次分支。尺寸比较使用整数常数，支持负轴。每次运行按当前输入选择结果，校准样本不会固定该选择。
- 两条分支都必须只包含受支持的纯张量运算，并且对每个允许的输入均可求值。Rust 计算两个分支后选择同形、同类型的结果。ANN 反向仅沿选中的分支传递输出梯度。脉冲转换时两条分支各自校准和推进膜电位，因此不适用于依赖惰性执行或条件副作用的模型。
- 嵌套条件同样在运行时判断。转换为发放率模型后，如果判断依赖已脉冲化的中间激活，就会读到当前时间步的脉冲，两条路径可能随时间交替。需要稳定路由时，可把判定放在脉冲层之前。
- 不支持基于运行数据的 Python `if`、逐样本分支、任意循环和分支内写操作。FX 跟踪不能保留表达式时导出会报错。请检查每条路径，尤其是接近判定阈值时，浮点归约次序可能改变比较结果。

### 复现评估对照

```powershell
python tools/generate_snn_external.py
python tools/generate_snn_external_dynamic.py
cargo test --test snn_external --test snn_external_dynamic
```

仓库包含两组离线对照数据。动态用例覆盖两种输入分辨率、不同批量、运行时反转条件、跨分支梯度和校准后重新选择路径。`Nested` 用例通过改变中间张量的均值和总和，依次触发外层分支及内层两条路径。PyTorch 只在重新生成数据时需要。

## 从已有模型转换

先把源网络切换到评估模式。时间差分图的输入为连续的增量，形状为 `[时间步, 批量, token 数, 特征数]`。设前 t 步输入的和为 X，图在该步输出 f(X) 与前一步累计输出之差。对时间求和可恢复原网络在累计输入上的输出。精确模式保留自动微分。

```rust
use xiyiml::{DType, Result, Tensor, nn::{Module, TransformerConfig, TransformerEncoder},
    random::Rng, snn::conversion::transformer::{StaConfig, TemporalGraph}};

fn main() -> Result<()> {
    let cfg = TransformerConfig { feedforward_dim: 16, ..TransformerConfig::new(8, 2) };
    let mut model = TransformerEncoder::new(cfg, 1, true, &mut Rng::new(17))?;
    model.eval();
    let trace = TemporalGraph::encoder(&model, Default::default())?;
    let frame = Tensor::new((0..24).map(|i| i as f64 / 24.).collect(), [1, 3, 8])?;
    let increments = frame.scale(0.25)?.unsqueeze(0)?.expand(&[4, 1, 3, 8])?;
    let (delta, _) = trace.run(std::slice::from_ref(&increments), None)?;
    let y = delta.sum_dim(0, false)?;
    for (a, b) in y.data().iter().zip(model.forward(&frame)?.data()) {
        assert!((a - b).abs() < 1e-9);
    }
    let plan = trace.calibrate_sta([[frame]], StaConfig { time_steps: 4, ..Default::default() })?;
    let (_, state) = plan.run(&[increments.narrow(0, 0, 2)?], None)?;
    let (_, state) = plan.run(&[increments.narrow(0, 2, 2)?], Some(&state))?;
    assert_eq!(state.cumulative_output().dtype(), DType::F64);
    Ok(())
}
```

- `TemporalGraph::sequential` 展开嵌套顺序容器、顺序残差分支及原生编码器。`encoder`、`decoder` 和 `transformer` 支持静态掩码、归一化顺序和交叉注意力。解码器按目标、记忆顺序输入。完整网络按源、目标顺序输入。
- `ConversionGraph::temporal` 沿已有分支图提取输出依赖。自定义纯函数可通过 `TemporalGraph::apply` 注册。自定义模块内部操作不会自动拆分，闭包捕获的常量必须在整个流中保持不变。
- STA 通过 `StaThreshold::Mse` 或 `Max` 逐通道拟合阈值。样例只用一条静态记录，实际使用应提供多批代表性样本。`spike_encoder` 控制 LayerNorm、GELU 和注意力，可独立启用线性层、卷积层、分类头。
- `spike_zip` 在指定路径使用带上下界的三值发放，仿射偏置可按步释放。`spike_zip_attention` 可配置 Q/K/V、注意力分数、上下文和输出投影的阈值。具体用例见[离线测试](../tests/snn_conversion_recipes.rs)。
- STA 和 SpikeZIP 用于推理。修改源权重后请重新转换。每条流独立保存状态。新流以 `None` 开始，精确模式可用 `state.detach()` 截断梯度。

## Qwen2 模型与校准

```rust
use xiyiml::{Result, Tensor, random::Rng, snn::conversion::transformer::qwen2::*};

fn main() -> Result<()> {
    let cfg = Qwen2Config {
        vocab_size: 32, hidden_size: 8, intermediate_size: 16, layers: 1,
        heads: 2, kv_heads: 1, rope_theta: 10_000., rms_eps: 1e-6,
        tie_embeddings: true,
    };
    let model = Qwen2::new(cfg, &mut Rng::new(7))?;
    let tokens = Tensor::from_i64(vec![3, 8, 1], [1, 3])?;
    let config = Qwen2CalibrationConfig { time_steps: 8, levels: 4, ..Default::default() };
    let scales = model.calibrate([(&tokens, None)], config)?;
    let output = model.generate(&tokens, None, Qwen2Encoding::SignedIf(&scales), 2)?;
    assert_eq!(output.shape(), [1, 5]);
    Ok(())
}
```

样例用随机权重验证流程。实际模型需自行准备匹配的配置、词表和权重。权重名按 `model.embed_tokens`、`model.layers.N`、`model.norm` 及非共享的 `lm_head` 组织。独立保存校准配置、有效 token 数及 `scales()`，随后用 `calibration_from_scales` 重建。

- `ExactTd` 合并零增量的时间尾部，适合与原网络核对。`SignedIf` 显式执行逐层的离线多步脉冲计算。`QcfsSg` 提供带替代梯度的计数重建。
- 位置由有效 token 的累计数量决定。`logits` 输入当前块的 I64 token 和可选布尔掩码，true 表示有效。缓存只保存各层末帧的 K、V 与有效位置。当权重、模式或校准对象改变时必须清空缓存。调用 `generate` 使用左填充与贪心解码。
- 当前模型采用完整因果注意力、分组查询、标准分半 RoPE、RMSNorm 与 SwiGLU。滑动窗口、MRoPE 和分词器不在该接口范围内。

## 导入本地 Hugging Face 模型

在工程根目录运行 Python。输入可以是调用过 `eval()` 的模型，也可以是含 `config.json` 和 SafeTensors 权重的本地目录。目录支持单文件以及带 `model.safetensors.index.json` 的分片。转换时 Python 将分片汇总为一个文件，请预留内存与磁盘空间，使用独立的输出路径。无需下载模型或执行远程模型代码。

```python
from tools.snn_bridge import export_qwen2, export_hf_classifier

export_qwen2("./my-qwen2", "qwen2.safetensors")
export_hf_classifier("./my-vit", "vision.safetensors")
export_hf_classifier("./my-roberta", "text.safetensors")
```

Rust 端用 `Qwen2::load_hf("qwen2.safetensors")?` 代替上例的随机初始化，之后照常校准。已有完整的单文件标准权重和显式配置时，也可直接调用 `Qwen2::from_hf_file(config, SafeTensorFile::open(path)?)?`。词表共享时只存一份嵌入权重。分类模型的 `logits` 可先核对原始输出，`prepare` 和 `temporal` 用于逐层校准与分块运行。

```rust,no_run
use xiyiml::{Result, Tensor, snn::conversion::transformer::{HfClassifier, StaConfig}};

fn classify(tokens: &Tensor) -> Result<Tensor> {
    let model = HfClassifier::load("text.safetensors")?;
    let (input, blocked) = model.prepare(tokens)?;
    let graph = model.temporal(blocked.as_ref())?
        .calibrate_sta([[input.clone()]], StaConfig::default())?;
    // 单帧示范。多步运行时，各帧应传递增量。
    let (_, state) = graph.run(&[input.unsqueeze(0)?], None)?;
    Ok(state.cumulative_output().clone())
}
```

| 支持模型 | 输入与约束 |
| --- | --- |
| `Qwen2ForCausalLM` | 完整因果注意力、标准 RoPE、SiLU、可共享词嵌入。 |
| `ViTForImageClassification` | 已预处理的 NCHW 张量，固定正方形图像和整除图像的正方形 patch，带 QKV 偏置，GELU。 |
| `RobertaForSequenceClassification` | I64 批量 token，绝对位置、GELU、token type 0。自动按 pad ID 跳过填充位置，不接受全填充样本。传给 `temporal` 的布尔掩码中 true 表示屏蔽，与 Qwen2 的有效位掩码不同。 |

三种入口均要求统一的浮点权重类型。F16、BF16 读入后升为 F32，F32 和 F64 保持原类型。大型可信文件通过 `Qwen2::load_hf_with_limits` 或 `HfClassifier::load_with_limits` 显式调整 `SafeTensorLimits` 中的文件大小、元素数和张量数量等上限。图像预处理、分词和额外任务头由调用端负责。使用 `transformers==4.57.3`、PyTorch 和 safetensors 执行 `python tools/generate_snn_hf.py` 可离线重建随机小模型参考结果，随后执行 `cargo test --test snn_hf`。

## English

Use an evaluation-mode source for conversion. Feed time-major increments, and use an independent state for each stream. The first example checks exact temporal differences against a dense encoder, then calibrates per-channel STA thresholds and runs two chunks. Use representative static batches for calibration. The graph extracts native encoder and decoder blocks, nested sequential containers and explicit branches. Register custom pure operations with `apply`. STA and SpikeZIP are inference paths.

The second example exercises a small randomly initialized Qwen2 decoder. Configure dimensions and load matching weights before real calibration. Supply I64 tokens and an optional boolean keep mask for the current chunk. Use `ExactTd` for reference, `SignedIf` for layerwise multi-step spiking inference and `QcfsSg` for differentiable reconstruction. Cache entries depend on the source weights, calibration and mode. Greedy generation expects left padding. Use `export_qwen2` or `export_hf_classifier` from `tools/snn_bridge.py` to bundle a local model, including indexed SafeTensors shards. Load with `Qwen2::load_hf` or `HfClassifier::load`. The classifier bridge supports standard ViT image and RoBERTa sequence classification with a GELU encoder. Tokenization and image preprocessing remain external.
