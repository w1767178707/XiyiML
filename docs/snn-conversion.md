# Transformer 脉冲转换与生成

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
- 当前模型采用完整因果注意力、分组查询、标准分半 RoPE、RMSNorm 与 SwiGLU。滑动窗口、MRoPE、分词器及分片权重自动装配不在该接口范围内。

## English

Use an evaluation-mode source for conversion. Feed time-major increments, and use an independent state for each stream. The first example checks exact temporal differences against a dense encoder, then calibrates per-channel STA thresholds and runs two chunks. Use representative static batches for calibration. The graph extracts native encoder and decoder blocks, nested sequential containers and explicit branches. Register custom pure operations with `apply`. STA and SpikeZIP are inference paths.

The second example exercises a small randomly initialized Qwen2 decoder. Configure dimensions and load matching weights before real calibration. Supply I64 tokens and an optional boolean keep mask for the current chunk. Use `ExactTd` for reference, `SignedIf` for layerwise multi-step spiking inference and `QcfsSg` for differentiable reconstruction. Cache entries depend on the source weights, calibration and mode. Greedy generation expects left padding. Tokenization and sharded weight assembly remain external.
