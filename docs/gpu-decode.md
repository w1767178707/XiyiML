# 在 GPU 上缓存自回归注意力的 K、V

`GpuKvCache` 用于推理。每层为同一批序列创建一份缓存，模型计算出新词元的 Q、K、V 后调用 `decode`。第一次可以传入整段提示词，后续只传新增的部分。返回值仍在 GPU 上，可以直接交给后续投影或其他算子。

## 形状与分组

| 张量 | 形状 |
| --- | --- |
| 新查询 Q | `[batch, query_heads, tokens, key_width]` |
| 新键 K | `[batch, kv_heads, tokens, key_width]` |
| 新值 V | `[batch, kv_heads, tokens, value_width]` |
| 当前块的注意力输出 | `[batch, query_heads, tokens, value_width]` |

所有输入都使用同一 GPU 上的 F32 张量。查询头数与 KV 头数相同时为多头注意力。查询头数为 KV 头数的整数倍时使用分组查询，每组连续的查询头共用一个 KV 头。将 `kv_heads` 设为 1 可让所有查询头共用一组 K、V。

## 接入自定义模型

这个例子创建一层含 8 个查询头、2 个 KV 头的缓存。提示词有 32 个词元，下一次调用仅追加一个词元。参数数组中的三个张量依次为该层投影得到的 Q、K、V。

```rust
use xiyiml::Result;
use xiyiml_gpu::{Gpu, GpuKvCache, GpuTensor};

fn prefill_and_step(
    gpu: &Gpu,
    prompt: [&GpuTensor; 3],
    next: [&GpuTensor; 3],
) -> Result<(GpuKvCache, GpuTensor)> {
    let mut cache = GpuKvCache::new(gpu, 1, 2, 8192, 64, 64)?;
    // Q [1, 8, 32, 64], K 和 V [1, 2, 32, 64]
    let [q, k, v] = prompt;
    let first = cache.decode(q, k, v)?;
    assert_eq!(first.shape(), [1, 8, 32, 64]);

    // Q [1, 8, 1, 64], K 和 V [1, 2, 1, 64]
    let [q, k, v] = next;
    let output = cache.decode(q, k, v)?;
    assert_eq!(cache.len(), 33);
    Ok((cache, output))
}
```

若模型使用旋转位置编码，在写入前按 `cache.len()` 起始的位置处理新 Q 和 K。已经缓存的键保持原位置。多层推理应将每层的输出依次传入后续层，各层缓存独立推进。

- `decode(q, k, v)` 追加本块 K、V，计算带因果约束的注意力。原长度为 `L` 时，块内第 `i` 个查询可以看到位置 `0..=L+i`。默认缩放为 `1 / sqrt(key_width)`。`decode_scaled(q, k, v, Some(scale))` 可指定有限缩放值。
- `append(k, v)` 只填充前缀，适用于已有该层 K、V 且不需要前缀输出时。相同前缀只写一次。
- `truncate(n)` 保留前 `n` 个词元，用于回退推测解码。它不能增加长度。`clear()` 从新序列开始，保留已分配的空间。这两个方法都只改变有效长度，旧内容不会被物理擦除。

## 容量与边界

构造参数依次为 GPU、批大小、KV 头数、最大长度、键宽度和值宽度。两块持久缓存共占用 `4 × batch × kv_heads × capacity × (key_width + value_width)` 字节，示例中每层为 8 MiB。两块缓冲区分别受 GPU 存储限制。短块解码在需要时还会使用一个预分配的分区工作区。超过容量、张量形状不匹配或设备不同会返回错误，缓存长度保持不变。

缓存按头预分配。追加操作只写新行，分块预填充复用带因果偏移的 [SDPA](../crates/xiyiml-gpu/src/attention.rs)。短块可用[分区解码内核](../crates/xiyiml-gpu/src/decode.wgsl)，它在设备上分段计算注意力，再按各段的最大分数合并归一化结果。两条路径都无需重拼或回传前缀。分区改变了浮点求和顺序，与完整注意力相比可能出现舍入差异。

当前批次共用一个长度，适用于等长的因果自注意力。调用方负责投影、位置编码、输出投影和不同长度请求的分组。缓存没有自动滑窗、额外掩码或反向传播。追加和解码各自提交设备命令，不能嵌入 `Gpu::compute` 等命令捕获闭包。

## 验证

[解码测试](../crates/xiyiml-gpu/tests/decode.rs) 对照 CPU 完整因果注意力和 GPU 全历史 SDPA，覆盖分块预填充、单词元解码、8192 个历史词元、共享 KV 头、超限回退和清空后复用。在具备硬件 Vulkan 计算能力的机器上运行。

```text
cargo test --manifest-path crates/xiyiml-gpu/Cargo.toml --test decode --test attention -- --ignored --test-threads=1
```
