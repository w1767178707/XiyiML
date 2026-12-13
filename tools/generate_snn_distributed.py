"""Exercise SpikingJelly CPU planning formulas without constructing a GPU trainer."""
from pathlib import Path
from types import SimpleNamespace as Config
from unittest.mock import patch

import torch
from spikingjelly.activation_based.distributed.llm import planning


def replace_config(obj, **updates):
    return Config(**(vars(obj) | updates))


def run(dtype, objective, world, budget, ffn, steps):
    transformer = Config(
        num_layers=12, hidden_size=768, ffn_hidden_size=ffn,
        num_attention_heads=12, num_query_groups=4, gated_linear_unit=True,
        normalization="RMSNorm", fp16=dtype == torch.float16,
        bf16=dtype == torch.bfloat16, fp8=None,
        params_dtype=dtype, pipeline_dtype=None,
    )
    model = Config(
        transformer=transformer, vocab_size=8192, time_steps=steps,
        max_sequence_length=1024, position_embedding_type="learned_absolute",
        share_embeddings_and_output_weights=False,
    )
    cfg = Config(
        model=model, micro_batch_size=2, global_batch_size=64,
        sequence_length=512, memopt_level=0,
    )
    # Only the config container differs. Selection, topology and cost use SJ.
    with patch.object(planning, "replace", replace_config):
        result = planning.plan_training(
            cfg, objective=objective, world_size=world, device_memory_bytes=budget,
        )
    t = result.model.transformer
    tp, pp, cp = t.tensor_model_parallel_size, t.pipeline_model_parallel_size, t.context_parallel_size
    dp = world // (tp * pp * cp)
    recompute = bool(t.recompute_granularity)
    p = planning._parameter_memory_bytes(cfg, planning._analyze_model(cfg), tp, pp, dp * cp)
    a = planning._activation_memory_bytes(cfg, tp, pp, cp, recompute)
    return (str(dtype), objective, world, budget, ffn, steps, tp, pp, cp, dp,
            int(recompute), result.memopt_level, p, a)


rows = []
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    for objective in ("memory", "throughput"):
        for world, budget in [(8, 2**36), (12, 2**31), (4, 2**32), (1, 2**36)]:
            rows.append(run(dtype, objective, world, budget, 3072, 4))
rows.append(run(torch.float32, "memory", 1, 32_000_000_000, 1024, 40))
(Path(__file__).resolve().parents[1] / "tests/fixtures/snn_distributed.tsv").write_text(
    "".join("\t".join(map(str, row)) + "\n" for row in rows), encoding="utf8"
)
