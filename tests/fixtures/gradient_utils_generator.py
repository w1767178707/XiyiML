"""Regenerate CPU gradient norm/clipping fixtures using native PyTorch operations."""
from pathlib import Path
import torch

utils = torch.nn.utils
rows = [f"# PyTorch {torch.__version__} CPU; input norms and gradient transforms"]


def record(key, values):
    rows.append(key + "|" + ",".join(format(v, ".17g") for v in values))


for dtype in [torch.float64, torch.float32]:
    name = str(dtype).split(".")[-1]
    base = [torch.tensor(v, dtype=dtype) for v in [[1.5, -2.75], [0.25, -0.875, 3.125]]]
    for label, p in [("zero", 0), ("one", 1), ("two", 2), ("fraction", 0.5),
                     ("negative", -2), ("max", float("inf")), ("min", float("-inf"))]:
        params = [torch.nn.Parameter(torch.zeros_like(v)) for v in base]
        for par, v in zip(params, base):
            par.grad = v.clone()
        norm = utils.get_total_norm(base, p, error_if_nonfinite=True)
        previous = utils.clip_grad_norm_(params, max_norm=0.125, norm_type=p, error_if_nonfinite=True)
        assert norm == previous
        record(f"{name}.{label}", [norm.item()] + torch.cat([t.grad for t in params]).tolist())
    utils.clip_grads_with_norm_(params, max_norm=0.25, total_norm=torch.tensor(1.5, dtype=dtype))
    record(name + ".prescaled", torch.cat([t.grad for t in params]).tolist())
    utils.clip_grad_value_(params, clip_value=0.015625)
    record(name + ".value", torch.cat([t.grad for t in params]).tolist())

Path(__file__).with_name("gradient_utils_cpu.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
