"""Regenerate CPU embedding, renormalization and sparse bag reference cases."""
from pathlib import Path

import torch
import torch.nn.functional as F

torch.set_num_threads(1)
output = [f"# PyTorch {torch.__version__} CPU"]
ids = torch.tensor([1, 3, 1, 0, 3, 0], dtype=torch.int32)
offsets = torch.tensor([0, 2, 2, 6], dtype=torch.long)
table = [[-2.0, 0.0], [3.0, -4.0], [9.0, 0.25], [2.5, 1.5]]


def emit(key, tensor):
    flat = tensor.detach().reshape(-1).tolist()
    output.append(key + "|" + ",".join(format(x, ".17g") for x in flat))


for dtype, suffix in [(torch.float64, "64"), (torch.float32, "32")]:
    for i, p in enumerate([2, 1, 0, -2, float("inf"), -float("inf"), 0.5]):
        w = torch.tensor(table, dtype=dtype, requires_grad=True)
        tag = f"lookup{suffix}.{i}"
        y = F.embedding(ids.reshape(2, 3), w, padding_idx=-1, max_norm=1.25,
                        norm_type=p, scale_grad_by_freq=True)
        (grad,) = torch.autograd.grad(y.square().sum(), [w], create_graph=True)
        (hvp,) = torch.autograd.grad(grad.sum(), [w])
        emit(tag + ".w", w)
        emit(tag + ".out", y)
        emit(tag + ".grad", grad)
        emit(tag + ".hvp", hvp)

    for sparse in (True, False):
        for mode in ("sum", "mean"):
            tag = f"bag{suffix}.{int(sparse)}.{mode}"
            w = torch.tensor(table, dtype=dtype, requires_grad=True)
            sample = torch.tensor([2., 0.2, -3., 0.5, 7., 1.], dtype=dtype, requires_grad=True)
            y = F.embedding_bag(ids, w, offsets, mode=mode, sparse=sparse, padding_idx=-1,
                                max_norm=None if sparse else 1.25, norm_type=1,
                                include_last_offset=True,
                                per_sample_weights=sample if mode == "sum" else None)
            emit(tag + ".w", w)
            emit(tag + ".out", y)
            y.square().sum().backward()
            if sparse:
                emit(tag + ".rows", w.grad.coalesce().indices())
                emit(tag + ".grad", w.grad.to_dense())
            else:
                emit(tag + ".grad", w.grad)
            if mode == "sum":
                emit(tag + ".sample", sample.grad)

path = Path(__file__).resolve().parents[1] / "tests/fixtures/embedding_cpu.txt"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text("\n".join(output) + "\n", encoding="utf-8", newline="\n")
