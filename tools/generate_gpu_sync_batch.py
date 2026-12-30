"""CUDA F64 reference for unequal SyncBatchNorm shards, using the concatenated batch."""
from pathlib import Path

import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
torch.set_default_device("cuda")
records = [f"# PyTorch {torch.__version__}, {torch.cuda.get_device_name()}, CUDA F64"]


def save(key, tensor):
    assert tensor.is_cuda and tensor.dtype == torch.float64
    records.append(key + "\t" + ",".join(f"{v:.17g}" for v in tensor.detach().flatten().tolist()))


w = torch.tensor([1.50000000123, -0.500000012], requires_grad=True)
b = torch.tensor([2.000000001, -1.000000002], requires_grad=True)
mean = torch.zeros(2)
var = torch.ones(2)
x = (torch.arange(18).to(torch.float64).cos() + torch.arange(18) * 0.28).reshape(3, 2, 3).requires_grad_()
dy = (torch.arange(18).to(torch.float64) * 0.57).sin().reshape_as(x)
eps = 1.234567891e-5
y = F.batch_norm(x, mean, var, w, b, training=True, momentum=1., eps=eps)
dx, = torch.autograd.grad(y, x, dy, retain_graph=True)
evaluation = F.batch_norm(x, mean, var, w, b, training=False, eps=eps)
for key, value in (("weight", w), ("bias", b), ("mean", mean), ("var", var)):
    save(key, value)
for rank, part in enumerate((slice(0, 1), slice(1, 3))):
    for key, value in (("x", x), ("dy", dy), ("y", y), ("dx", dx), ("eval", evaluation)):
        save(f"{key}_{rank}", value[part])
    dw, db = torch.autograd.grad(y[part], (w, b), dy[part], retain_graph=True)
    save(f"dw_{rank}", dw)
    save(f"db_{rank}", db)

dest = Path(__file__).resolve().parents[1] / "crates/xiyiml-gpu/tests/fixtures/sync_batch64.tsv"
dest.write_text("\n".join(records) + "\n", encoding="utf-8", newline="\n")
print(records[0], len(records) - 1, "tensors")
