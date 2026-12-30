"""Build CPU references for a shared graph over uneven data-parallel shards."""
from pathlib import Path

import torch

torch.set_num_threads(1)
lines = [f"# PyTorch {torch.__version__} CPU"]
for dtype, suffix in [(torch.float64, "64"), (torch.float32, "32")]:
    x = torch.tensor([[1., -2.], [.5, 3.], [-1., .25], [2.5, 1.], [4., -1.]], dtype=dtype)
    w = torch.tensor([[.75, -.5], [-1., .25]], dtype=dtype)
    b = torch.tensor([.25, -.75], dtype=dtype)
    params = [value.requires_grad_() for value in [x, w, b]]
    y = torch.cat([torch.nn.functional.linear(part, w, b).tanh()
                   for part in x.tensor_split(3)])
    grads = torch.autograd.grad(y.square().sum(), params, create_graph=True)
    dot = sum((g * (i + 1)).sum() for i, g in enumerate(grads))
    hvps = torch.autograd.grad(dot, params)
    for i, t in enumerate([y, *grads, *hvps]):
        data = " ".join(format(v, ".17g") for v in t.detach().flatten().tolist())
        lines.append(f"{suffix}.{i} {data}")

dest = Path(__file__).resolve().parents[1] / "tests/fixtures/parallel_higher_cpu.txt"
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
