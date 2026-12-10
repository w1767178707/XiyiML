"""Regenerate CPU float64 mixed Hessian-vector fixtures with PyTorch.

Run from the repository root: python tests/fixtures/higher_order_nn_generator.py
The Rust tests do not depend on Python or PyTorch at runtime.
"""
from pathlib import Path
import math
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

torch.set_num_threads(1)


def tensor(shape, offset):
    n = math.prod(shape)
    return torch.tensor(
        [math.sin(i * 0.13 + offset * 0.37) * 0.4 for i in range(n)],
        dtype=torch.float64,
    ).reshape(shape).requires_grad_()


def direction(x, offset):
    return torch.tensor(
        [math.cos(i * 0.19 + offset * 0.23) * 0.3 for i in range(x.numel())],
        dtype=torch.float64,
    ).reshape(x.shape)


rows = [f"# PyTorch {torch.__version__}; CPU float64; exact autograd mixed HVP"]


def emit(name, output, inputs):
    loss = output.tanh().square().sum()
    first = torch.autograd.grad(loss, inputs, create_graph=True)
    weighted = sum((g * direction(x, i)).sum() for i, (x, g) in enumerate(zip(inputs, first)))
    second = torch.autograd.grad(weighted, inputs)
    for label, values in [("output", output), *[(f"hvp.{i}", t) for i, t in enumerate(second)]]:
        rows.append(name + "." + label + "=" + ",".join(f"{v:.17g}" for v in values.detach().flatten().tolist()))


for name, op, xs, ws, bs, opts in [
    ("conv1", F.conv1d, [1, 2, 6], [4, 1, 2], [4], dict(stride=2, padding=1, dilation=2, groups=2)),
    ("conv2", F.conv2d, [1, 2, 3, 4], [2, 1, 2, 2], [2], dict(padding=[0, 1], dilation=[1, 2], groups=2)),
    ("conv3", F.conv3d, [1, 1, 3, 3, 3], [2, 1, 2, 2, 2], [2], {}),
    ("transpose1", F.conv_transpose1d, [1, 2, 3], [2, 2, 2], [4], dict(stride=2, padding=1, output_padding=1, groups=2)),
    ("transpose2", F.conv_transpose2d, [1, 2, 2, 3], [2, 1, 2, 2], [2], dict(stride=2, padding=1, output_padding=1, groups=2)),
    ("transpose3", F.conv_transpose3d, [1, 1, 2, 2, 2], [1, 2, 2, 2, 2], [2], dict(stride=2, output_padding=1)),
]:
    x, w, b = tensor(xs, 0), tensor(ws, 1), tensor(bs, 2)
    emit(name, op(x, w, b, **opts), [x, w, b])

q, k, v = tensor([1, 4, 3, 2], 0), tensor([1, 2, 4, 2], 1), tensor([1, 2, 4, 3], 2)
mask = torch.tensor([[True, False, True, True], [False] * 4, [True, False, True, True]])
causal = torch.arange(4)[None, :] <= torch.arange(3)[:, None] + 1
with sdpa_kernel([SDPBackend.MATH]):
    output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask & causal, scale=0.4, enable_gqa=True)
    emit("attention_masked_gqa", output, [q, k, v])

q, k, v = tensor([1, 2, 3, 2], 0), tensor([1, 2, 4, 2], 1), tensor([1, 2, 4, 3], 2)
mask = tensor([3, 4], 3)
with sdpa_kernel([SDPBackend.MATH]):
    output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    emit("attention_additive_mask", output, [q, k, v, mask])

Path(__file__).with_name("higher_order_nn_cpu.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
print(rows[0], "cases:", 8)
