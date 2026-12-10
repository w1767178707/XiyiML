"""Generate eager CPU forward, gradient and joint Hessian-vector references."""
from pathlib import Path

import torch
from torch import nn
from torch.func import functional_call

torch.set_num_threads(1)
rows = ["# PyTorch " + torch.__version__ + " CPU"]


def write(name, value):
    numbers = value.detach().flatten().tolist()
    rows.append(name + "|" + ",".join(format(v, ".17g") for v in numbers))


def derivatives(prefix, out, args):
    write(prefix + ".out", out)
    grad = torch.autograd.grad(out.square().sum(), args, create_graph=True)
    dot = 0
    for i, g in enumerate(grad):
        write(f"{prefix}.g{i}", g)
        direction = (1 + torch.arange(g.numel(), dtype=g.dtype).reshape(g.shape) % 7) / 8
        dot = dot + (g * direction).sum()
    for i, h in enumerate(torch.autograd.grad(dot, args)):
        write(f"{prefix}.h{i}", h)


def leaf(shape, shift, dtype):
    n = torch.Size(shape).numel()
    data = (((torch.arange(n) * 37 + shift) % 103).to(dtype) - 48) / 64
    return data.reshape(shape).requires_grad_()


for tag, dtype in (("f64", torch.float64), ("f32", torch.float32)):
    model = nn.Sequential(nn.Conv2d(1, 2, 3, padding=1), nn.MaxPool2d(2),
                          nn.Conv2d(2, 2, 2, padding="same", padding_mode="circular", bias=False),
                          nn.AvgPool2d(2, 1)).to(dtype=dtype)
    x = leaf((2, 1, 4, 6), 11, dtype)
    params = [leaf(p.shape, 17 + i, dtype) for i, p in enumerate(model.parameters())]
    state = {name: p * (1.25 if i == 0 else 1.0)
             for i, (name, p) in enumerate(zip(dict(model.named_parameters()), params))}
    output = functional_call(model, state, x, strict=True)
    derivatives("cnn." + tag, output, [x] + params)

    a = leaf((2, 3, 5), 9, dtype)
    # Logical CHW is noncontiguous, indices are spatial offsets in that logical layout.
    chw = a.transpose(1, 2)
    maxval, idx = nn.functional.max_pool2d(chw, (3, 2), (2, 1), (1, 1), return_indices=True)
    derivatives("max." + tag, maxval, [a])
    write("max." + tag + ".idx", idx)
    for include in (False, True):
        value = nn.functional.avg_pool2d(chw, (3, 2), (2, 1), (1, 1), count_include_pad=include)
        derivatives(f"avg{int(include)}." + tag, value, [a])

path = Path(__file__).resolve().parents[1] / "tests/fixtures/functional_cnn_cpu.txt"
path.write_text("\n".join(rows) + "\n", encoding="utf-8")
