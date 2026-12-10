"""Generate strict/partial, tied and ensemble reference values with PyTorch CPU."""
from pathlib import Path

import torch
from torch import nn
from torch.func import functional_call, stack_module_state, vmap

torch.set_num_threads(1)
lines = [f"# Generated with torch {torch.__version__} on CPU"]


def emit(name, value):
    flat = value.detach().reshape(-1).tolist()
    lines.append(name + "|" + ",".join(format(x, ".17g") for x in flat))


def values(shape, dtype, offset):
    count = torch.Size(shape).numel()
    return torch.linspace(-0.6, 0.7, count, dtype=dtype).reshape(shape) + offset


def check(prefix, y, inputs):
    emit(prefix + ".out", y)
    grads = torch.autograd.grad(y.square().sum(), inputs, create_graph=True)
    product = 0
    for i, g in enumerate(grads):
        emit(prefix + f".g{i}", g)
        product += g.sum() * ((i + 1) * 0.125)
    for i, h in enumerate(torch.autograd.grad(product, inputs)):
        emit(prefix + f".h{i}", h)


class ResidualSwiGLU(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.gate = nn.Linear(2, 3, bias=False, dtype=dtype)
        self.value = nn.Linear(2, 3, bias=False, dtype=dtype)
        self.value.weight = self.gate.weight
        self.output = nn.Linear(3, 2, bias=False, dtype=dtype)

    def forward(self, x):
        return x + self.output(nn.functional.silu(self.gate(x)) * self.value(x))


for tag, dtype in [("f64", torch.float64), ("f32", torch.float32)]:
    tied = ResidualSwiGLU(dtype)
    with torch.no_grad():
        tied.output.weight.copy_(values((2, 3), dtype, -0.2))
    x = values((2, 2), dtype, -0.1).requires_grad_()
    base = values((2, 3), dtype, 0.3).requires_grad_()
    for key, value in [("x", x), ("base", base), ("output", tied.output.weight)]:
        emit(f"{tag}.tied.{key}", value)
    y = functional_call(tied, {"value.weight": base.T * 0.75}, x)
    check(f"{tag}.tied", y, [x, base, tied.output.weight])

    def network():
        return nn.Sequential(nn.Linear(2, 3, dtype=dtype), nn.Tanh(), nn.Linear(3, 2, dtype=dtype))

    ensemble = [network() for _ in range(3)]
    with torch.no_grad():
        for i, model in enumerate(ensemble):
            for j, (key, p) in enumerate(model.named_parameters()):
                p.copy_(values(p.shape, dtype, i * 0.13 + j * 0.21))
                emit(f"{tag}.m{i}.{key}", p)
    params, buffers = stack_module_state(ensemble)

    def member(p):
        return functional_call(ensemble[0], (p, buffers), x, strict=True)

    y = vmap(member)(params)
    check(f"{tag}.ensemble", y, [x] + [params[k] for k in sorted(params)])

path = Path(__file__).resolve().parents[1] / "tests/fixtures/functional_state_cpu.txt"
path.write_text("\n".join(lines) + "\n", encoding="utf8")
