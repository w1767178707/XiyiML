"""Static native PyTorch CPU adaptive-softmax reference; no runtime dependency."""
from pathlib import Path
import warnings
import torch

torch.set_num_threads(1)
rows = [f"# PyTorch {torch.__version__}; CPU; threads=1; F32/F64",
        "# Native adaptive softmax forward, gradients, joint HVP and routing"]


def emit(name, value):
    rows.append(name + "|" + ",".join(format(v, ".17g") for v in value.detach().flatten().tolist()))


def values(shape, shift, dtype):
    count = 1
    for s in shape:
        count *= s
    return torch.tensor([((i * 37 + 3) * (i * 73 + 11) % 883) * .001 - .45 + shift
                         for i in range(count)], dtype=dtype).reshape(shape)


def initialize(model):
    with torch.no_grad():
        for i, p in enumerate(model.parameters()):
            p.copy_(values(p.shape, i * .03, p.dtype))


for dtype, suffix in [(torch.float64, "64"), (torch.float32, "32")]:
    for bias in [False, True]:
        name = f"all{int(bias)}{suffix}"
        model = torch.nn.AdaptiveLogSoftmaxWithLoss(16, 13, [3, 7], 2.0, bias, dtype=dtype)
        initialize(model)
        x = values((6, 16), .08, dtype).requires_grad_()
        target = torch.tensor([12, 0, 3, 6, 2, 8])
        result = model(x, target)
        emit(name + ".out", result.output)
        emit(name + ".loss", result.loss)
        emit(name + ".full", model.log_prob(x))
        emit(name + ".predict", model.predict(x))
        args = [x] + list(model.parameters())
        objective = result.loss + result.output.square().mean() * .17
        gs = torch.autograd.grad(objective, args, create_graph=True)
        dot = 0
        for i, g in enumerate(gs):
            emit(name + f".g{i}", g)
            direction = torch.arange(g.numel(), dtype=dtype).reshape(g.shape) * .003 + .2
            dot = dot + (g * direction).sum()
        hs = torch.autograd.grad(dot, args)
        for i, h in enumerate(hs):
            emit(name + f".h{i}", h)
        full = model.log_prob(x)
        full_gs = torch.autograd.grad(full.square().mean(), args)
        for i, g in enumerate(full_gs):
            emit(name + f".fullg{i}", g)
        one = model(x[0], target[0])
        emit(name + ".single", one.output)
        emit(name + ".singleloss", one.loss)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    model = torch.nn.AdaptiveLogSoftmaxWithLoss(3, 9, [2, 5], dtype=torch.float64)
initialize(model)
x = values((4, 3), .08, torch.float64).requires_grad_()
target = torch.tensor([0, 2, 5, 8])
result = model(x, target)
emit("zero.out", result.output)
emit("zero.loss", result.loss)
emit("zero.full", model.log_prob(x))
for i, g in enumerate(torch.autograd.grad(result.loss, [x] + list(model.parameters()))):
    emit(f"zero.g{i}", g)

model = torch.nn.AdaptiveLogSoftmaxWithLoss(2, 6, [2, 4], 1.0, dtype=torch.float64)
with torch.no_grad():
    model.head.weight.copy_(torch.tensor([[2., 0.], [-2., 0.], [0., 3.], [0., -3.]]))
    for i in range(2):
        model.tail[i][0].weight.copy_(torch.eye(2))
    model.tail[0][1].weight.copy_(torch.tensor([[2., 0.], [-2., 0.]]))
    model.tail[1][1].weight.copy_(torch.tensor([[0., 2.], [0., -2.]]))
x = torch.tensor([[3., 0.], [-3., 0.], [0., 3.], [0., -3.], [0., 0.], [1., 3.]], dtype=torch.float64)
emit("routing.full", model.log_prob(x))
for name, subset in [("short", x[:2]), ("tail", x[2:4]), ("mixed", x)]:
    emit("routing." + name, model.predict(subset))

path = Path(__file__).resolve().parents[1] / "tests/fixtures/adaptive_softmax_cpu.txt"
path.write_text("\n".join(rows) + "\n", encoding="utf-8")
print(f"{path}: {len(rows) - 2} arrays; PyTorch {torch.__version__}")
