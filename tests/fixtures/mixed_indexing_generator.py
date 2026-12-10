"""Native PyTorch CPU indexing, first derivatives and mixed HVP fixtures."""
from pathlib import Path
import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
rows = [f"# PyTorch {torch.__version__}; mixed indexing; CPU float64; threads=1"]


def emit(name, tensor):
    rows.append(name + "|" + ",".join(format(v, ".17g") for v in tensor.detach().reshape(-1).tolist()))


def tensor(shape, shift=0.0):
    n = 1
    for d in shape:
        n *= d
    return torch.tensor([(i % 13) * 0.13 - 0.6 + shift for i in range(n)]).reshape(shape).requires_grad_()


def check(name, out, inputs):
    emit(name + ".shape", torch.tensor(out.shape))
    emit(name + ".out", out)
    objective = out.square().sum()
    gs = torch.autograd.grad(objective, inputs, create_graph=True, allow_unused=True)
    directional = torch.zeros(())
    for i, (x, g) in enumerate(zip(inputs, gs)):
        g = torch.zeros_like(x) if g is None else g
        emit(f"{name}.g{i}", g)
        direction = torch.arange(g.numel()).reshape(g.shape) * 0.03 + 0.2
        directional = directional + (g * direction).sum()
    hs = torch.autograd.grad(directional, inputs, allow_unused=True) if directional.requires_grad else (None,) * len(inputs)
    for i, (x, h) in enumerate(zip(inputs, hs)):
        emit(f"{name}.h{i}", torch.zeros_like(x) if h is None else h)


get_cases = [
    ([2, 3, 4, 5], (torch.tensor([0, 1]), slice(None), torch.tensor([3, 1]), slice(1, 5, 2))),
    ([3, 4, 5, 2], (slice(None), torch.tensor([[0], [2]]), torch.tensor([[1, 3, 4]]), slice(None))),
    ([3, 4, 5, 2], (slice(None), torch.tensor([0, 2]), 1, torch.tensor([1, 0]))),
    ([2, 3, 4], (torch.tensor([[True, False, True], [False, True, False]]), torch.tensor([3, 0, 1]))),
    ([2, 3, 4], (None, Ellipsis, torch.tensor([3, 1]))),
    ([2, 3, 4], (slice(None), True, torch.tensor([0, 2]))),
    ([2, 3, 4], (False,)),
    ([2, 3, 4], (torch.tensor(False), torch.tensor([1]))),
    ([2, 3, 4], (slice(None), torch.tensor(1), Ellipsis)),
    ([3, 4, 5], (slice(None), torch.tensor([0, 2]), None, torch.tensor([3, 1]))),
    ([2, 5, 4], (Ellipsis, slice(-4, None, 2), -1)),
]
for i, (shape, index) in enumerate(get_cases):
    x = tensor(shape)
    check(f"get{i}", x[index], [x])

put_cases = [
    ([3, 4, 5], (slice(None), torch.tensor([1, 3]), torch.tensor([4, 0])), [2], False),
    ([3, 4], (torch.tensor([[True, False, False, True], [False, True, False, False], [False, False, True, False]]),), [], False),
    ([2, 3, 4], (torch.tensor([[0], [0]]), torch.tensor([[1, 1, 2]])), [2, 3, 4], True),
    ([3, 4], (None, -1, slice(0, 4, 2)), [2], False),
    ([2, 3], (False,), [], False),
]
for i, (shape, index, value_shape, accumulate) in enumerate(put_cases):
    x, v = tensor(shape), tensor(value_shape, 0.21)
    if accumulate:
        out = x.index_put(index, v, accumulate=True)
    else:
        out = x.clone()
        out[index] = v
    check(f"put{i}", out, [x, v])

x, v = tensor([1, 3]), tensor([2, 2], 0.21)
check("masked", x.masked_scatter(torch.tensor([[True], [False]]), v), [x, v])
x = tensor([2, 3, 4]).transpose(0, 2)
check("take", torch.take(x, torch.tensor([[0, -1], [7, 0]])), [x])
x = tensor([2, 1, 4])
check("along", torch.take_along_dim(x, torch.tensor([[[0, 3], [2, 1], [1, 1]]]), 2), [x])
Path(__file__).with_name("mixed_indexing_cpu.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
print(f"wrote {len(rows)-1} arrays")
