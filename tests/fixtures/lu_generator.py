"""Independent PyTorch CPU oracle for packed LU, unpacking and reusable solves."""
from pathlib import Path
import torch

torch.set_num_threads(1)
rows = [f"# PyTorch {torch.__version__}; CPU one thread; fixed well-separated pivots"]

def emit(name, value):
    rows.append(name + "|" + ",".join(format(x, ".17g") for x in value.detach().flatten().tolist()))

def parameter(shape, shift=0., dtype=torch.float64):
    size = 1
    for n in shape:
        size *= n
    values = [((i * 37 + 3) * (i * 73 + 11) % 883) * 0.003 - 0.9 + shift for i in range(size)]
    return torch.tensor(values, dtype=dtype).reshape(shape).requires_grad_()

def check(name, output, inputs):
    emit(name + ".out", output)
    objective = output.square().sum()
    gradients = torch.autograd.grad(objective, inputs, create_graph=True)
    directional = 0.
    for i, g in enumerate(gradients):
        emit(name + f".g{i}", g)
        v = (torch.arange(g.numel(), dtype=g.dtype).reshape(g.shape) * 0.03 + 0.2)
        directional = directional + (g * v).sum()
    hs = torch.autograd.grad(directional, inputs, allow_unused=True)
    for i, (h, x) in enumerate(zip(hs, inputs)):
        emit(name + f".h{i}", torch.zeros_like(x) if h is None else h)

for shape in [(3, 3), (4, 3), (3, 5), (2, 4, 3)]:
    for dtype, suffix in [(torch.float64, "64"), (torch.float32, "32")]:
        x = parameter(shape, dtype=dtype)
        a = x.transpose(-2, -1)
        name = "factor" + "x".join(map(str, shape)) + suffix
        packed, pivots = torch.linalg.lu_factor(a)
        emit(name + ".pivots", pivots)
        check(name, packed, [x])
        p, l, u = torch.lu_unpack(packed, pivots)
        emit(name + ".p", p)
        emit(name + ".l", l)
        emit(name + ".u", u)

for left in [True, False]:
    for adjoint in [False, True]:
        x = parameter((2, 3, 3))
        # A stable matrix with nontrivial pivoting; each batch differs slightly.
        a = x + torch.tensor([[.3, .2, .1], [2., 2.7, -.1], [1.5, -.3, 3.2]], dtype=x.dtype)
        b = parameter((1, 3, 2) if left else (1, 2, 3), 0.2)
        packed, pivots = torch.linalg.lu_factor(a)
        output = torch.linalg.lu_solve(packed, pivots, b, left=left, adjoint=adjoint)
        check(f"solve{int(left)}{int(adjoint)}", output, [x, b])
        # Differentiate packed LU independently, rather than only through A.
        raw = packed.detach().requires_grad_()
        output = torch.linalg.lu_solve(raw, pivots, b, left=left, adjoint=adjoint)
        check(f"packedsolve{int(left)}{int(adjoint)}", output, [raw, b])

x = parameter((2, 3, 3), dtype=torch.float32)
a = x + torch.tensor([[.3, .2, .1], [2., 2.7, -.1], [1.5, -.3, 3.2]], dtype=x.dtype)
b = parameter((4, 1, 2, 3), 0.2, dtype=torch.float32)
packed, pivots = torch.linalg.lu_factor(a)
check("solve32", torch.linalg.lu_solve(packed, pivots, b.transpose(-2, -1), adjoint=True), [x, b])

x = parameter((2, 3, 3))
packed = x + torch.eye(3) * 2
pivots = torch.tensor([[2, 3, 3], [3, 2, 3]], dtype=torch.int32)
p, l, u = torch.lu_unpack(packed, pivots)
check("unpack", l.matmul(u), [x])

singular = torch.tensor([[[1., 2.], [2., 4.]], [[2., 1.], [1., 3.]]], dtype=torch.float64)
result = torch.linalg.lu_factor_ex(singular)
emit("singular.lu", result.LU)
emit("singular.pivots", result.pivots)
emit("singular.info", result.info)

target = Path(__file__).with_name("lu_cpu.txt")
target.write_text("\n".join(rows) + "\n", encoding="utf-8")
print(f"wrote {len(rows)-1} LU arrays to {target}")
