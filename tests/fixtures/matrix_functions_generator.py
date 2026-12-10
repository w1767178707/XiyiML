"""Development-only PyTorch CPU oracle for differentiable real matrix functions."""
from pathlib import Path
import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
rows = [f"# torch={torch.__version__}; device=cpu; dtype=f64 unless named f32"]

def put(name, tensor):
    rows.append(name + "=" + ",".join(format(v, ".17g") for v in tensor.detach().reshape(-1).tolist()))

def direction(tensor, index):
    return torch.tensor([0.3 * torch.cos(torch.tensor(i * 0.19 + index * 0.23)) for i in range(tensor.numel())]).reshape(tensor.shape)

def check(name, inputs, f, third=False):
    out = f(*inputs)
    put(name + ".output", out)
    objective = out.tanh().square().sum()
    gs = torch.autograd.grad(objective, inputs, create_graph=True)
    for i, g in enumerate(gs): put(name + f".grad.{i}", g)
    dot = sum((g * direction(x, i)).sum() for i, (g, x) in enumerate(zip(gs, inputs)))
    hs = torch.autograd.grad(dot, inputs, create_graph=third)
    for i, h in enumerate(hs): put(name + f".hvp.{i}", h)
    if third:
        dot = sum((h * direction(x, i)).sum() for i, (h, x) in enumerate(zip(hs, inputs)))
        ts = torch.autograd.grad(dot, inputs)
        for i, t in enumerate(ts): put(name + f".third.{i}", t)

base = [[0.3, -0.7, 0.2], [0.6, -0.2, -0.4], [0.1, 0.5, 0.8]]
a = torch.tensor(base, requires_grad=True)
check("exp", [a], torch.linalg.matrix_exp, True)
a = torch.tensor([base, [[-0.5, 0.2, 0.1], [-0.6, 0.9, 0.3], [0.4, -0.2, -0.7]]], requires_grad=True).transpose(-2, -1)
check("exp_batch", [a], torch.linalg.matrix_exp)
for name, a in [
    ("exp_rotation", [[0., -1000.], [1000., 0.]]),
    ("exp_nilpotent", [[0., 10000., 0.], [0., 0., 10000.], [0., 0., 0.]]),
    ("exp_large", [[20., 3.], [0., -20.]]),
    ("exp_tiny", [[1e-10, 1e-8], [-1e-8, -1e-10]]),
]: put(name, torch.linalg.matrix_exp(torch.tensor(a)))
af = torch.tensor(base, dtype=torch.float32, requires_grad=True)
check("exp_f32", [af], torch.linalg.matrix_exp)

for exponent in [-3, 1, 7]:
    a = torch.tensor([[2., -0.2], [0.3, 1.1]], requires_grad=True)
    check("power" + str(exponent), [a], lambda x: torch.linalg.matrix_power(x, exponent), exponent == -3)
batch = torch.tensor([[[2., -0.2], [0.3, 1.1]], [[1.3, 0.5], [-0.1, 0.8]]], requires_grad=True)
check("power_batch", [batch], lambda x: torch.linalg.matrix_power(x, -2))

av = [[[2., 0.2, -0.4], [0.7, 1.5, 0.1], [-0.3, 0.4, 1.8]]]
for upper in [False, True]:
    for left in [False, True]:
        for unit in [False, True]:
            a = torch.tensor(av, requires_grad=True)
            shape = (2, 3, 2) if left else (2, 2, 3)
            b = torch.linspace(-0.6, 0.8, 12).reshape(shape).requires_grad_()
            name = f"tri{int(upper)}{int(left)}{int(unit)}"
            check(name, [a, b], lambda a, b: torch.linalg.solve_triangular(a, b, upper=upper, left=left, unitriangular=unit), name == "tri111")

for upper in [False, True]:
    factor = torch.tensor(av, requires_grad=True)
    b = torch.linspace(-0.6, 0.8, 12).reshape(2, 3, 2).requires_grad_()
    # Native cholesky_solve backward does not mask the ignored triangle; project
    # it explicitly so the oracle differentiates the function actually read.
    check("chol" + str(int(upper)), [factor, b], lambda a, b: torch.cholesky_solve(b, torch.triu(a) if upper else torch.tril(a), upper=upper), upper)

a = torch.linspace(-0.8, 0.6, 4).requires_grad_()
b = torch.linspace(-0.3, 0.9, 12).reshape(4, 3).requires_grad_()
c = torch.linspace(-0.6, 0.8, 6).reshape(3, 2).requires_grad_()
d = torch.tensor([0.4, -0.8], requires_grad=True)
check("multi_vectors", [a, b, c, d], lambda *args: torch.linalg.multi_dot(args), True)
a = torch.linspace(-0.8, 0.6, 8).reshape(2, 4).requires_grad_()
check("multi_matrix", [a, b, c], lambda *args: torch.linalg.multi_dot(args))

Path(__file__).with_name("matrix_functions_cpu.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
print(f"Generated {len(rows)-1} matrix function arrays using {torch.__version__}")
