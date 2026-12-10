"""Independent PyTorch CPU forward/gradient/HVP oracle for sampled calculus."""
from pathlib import Path
import torch

torch.set_num_threads(1)
rows = [f"# PyTorch {torch.__version__}; CPU; one thread; independent native operators"]

def emit(name, x):
    if isinstance(x, torch.Tensor):
        x = x.detach().flatten().tolist()
    rows.append(name + "|" + ",".join(format(v, ".17g") for v in x))

def tensor(shape, shift, dtype):
    n = 1
    for d in shape:
        n *= d
    return torch.tensor([(i % 7) * .17 - .4 + shift for i in range(n)], dtype=dtype).reshape(shape).requires_grad_()

def check(name, out, inputs):
    emit(name + ".shape", list(out.shape))
    emit(name + ".out", out)
    weights = torch.tensor([i * .013 + .5 for i in range(out.numel())], dtype=out.dtype).reshape(out.shape)
    loss = (out.square() * weights).sum()
    grads = torch.autograd.grad(loss, inputs, create_graph=True)
    directional = 0
    for i, g in enumerate(grads):
        emit(name + f".g{i}", g)
        v = torch.tensor([j * .017 + .2 for j in range(g.numel())], dtype=g.dtype).reshape(g.shape)
        directional = directional + (g * v).sum()
    hs = torch.autograd.grad(directional, inputs, allow_unused=True)
    for i, (x, h) in enumerate(zip(inputs, hs)):
        emit(name + f".h{i}", torch.zeros_like(x) if h is None else h)

for dtype, suffix in [(torch.float64, "64"), (torch.float32, "32")]:
    for order in [0, 1, 2, 5]:
        x = tensor([3, 4], 0., dtype)
        check(f"diff{order}.{suffix}", torch.diff(x.T, n=order, dim=-1), [x])
    x = tensor([3, 4], .1, dtype)
    p = tensor([4, 1], -.2, dtype)
    q = tensor([4, 2], .3, dtype)
    check(f"diffpad.{suffix}", torch.diff(x.T, n=2, dim=1, prepend=p, append=q), [x, p, q])
    for order in [1, 2]:
        x = tensor([3, 4], .05, dtype)
        out = torch.stack(torch.gradient(x.T, spacing=(-.6, 1.3), dim=(0, 1), edge_order=order))
        check(f"gradient_scalar{order}.{suffix}", out, [x])
        x = tensor([3, 4], -.15, dtype)
        c0 = torch.tensor([-.8, -.2, .5, 1.7], dtype=dtype, requires_grad=True)
        c1 = torch.tensor([1.2, .3, -.7], dtype=dtype, requires_grad=True)
        out = torch.stack(torch.gradient(x.T, spacing=(c1, c0), dim=(1, 0), edge_order=order))
        check(f"gradient_coords{order}.{suffix}", out, [x, c0, c1])
    for cumulative in [False, True]:
        key = "cumtrap" if cumulative else "trap"
        f = torch.cumulative_trapezoid if cumulative else torch.trapezoid
        x = tensor([3, 4], .1, dtype)
        check(f"{key}_dx.{suffix}", f(x.T, dx=-.7, dim=-1), [x])
        x = tensor([3, 4], .1, dtype)
        coords = torch.tensor([1.2, .3, -.7], dtype=dtype, requires_grad=True)
        check(f"{key}_coords.{suffix}", f(x.T, coords, dim=-1), [x, coords])
        x = tensor([3, 4], .1, dtype)
        coords = torch.tensor([[0., .3, 1.1]], dtype=dtype, requires_grad=True)
        check(f"{key}_broadcast.{suffix}", f(x.T, coords, dim=-1), [x, coords])
        x = tensor([2, 3, 4], .1, dtype)
        coords = tensor([3, 4], .7, dtype)
        check(f"{key}_lower_rank.{suffix}", f(x, coords, dim=1), [x, coords])
        x = tensor([3, 4], .1, dtype)
        coords = torch.tensor([[0., .7]], dtype=dtype, requires_grad=True)
        check(f"{key}_width_broadcast.{suffix}", f(x, coords, dim=-1), [x, coords])

Path(__file__).with_name("tensor_calculus_cpu.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
print(f"wrote {len(rows)-1} arrays")
