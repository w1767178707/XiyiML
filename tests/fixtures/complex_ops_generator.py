from pathlib import Path
import torch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
rows = [f"# PyTorch {torch.__version__}, CPU float64, real/imaginary final axis"]


def write(key, value):
    rows.append(key + "=" + ",".join(format(v, ".17g") for v in value.detach().flatten().tolist()))


def emit(name, shapes, fn, polar=False):
    inputs = []
    for j, shape in enumerate(shapes):
        n = torch.Size(shape).numel()
        v = (torch.arange(n) % 19 - 7 + j * 3) / 8
        if polar:
            v = torch.tensor([0., 1.5] if j == 0 else [-1., .5, 2.5])
        inputs.append(v.reshape(shape).requires_grad_())
    args = inputs if polar else list(map(torch.view_as_complex, inputs))
    y = fn(*args)
    if y.is_complex():
        y = torch.view_as_real(y.resolve_conj())
    write(name + ".out", y)
    weight = (torch.arange(y.numel()).reshape(y.shape) % 7 + 1) / 8
    loss = ((y.square() + y) * weight).sum()
    grads = torch.autograd.grad(loss, inputs, create_graph=True)
    seeds = [(torch.arange(x.numel()).reshape(x.shape) % 11 - 3) / 8 for x in inputs]
    hessian = torch.autograd.grad(sum((g * s).sum() for g, s in zip(grads, seeds)), inputs)
    for i, (g, h) in enumerate(zip(grads, hessian)):
        write(f"{name}.g{i}", g)
        write(f"{name}.h{i}", h)


emit("polar", [(2, 1), (1, 3)], torch.polar, True)
for op in ["angle", "sgn"]:
    emit(op, [(2, 3, 2)], getattr(torch, op))
emit("adjoint", [(2, 2, 3, 2)], torch.adjoint)
for op in ["dot", "vdot"]:
    emit(op, [(3, 2), (3, 2)], getattr(torch, op))
emit("vecdot", [(2, 3, 1, 2), (3, 4, 2)], lambda x, y: torch.linalg.vecdot(x, y, dim=1))
emit("inner", [(2, 3, 2), (4, 3, 2)], torch.inner)
emit("outer", [(2, 2), (4, 2)], torch.outer)
emit("tensordot", [(2, 3, 4, 2), (4, 2, 2)], lambda x, y: torch.tensordot(x, y, dims=([-1, 0], [0, 1])))
for dtype, small, large in [(torch.float64, 1e-200, 1e200), (torch.float32, 1e-25, 1e25)]:
    re = torch.tensor([0., small, large], dtype=dtype)
    z = torch.complex(re, re).requires_grad_()
    for name, out in [("angle", z.angle()), ("sgn", z.sgn().real)]:
        g, = torch.autograd.grad(out.sum(), (z,), create_graph=True)
        write(f"{name}.{dtype}.extreme", torch.view_as_real(g))
    g, = torch.autograd.grad(z.angle().sum(), (z,), create_graph=True)
    h, = torch.autograd.grad(g.imag.sum(), (z,))
    write(f"angle.{dtype}.extreme_h", torch.view_as_real(h))
Path(__file__).with_name("complex_ops_cpu.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
