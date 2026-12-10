"""Development-only PyTorch CPU oracle for safe Rust shape conveniences."""
from pathlib import Path
import torch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
records = [f"# PyTorch {torch.__version__}; CPU; threads=1; mathematical VJP and HVP"]


def save(name, value):
    records.append(name + "|" + ",".join(format(float(v), ".17g") for v in value.detach().reshape(-1)))


def tensor(shape, shift=0, dtype=torch.float64):
    n = 1
    for d in shape:
        n *= d
    return ((torch.arange(n, dtype=torch.float64) % 7) * .17 - .4 + shift).to(dtype).reshape(shape).requires_grad_()


def check(name, output, inputs):
    save(name + ".shape", torch.tensor(output.shape))
    save(name + ".out", output)
    weights = (torch.arange(output.numel(), dtype=output.dtype) * .013 + .5).reshape(output.shape)
    gradients = torch.autograd.grad((output.square() * weights).sum(), inputs, create_graph=True)
    directional = 0
    for i, gradient in enumerate(gradients):
        save(name + f".g{i}", gradient)
        direction = (torch.arange(gradient.numel(), dtype=gradient.dtype) * .03 + .2).reshape(gradient.shape)
        directional = directional + (gradient * direction).sum()
    products = torch.autograd.grad(directional, inputs, allow_unused=True)
    for i, (p, x) in enumerate(zip(products, inputs)):
        save(name + f".h{i}", torch.zeros_like(x) if p is None else p)


for dtype in (torch.float64, torch.float32):
    suffix = "64" if dtype == torch.float64 else "32"
    x = tensor((2, 3, 4), dtype=dtype)
    check("movedim" + suffix, torch.movedim(x.transpose(0, 2), [-1, 0], [0, -1]), [x])
    x = tensor((2, 12), dtype=dtype)
    check("unflatten" + suffix, x.T.unflatten(0, (3, -1)), [x])
    x = tensor((2, 3), dtype=dtype)
    check("ravel" + suffix, x.T.ravel(), [x])
    for k in range(-5, 6):
        x = tensor((2, 3, 4), dtype=dtype)
        check(f"rot90{suffix}.{k}", torch.rot90(x.transpose(0, 1), k, [-1, 0]), [x])
    x = tensor((2, 3, 2), dtype=dtype)
    check("repeats" + suffix, x.transpose(0, 2).repeat_interleave(torch.tensor([2, 0, 3]), 1), [x])
    x = tensor((2, 3), dtype=dtype)
    check("repeat_flat" + suffix, x.T.repeat_interleave(torch.tensor(2)), [x])
    x = tensor((2, 3), dtype=dtype)
    check("repeat_broadcast" + suffix, x.repeat_interleave(torch.tensor([2]), -1), [x])
    x = tensor((2, 7), dtype=dtype)
    parts = torch.tensor_split(x.T, 3, dim=0)
    check("sections" + suffix, torch.cat([p.ravel() for p in reversed(parts)]), [x])
    x = tensor((2, 6), dtype=dtype)
    parts = torch.tensor_split(x.T, [4, 2, -1, 20, -30], dim=0)
    check("cuts" + suffix, torch.cat([p.ravel() for p in parts]), [x])
    x, y, z = tensor((3, 2), dtype=dtype), tensor((2,), .1, dtype), tensor((2,), .25, dtype)
    check("cartesian" + suffix, torch.cartesian_prod(x[:, 0], y, z), [x, y, z])
    x, y, z = tensor((1, 3), dtype=dtype), tensor((2, 1), .1, dtype), tensor((), .25, dtype)
    check("broadcast" + suffix, torch.stack(torch.broadcast_tensors(x, y, z)), [x, y, z])

Path(__file__).with_name("tensor_shape_utils_cpu.txt").write_text("\n".join(records) + "\n", encoding="utf-8")
print(f"wrote {len(records) - 1} arrays")
