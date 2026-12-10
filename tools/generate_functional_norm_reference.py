"""CPU functional state transitions and joint AD from native PyTorch modules."""
from pathlib import Path

import torch
from torch import nn
from torch.func import functional_call

torch.set_num_threads(1)
rows = [f"# native torch {torch.__version__}, CPU, one thread"]


def leaf(shape, shift, dtype):
    i = torch.arange(torch.Size(shape).numel())
    return (((i * 37 + shift) % 103 - 47).to(dtype) / 32).reshape(shape).requires_grad_()


def write(key, tensor):
    rows.append(key + "|" + ",".join(format(v, ".17g") for v in tensor.detach().flatten().tolist()))


def verify(key, output, args):
    write(key + ".out", output)
    objective = (output.square() + output * 0.3125).sum()
    grads = torch.autograd.grad(objective, args, create_graph=True)
    dot = 0
    for i, grad in enumerate(grads):
        write(key + f".g{i}", grad)
        direction = (1 + torch.arange(grad.numel()).reshape(grad.shape) % 7).to(grad.dtype) / 8
        dot = dot + (grad * direction).sum()
    for i, h in enumerate(torch.autograd.grad(dot, args)):
        write(key + f".h{i}", h)


for tag, dtype in (("f32", torch.float32), ("f64", torch.float64)):
    for cls in ("batch", "instance"):
        for dim in (1, 2, 3):
            momentum = None if cls == "batch" and dim == 1 else 0.25
            shape = [2, 2, 3] + [2] * (dim - 1)
            module = getattr(nn, ("Batch" if cls == "batch" else "Instance") + f"Norm{dim}d")(
                2, eps=0.03125, momentum=momentum, affine=True, track_running_stats=True, dtype=dtype
            )
            w, b = leaf([2], 13, dtype), leaf([2], 69, dtype)
            buffers = {"running_mean": torch.tensor([-1.5, 1.75], dtype=dtype),
                       "running_var": torch.tensor([0.375, 2.5], dtype=dtype),
                       "num_batches_tracked": torch.tensor(7, dtype=torch.long)}
            for step in range(3):
                key = f"{cls}{dim}.{tag}.{step}"
                module.train(step < 2)
                x = leaf(shape, 16 + step * 19, dtype)
                state = {name: t.clone() for name, t in buffers.items()}
                state.update(weight=w.square(), bias=b)
                y = functional_call(module, state, x, strict=True)
                verify(key, y, [x, w, b])
                buffers = {name: state[name] for name in buffers}
                for name, t in buffers.items():
                    write(key + "." + name, t)

    for name, module, shape, affine_shape in (
        ("group", nn.GroupNorm(2, 4, eps=0.03125, dtype=dtype), (2,4,3), (4,)),
        ("layer", nn.LayerNorm((2,3), eps=0.03125, dtype=dtype), (2,2,3), (2,3)),
        ("rms", nn.RMSNorm((2,3), eps=0.03125, dtype=dtype), (2,2,3), (2,3)),
    ):
        x, w = leaf(shape, 27, dtype), leaf(affine_shape, 13, dtype)
        args = [x, w]
        state = {"weight": w.square()}
        if name != "rms":
            b = leaf(affine_shape, 69, dtype)
            state["bias"] = b
            args.append(b)
        y = functional_call(module, state, x, strict=True)
        verify(name + "." + tag, y, args)

path = Path(__file__).resolve().parents[1] / "tests/fixtures/functional_norm_cpu.txt"
path.write_text("\n".join(rows) + "\n", encoding="utf-8")
