"""Regenerate CPU functional NN fixtures; Python/PyTorch is development-only."""
from pathlib import Path
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
lines = [f"# PyTorch {torch.__version__}; CPU; one thread", "# out, squared-loss gradients and common-direction HVP"]


def param(shape, shift, dtype):
    count = 1
    for size in shape:
        count *= size
    values = [((i * 37 + 3) * (i * 73 + 11) % 883) * 0.003 - 0.9 + shift for i in range(count)]
    return torch.tensor(values, dtype=dtype).reshape(shape).requires_grad_()


def emit(name, value):
    lines.append(name + "|" + ",".join(format(x, ".17g") for x in value.detach().double().reshape(-1).tolist()))


def check(name, output, inputs):
    emit(name + ".out", output)
    grads = torch.autograd.grad(output.square().sum(), inputs, create_graph=True)
    dot = 0
    for i, grad in enumerate(grads):
        emit(f"{name}.g{i}", grad)
        v = torch.arange(grad.numel(), dtype=grad.dtype).reshape(grad.shape) * 0.03 + 0.2
        dot = dot + (grad * v).sum()
    hs = torch.autograd.grad(dot, inputs)
    for i, h in enumerate(hs):
        emit(f"{name}.h{i}", h)


for dtype, suffix in [(torch.float64, "64"), (torch.float32, "32")]:
    for dim in [1, 2, 3]:
        for transposed in [False, True]:
            x = param([1, 2] + [4] * dim, 0.1, dtype)
            w = param(([2, 2] if transposed else [4, 1]) + [2] * dim, -0.2, dtype)
            b = param([4], 0.3, dtype)
            stride = [2] + [1] * (dim - 1)
            dilation = [2] if dim == 1 else [1] * dim
            options = dict(stride=stride, padding=[1] * dim, dilation=dilation, groups=2)
            if transposed:
                options["output_padding"] = [1] + [0] * (dim - 1)
            f = getattr(F, ("conv_transpose" if transposed else "conv") + str(dim) + "d")
            check(f"{'trans' if transposed else 'conv'}{dim}{suffix}", f(x, w, b, **options), [x, w, b])
    for kind in ["layer", "group", "rms"]:
        x = param([2, 4, 3] if kind == "group" else [2, 2, 3], 0.1, dtype)
        w = param([4] if kind == "group" else [2, 3], 1.2, dtype)
        b = param(w.shape, 0.3, dtype)
        if kind == "layer":
            y = F.layer_norm(x, [2, 3], w, b, 1e-4)
        elif kind == "group":
            y = F.group_norm(x, 2, w, b, 1e-4)
        else:
            y = F.rms_norm(x, [2, 3], w, 1e-4)
        check(kind + suffix, y, [x, w] if kind == "rms" else [x, w, b])
    for padding, freq in [(False, False), (True, False), (False, True), (True, True)]:
        w = param([5, 3], 0.3, dtype)
        ids = torch.tensor([[1, 0, 1], [4, 3, 4]])
        y = F.embedding(ids, w, padding_idx=-1 if padding else None, scale_grad_by_freq=freq)
        check(f"emb{int(padding)}{int(freq)}{suffix}", y, [w])

for dtype, suffix in [(torch.float16, "16"), (torch.bfloat16, "bf")]:
    x = param([2, 2, 3], 0.1, dtype)
    w = param([2, 3], 1.2, torch.float32)
    b = param([2, 3], 0.3, torch.float32)
    emit("layer" + suffix + ".out", F.layer_norm(x, [2, 3], w, b, 1e-4))
    emit("rms" + suffix + ".out", F.rms_norm(x, [2, 3], None, None))

path = Path(__file__).resolve().parents[1] / "tests/fixtures/functional_nn_cpu.txt"
path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {len(lines) - 2} arrays to {path}")
