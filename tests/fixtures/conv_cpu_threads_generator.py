"""Generate exact F64 witnesses for public threaded convolution paths."""
from pathlib import Path

import torch
from torch.nn.functional import conv2d


def values(shape, modulus):
    count = shape.numel()
    return ((torch.arange(count, dtype=torch.float64) % modulus - modulus // 2)
            .reshape(shape) / 16).requires_grad_()


torch.set_num_threads(1)
lines = [f"# PyTorch {torch.__version__}; CPU F64; sum, squared norm, weighted sum"]
for groups, kernel, stride, dilation in [(1, (3, 3), (1, 1), (1, 1)),
                                        (2, (2, 3), (1, 2), (2, 2))]:
    x = values(torch.Size([2, 16, 23, 29]), 19).transpose(2, 3).detach().requires_grad_()
    w = values(torch.Size([24, 16 // groups, *kernel]), 13)
    b = values(torch.Size([24]), 11)
    out = conv2d(x, w, b, stride, (1, 1), dilation, groups)
    grads = torch.autograd.grad(out, (x, w, b), values(out.shape, 7))
    for tensor in (out, *grads):
        a = tensor.detach().reshape(-1)
        p = torch.arange(a.numel()) % 11
        lines.append(" ".join(str(v.item()) for v in (a.sum(), a.square().sum(), (a * p).sum())))

Path(__file__).with_name("conv_cpu_threads.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
