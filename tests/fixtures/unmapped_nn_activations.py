"""Regenerate the float64 activation and input-gradient oracle on CPU."""
from pathlib import Path

import torch
from torch.nn import functional as F


def main():
    cases = {
        "relu": F.relu, "relu6": F.relu6, "sigmoid": torch.sigmoid,
        "tanh": torch.tanh, "silu": F.silu, "selu": F.selu, "mish": F.mish,
        "logsigmoid": F.logsigmoid, "hardsigmoid": F.hardsigmoid,
        "hardswish": F.hardswish, "gelu": F.gelu,
        "gelu_tanh": lambda x: F.gelu(x, approximate="tanh"),
    }
    lines = [f"# PyTorch {torch.__version__}, F64 CPU. Function | output | gradient"]
    for name, fn in cases.items():
        x = torch.tensor([-4., -1., 0.5, 7.], dtype=torch.float64, requires_grad=True)
        y = fn(x)
        grad, = torch.autograd.grad(y.sum(), x)
        encode = lambda values: ",".join(map(repr, values.tolist()))
        lines.append(f"{name}|{encode(y)}|{encode(grad)}")
    Path(__file__).with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
