"""Regenerate the grouped_mm forward/backward reference on a PyTorch CPU build."""
import math
from pathlib import Path
import torch
from torch.nn.functional import grouped_mm


def main():
    cases = [
        ((4, 4), (3, 4, 4)),
        ((3, 4, 4), (4, 4)),
        ((4, 4), (4, 4)),
        ((3, 4, 4), (3, 4, 4)),
    ]
    lines = [f"# PyTorch {torch.__version__}, fp32, gradient seed = 1"]
    for left, right in cases:
        a, b = [torch.arange(math.prod(shape), dtype=torch.float32)
                .reshape(shape).requires_grad_() for shape in (left, right)]
        ends = torch.tensor([1, 1, 4], dtype=torch.int32)
        out = grouped_mm(a, b, offs=None if a.dim() == b.dim() == 3 else ends)
        da, db = torch.autograd.grad(out, [a, b], torch.ones_like(out).contiguous())
        for tensor in (out, da, db):
            lines.append(" ".join(str(int(v)) for v in tensor.flatten().tolist()))
    Path(__file__).with_name("grouped_mm_cpu.txt").write_text("\n".join(lines)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
