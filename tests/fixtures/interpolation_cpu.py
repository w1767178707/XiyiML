"""Regenerate interpolation_cpu.tsv with a CPU build of PyTorch 2.16."""
import math
from pathlib import Path

import torch
from torch.nn.functional import interpolate


def numbers(xs):
    return ",".join(map(str, xs)) if xs is not None else "-"


def case(mode, shape, *, size=None, scale=None, align=None, recompute=False, aa=False):
    def resize(t):
        return interpolate(
            t, size=size, scale_factor=scale, mode=mode, align_corners=align,
            recompute_scale_factor=recompute, antialias=aa,
        )

    n = math.prod(shape)
    x = torch.sin(torch.arange(n, dtype=torch.float64) * 0.37).view(1, 1, *shape).requires_grad_()
    y = resize(x)
    dy = torch.cos(torch.arange(y.numel(), dtype=torch.float64) * 0.71).view_as(y)
    if mode == "inter-area":
        # PyTorch 2.16 has no backward for inter-area. Transpose the linear
        # operator measured by evaluating its forward on basis vectors.
        basis = torch.eye(n, dtype=torch.float64).view(n, 1, *shape)
        dx = resize(basis).flatten(1) @ dy.flatten()
    else:
        dx, = torch.autograd.grad(y, x, dy)
    return "\t".join([
        mode, numbers(shape), numbers(size), numbers(scale),
        str(align), str(recompute), str(aa), numbers(y.shape[2:]),
        numbers(y.flatten().tolist()), numbers(dx.flatten().tolist()),
    ])


def cases():
    for mode in ("nearest", "nearest-exact", "linear"):
        for recompute in (False, True):
            yield case(mode, (7,), scale=(1.63,), recompute=recompute)
    yield case("linear", (5,), scale=(1.11,))
    yield case("nearest", (5,), scale=(1.11,))
    yield case("nearest", (5,), scale=(2.1,))
    yield case("nearest", (3, 5), scale=(1.11, 2.1))
    yield case("nearest", (14,), size=(46,))
    yield case("nearest-exact", (2,), size=(41,))
    yield case("trilinear", (2, 3, 4), scale=(2.2, .75, 1.45))
    yield case("area", (4, 5), scale=(.75, .65))
    for mode in ("bilinear", "bicubic"):
        yield case(mode, (4, 5), scale=(1.11, 1.11), aa=True)
        for aa in (False, True):
            for align in (False, True):
                yield case(mode, (3, 5), scale=(1.6, .72), align=align, aa=aa)
    for mode in ("lanczos", "inter-area"):
        aa = mode == "lanczos"
        for size in ((2, 3), (5, 7), (1, 8), (3, 1)):
            yield case(mode, (3, 5), size=size, aa=aa)
        for scale in ((1.11, .63), (.8, .73), (.6, 1.4), (1.35, 1.24)):
            yield case(mode, (4, 5), scale=scale, aa=aa)
        yield case(mode, (4, 5), scale=(1.6, .72), aa=aa, recompute=True)


if __name__ == "__main__":
    Path(__file__).with_suffix(".tsv").write_text("\n".join(cases()) + "\n", encoding="utf8", newline="\n")
