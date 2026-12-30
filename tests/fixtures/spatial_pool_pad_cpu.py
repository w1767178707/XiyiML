"""Regenerate spatial_pool_pad_cpu.tsv with PyTorch 2.16 CPU."""
from pathlib import Path
import math

import torch
from torch import nn
from torch.nn import functional as f


def encode(values):
    return ",".join(map(str, values))


def run(rank):
    suffix = f"{rank}d"
    shape = (1, 1) + (3,) * rank
    x = ((torch.arange(math.prod(shape), dtype=torch.float64) * 7 % 31 - 12) / 8).view(shape)
    x.requires_grad_()

    def check(name, module_y, functional_y, source=x):
        torch.testing.assert_close(module_y, functional_y, rtol=0, atol=0)
        grad = ((torch.arange(module_y.numel(), dtype=x.dtype) * 3 % 11 - 4) / 7).view_as(module_y)
        dx = torch.autograd.grad(module_y, source, grad, retain_graph=True)[0]
        dx_f = torch.autograd.grad(functional_y, source, grad, retain_graph=True)[0]
        torch.testing.assert_close(dx, dx_f, rtol=0, atol=0)
        return "\t".join([name + suffix, encode(module_y.shape), encode(module_y.flatten().tolist()), encode(dx.flatten().tolist())])

    for name, fn, args, kwargs in [
        ("AvgPool", "avg_pool", (2,), {}),
        ("MaxPool", "max_pool", (2,), {}),
        ("LPPool", "lp_pool", (2., 2), {"stride": 2, "ceil_mode": True}),
        ("AdaptiveAvgPool", "adaptive_avg_pool", ((2,) * rank,), {}),
        ("AdaptiveMaxPool", "adaptive_max_pool", ((2,) * rank,), {}),
        ("AvgPoolCeil", "avg_pool", (2,), {"stride": 2, "ceil_mode": True}),
        ("MaxPoolCeil", "max_pool", (2,), {"stride": 2, "ceil_mode": True}),
        ("AvgPoolPad", "avg_pool", (2,), {"stride": 1, "padding": 1, "count_include_pad": False}),
        ("MaxPoolDilated", "max_pool", (2,), {"stride": 1, "padding": 1, "dilation": 2}),
    ]:
        layer = name.removesuffix("Ceil").removesuffix("Pad").removesuffix("Dilated")
        y = getattr(nn, layer + suffix)(*args, **kwargs)(x)
        z = getattr(f, fn + suffix)(x, *args, **kwargs)
        yield check(name, y, z)

    pooled, indices = getattr(nn, "MaxPool" + suffix)(2, ceil_mode=True, return_indices=True)(x)
    pooled = pooled.detach().requires_grad_()
    y = getattr(nn, "MaxUnpool" + suffix)(2)(pooled, indices, output_size=x.shape)
    z = getattr(f, "max_unpool" + suffix)(pooled, indices, 2, output_size=x.shape)
    yield check("MaxUnpool", y, z, pooled)

    padding = (1, -1, 0, 1, -1, 1)[:2 * rank]
    for name, mode, value in [
        ("ReflectionPad", "reflect", None),
        ("ReplicationPad", "replicate", None),
        ("CircularPad", "circular", None),
        ("ConstantPad", "constant", -1.25),
        ("ZeroPad", "constant", 0.0),
    ]:
        args = (padding, value) if name == "ConstantPad" else (padding,)
        yield check(name, getattr(nn, name + suffix)(*args)(x), f.pad(x, padding, mode, value))


def check_edges():
    # These edge expectations are asserted directly in spatial_pool_pad_cpu.rs.
    image = torch.zeros(1, 0, 3, 3)
    for op in (
        lambda: f.max_pool2d(image, 2),
        lambda: f.avg_pool2d(image, 2),
        lambda: f.lp_pool2d(image, 2.0, 2),
        lambda: f.interpolate(image, size=(2, 2), mode="nearest"),
        lambda: f.avg_pool3d(torch.zeros(1, 1, 1, 1, 1), 2, padding=1),
        lambda: f.pad(image, (1,) * 4, "reflect"),
        lambda: f.pad(image, (1,) * 4, "replicate"),
        lambda: f.pad(torch.zeros(1, 1, 3), (-3, 0), "reflect"),
        lambda: f.pad(torch.zeros(1, 1, 3), (-3, 0), "replicate"),
    ):
        try:
            op()
        except RuntimeError:
            continue
        raise AssertionError("Expected a shape error")
    assert f.pad(torch.zeros(1, 1, 3), (-3, 0), "circular").shape == (1, 1, 0)
    for rank in (1, 2, 3):
        pool = getattr(f, f"max_pool{rank}d")
        x = torch.ones((1,) * (rank + 2))
        y, idx = pool(x, 2, stride=1, padding=1, dilation=2, return_indices=True)
        assert y.item() == -math.inf and idx.item() == rank


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_edges()
    rows = [line for d in (1, 2, 3) for line in run(d)]
    Path(__file__).with_suffix(".tsv").write_text("\n".join(rows) + "\n", encoding="utf8", newline="\n")
