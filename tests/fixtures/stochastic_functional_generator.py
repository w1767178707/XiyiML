"""Native CPU dropout/RReLU forward, gradient and HVP with matching Bernoulli masks."""
from pathlib import Path
import warnings
import torch
from torch.nn import functional as F


def masks(seed, n):
    modulus = 2**64 - 1
    for _ in range(n):
        seed = (seed + 0x9E3779B97F4A7C15) & modulus
        value = ((seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9) & modulus
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & modulus
        yield (value ^ (value >> 31)) < 2**63


rows = [f"# Native PyTorch {torch.__version__} CPU. One SplitMix seed per matched Bernoulli mask."]
for dtype in (torch.float32, torch.float64):
    for name, shape, draws in (
        ("dropout", (2, 4), 8),
        ("dropout1d", (4, 2), 4),
        ("dropout2d", (2, 2, 2), 4),
        ("dropout3d", (4, 1, 1, 2), 4),
        ("alpha_dropout", (2, 4), 8),
        ("feature_alpha_dropout", (2, 2, 2), 4),
        ("rrelu", (2, 4), 0),
    ):
        x = torch.tensor([-.2, 1.2, -1.1, 0., .55, -.6, 2.75, -3.25],
                         dtype=dtype).reshape(shape).requires_grad_(True)
        torch.manual_seed(3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y = (F.rrelu(x, .2, .2, training=True) if name == "rrelu"
                 else getattr(F, name)(x, .5, training=True))
        mask_grad = torch.autograd.grad(y.sum(), x, retain_graph=True)[0].reshape(-1)
        seed = 0
        if draws:
            keep = (mask_grad[::x.numel() // draws] > 0).tolist()
            seed = next(s for s in range(100000) if list(masks(s, draws)) == keep)
        grad = torch.autograd.grad(y.square().sum(), x, create_graph=True)[0]
        hvp = torch.autograd.grad(grad.sum(), x)[0]
        suffix = "f32" if dtype == torch.float32 else "f64"
        for key, tensor in (("output", y), ("grad", grad), ("hvp", hvp)):
            values = ",".join(format(v, ".17g") for v in tensor.detach().reshape(-1).tolist())
            rows.append(f"{name}.{suffix}.{key}|{seed}|{values}")
Path(__file__).with_name("stochastic_functional_cpu.txt").write_text("\n".join(rows) + "\n", encoding="utf8")
