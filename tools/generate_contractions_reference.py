"""Rebuild dense contraction forward, VJP and mixed curvature fixtures with CPU PyTorch."""
from pathlib import Path
import math
import torch

ROOT = Path(__file__).resolve().parents[1]
cases = {
    "dot": (torch.dot, ((4,), (4,))),
    "mv": (torch.mv, ((3, 4), (4,))),
    "mm": (torch.mm, ((3, 4), (4, 2))),
    "bmm": (torch.bmm, ((2, 3, 4), (2, 4, 2))),
    "inner": (torch.inner, ((2, 3, 4), (3, 4))),
    "outer": (torch.outer, ((3,), (5,))),
    "tensordot": (lambda a,b: torch.tensordot(a, b, dims=([-1, 0], [0, -1])), ((2, 3, 1), (4, 3, 2))),
    "tensordot_dims": (lambda a,b: torch.tensordot(a, b, dims=2), ((2, 3, 4), (3, 4, 2))),
    "addmm": (torch.addmm, ((2,), (3, 4), (4, 2))),
    "addmv": (torch.addmv, ((), (3, 4), (4,))),
    "addr": (torch.addr, ((1, 5), (3,), (5,))),
    "addbmm": (torch.addbmm, ((3, 1), (2, 3, 4), (2, 4, 2))),
    "baddbmm": (torch.baddbmm, ((1, 3, 1), (2, 3, 4), (2, 4, 2))),
}

def sample(shape, dtype, phase):
    # Non-dyadic values make scale/rounding mistakes visible.
    return (torch.arange(math.prod(shape), dtype=dtype).reshape(shape).add(phase).sin() * .71)

def strided(x):
    if x.dim() < 2:
        return x
    return x.transpose(-2, -1).contiguous().transpose(-2, -1)

def write(out, key, x):
    dims = ",".join(map(str, x.shape))
    values = ",".join(format(v, ".17g") for v in x.detach().reshape(-1).tolist())
    out.write(f"{key}|{dims}|{values}\n")

if __name__ == "__main__":
    target = ROOT / "tests/fixtures/contractions_cpu.txt"
    with target.open("w", encoding="utf-8", newline="\n") as out:
        out.write(f"# PyTorch {torch.__version__} CPU\n")
        for dt in (torch.float32, torch.float64):
            for name, (fn, shapes) in cases.items():
                k = f"{name}/{'f32' if dt == torch.float32 else 'f64'}/"
                args = [strided(sample(s,dt, i + .2)).requires_grad_() for i,s in enumerate(shapes)]
                y = fn(*args, beta=-.375, alpha=.81) if len(args) == 3 else fn(*args)
                seed = sample(y.shape,dt,.7)
                grads = torch.autograd.grad(y, args, seed, create_graph=True)
                for i,a in enumerate(args):
                    write(out, k+f"x{i}", a)
                write(out,k+"y",y)
                write(out,k+"seed",seed)
                for i,g in enumerate(grads):
                    write(out,k+f"g{i}",g)
                if name in ("addbmm", "tensordot"):
                    va = [torch.ones_like(a) for a in args]
                    acc = sum((g*v).sum() for g,v in zip(grads,va))
                    for i,h in enumerate(torch.autograd.grad(acc, args, allow_unused=True)):
                        write(out,k+f"h{i}", torch.zeros_like(args[i]) if h is None else h)
