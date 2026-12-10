"""CPU vector Gaussian reference values and nonuniform mixed HVPs."""
from pathlib import Path
import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
rows = [f"# PyTorch {torch.__version__}; CPU float64; threads=1"]


def emit(name, x):
    rows.append(name + "|" + ",".join(format(v, ".17g") for v in x.detach().reshape(-1).tolist()))


def leaf(shape, shift=0.):
    n = 1
    for d in shape:
        n *= d
    return torch.tensor([(i % 9) * .07 - .2 + shift for i in range(n)]).reshape(shape).requires_grad_()


def check(name, out, inputs):
    emit(name + ".out", out)
    gs = torch.autograd.grad(out.tanh().square().sum(), inputs, create_graph=True, allow_unused=True, retain_graph=True)
    dot = torch.zeros(())
    for i, (x, g) in enumerate(zip(inputs, gs)):
        g = torch.zeros_like(x) if g is None else g
        emit(f"{name}.g{i}", g)
        direction = torch.arange(x.numel()).reshape(x.shape) * .031 + .17
        dot = dot + (g * direction).sum()
    hs = torch.autograd.grad(dot, inputs, allow_unused=True, retain_graph=True) if dot.requires_grad else (None,) * len(inputs)
    for i, (x, h) in enumerate(zip(inputs, hs)):
        emit(f"{name}.h{i}", torch.zeros_like(x) if h is None else h)


for kind in ("covariance", "precision", "scale"):
    loc, raw, x = leaf([2,1,3]), leaf([1,2,3,3]), leaf([4,1,2,3], .6)
    matrix = raw @ raw.mT + torch.eye(3) * 1.4
    if kind == "scale":
        matrix = raw.tril() + torch.eye(3) * 1.4
    key = {"covariance": "covariance_matrix", "precision": "precision_matrix", "scale": "scale_tril"}[kind]
    d = torch.distributions.MultivariateNormal(loc, **{key: matrix})
    check(f"{kind}.density", d.log_prob(x), [loc,raw,x])
    check(f"{kind}.entropy", d.entropy(), [raw])
    for name in ("mean", "variance", "covariance_matrix", "precision_matrix", "scale_tril"):
        emit(f"{kind}.{name}", getattr(d,name))

loc, factor, diagonal, x = leaf([2,1,3]), leaf([1,2,3,2]), leaf([2,1,3], 1.), leaf([4,1,2,3], .6)
p = torch.distributions.LowRankMultivariateNormal(loc, factor, diagonal)
check("lowrank.density", p.log_prob(x), [loc,factor,diagonal,x])
check("lowrank.entropy", p.entropy(), [factor,diagonal])
for name in ("mean", "variance", "covariance_matrix", "precision_matrix", "scale_tril"):
    emit(f"lowrank.{name}", getattr(p,name))
q = torch.distributions.LowRankMultivariateNormal(loc*.3+.2, factor*.7+.05, diagonal*1.2+.1)
pd = torch.distributions.MultivariateNormal(loc, covariance_matrix=p.covariance_matrix)
qd = torch.distributions.MultivariateNormal(q.loc, covariance_matrix=q.covariance_matrix)
for name, a, b in (("ll",p,q),("ld",p,qd),("dl",pd,q),("dd",pd,qd)):
    check("kl."+name, torch.distributions.kl_divergence(a,b), [loc,factor,diagonal])

Path(__file__).with_name("multivariate_cpu.txt").write_text("\n".join(rows)+"\n", encoding="utf-8")
print(f"wrote {len(rows)-1} arrays")
