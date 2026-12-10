"""CPU special-function oracle; runtime/tests need no Python dependency."""
from pathlib import Path
import torch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
rows = [f"# PyTorch {torch.__version__}; CPU float64; one thread"]

def emit(name, x):
    rows.append(name + "=" + ",".join(f"{v:.17g}" for v in x.detach().flatten().tolist()))

def case(name, inputs, op):
    out = op(*inputs)
    emit(name + ".value", out)
    loss = out.tanh().square().sum()
    grads = torch.autograd.grad(loss, inputs, create_graph=True)
    dot = sum((g * (torch.arange(g.numel()).reshape(g.shape) * .03 + .2)).sum() for g in grads)
    hs = torch.autograd.grad(dot, inputs, create_graph=True)
    third = torch.autograd.grad(sum(h.sum()*.1 for h in hs), inputs, allow_unused=True)
    for i, (g, h, t) in enumerate(zip(grads, hs, third)):
        emit(name + f".grad{i}", g)
        emit(name + f".hvp{i}", h)
        emit(name + f".third{i}", torch.zeros_like(h) if t is None else t)

def leaf(values, shape=None):
    t = torch.tensor(values)
    return (t if shape is None else t.reshape(shape)).requires_grad_()

base = [-2.3, -.8, -.01, 0., .02, .7, 1.4, 2.8]
def analytic_sinc(x):
    # Native sinc double backward is NaN at zero. Use its analytic removable
    # singularity for the high-order oracle there, native sinc everywhere else.
    t = torch.pi*x
    small = t.abs()<.01
    safe = torch.where(small, torch.ones_like(x),x)
    r = t*t
    polynomial = 1+r*(-1/6+r*(1/120+r*(-1/5040+r*(1/362880-r/39916800))))
    return torch.where(small,polynomial,torch.sinc(safe))

for name in ["erf", "erfc", "ndtr", "log_ndtr", "sinc", "expit", "expm1"]:
    case(name, [leaf(base, [2, 4]).t()], analytic_sinc if name == "sinc" else getattr(torch.special, name))
for name in ["erfinv", "ndtri", "logit", "log1p"]:
    values = [-.9, -.4, 0., .2, .8, .99] if name == "erfinv" else [.01, .1, .2, .6, .9, .99]
    case(name, [leaf(values)], getattr(torch.special, name))
for name, op in [("lgamma", torch.lgamma), ("digamma", torch.digamma)]:
    case(name, [leaf([-3.7, -2.3, -.6, .1, .8, 1.5, 4., 12., 20.])], op)
for n in [0, 1, 2, 3, 7]:
    case(f"polygamma{n}", [leaf([-2.3, -.6, .2, 1.5, 4., 20.])], lambda x: torch.polygamma(n,x))
for name in ["xlogy", "xlog1py"]:
    case(name, [leaf([.2, .8], [2,1]), leaf([.1,.7,2.], [1,3])], getattr(torch.special,name))
case("logit_clamp", [leaf([-.4, .05, .25, .6, .95, 1.4])], lambda x: torch.special.logit(x,eps=.1))

for name in ["erf", "erfc", "ndtr", "log_ndtr"]:
    x = torch.tensor([-100.,-40.,-20.,-10.,-3.,-1.5,-1.,-.00000001,0.,.00000001,1.,1.5,3.,10.,20.,40.,100.,-float('inf'),float('inf'),float('nan')])
    emit(name + ".tail", getattr(torch.special,name)(x))
    if name == "log_ndtr":
        x.requires_grad_()
        out = torch.special.log_ndtr(x)
        emit(name+".tail_grad", torch.autograd.grad(out.sum(),x)[0])
x = torch.tensor([1e-250,1e-50,1e-12,1e-4,.5,1-1e-12,0.,1.,-1.,2.,float('nan')])
emit("ndtri.tail", torch.special.ndtri(x))
x = torch.tensor([-1.,-1.+1e-12,-.9999,-.5,-1e-8,0.,1e-8,.5,.9999,1.-1e-12,1.,2.,float('nan')])
emit("erfinv.tail",torch.special.erfinv(x))
x = torch.tensor([-27.,-20.,-8.,-3.,-1.5,-1.49,-.1,0.,.1,1.49,1.5,3.,8.,20.,27.])
emit("erfc.relative_tail", torch.special.erfc(x))
# Native ndtr loses the negative tail through 1+erf cancellation. Use native
# erfc as an independent, algebraically equivalent tail-stable reference.
emit("ndtr.stable_tail", .5*torch.special.erfc(-x/torch.sqrt(torch.tensor(2.))))
x = torch.tensor([-100.,-40.,-33.,-32.1,-31.9,-20.,-10.,.1,8.],requires_grad=True)
out = torch.special.log_ndtr(x)
g, = torch.autograd.grad(out.sum(),x,create_graph=True)
h, = torch.autograd.grad(g.sum(),x)
emit("log_ndtr.unsaturated_grad",g);emit("log_ndtr.unsaturated_hvp",h)
x = torch.tensor([.01,.2,1.,10.,100.,1e8,1e12,-3.7,-.3,0.,-0.,-1.,float('inf'),-float('inf'),float('nan')])
emit("lgamma.edge",torch.lgamma(x)); emit("digamma.edge",torch.digamma(x))
for n in [1,2,3,7,16,32]:
    emit(f"polygamma{n}.positive",torch.polygamma(n,torch.tensor([.1,.8,1.,4.,32.,100.])))
x = torch.tensor([0.,1.,0.,2.,0.],requires_grad=True)
y = torch.tensor([0.,0.,-1.,-1.,float('nan')],requires_grad=True)
for name in ["xlogy","xlog1py"]:
    out = getattr(torch.special,name)(x,y)
    emit(name+".edge",out)
    for i,g in enumerate(torch.autograd.grad(out.sum(),[x,y])): emit(name+f".edge_grad{i}",g)
Path(__file__).with_name("special_cpu.txt").write_text("\n".join(rows)+"\n")
print(f"Wrote {len(rows)-1} oracle arrays")
