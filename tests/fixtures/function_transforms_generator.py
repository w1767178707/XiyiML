"""Native torch.func CPU reference; nonuniform directions, explicit parameters."""
from pathlib import Path
import torch
from torch import func
from torch.nn import functional as F

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
rows = [f"# torch={torch.__version__}; CPU; float64; threads=1"]

def emit(name, x):
    rows.append(name + "=" + ",".join(f"{v:.17g}" for v in x.detach().reshape(-1).tolist()))

def leaf(shape, shift=0.):
    n = 1
    for d in shape: n *= d
    return torch.tensor([(i%11)*.13-.4+shift for i in range(n)]).reshape(shape).requires_grad_()

def direction(x,i=0):
    return torch.tensor([.2*torch.cos(torch.tensor(j*.31+i*.27))+.07 for j in range(x.numel())]).reshape(x.shape)

def check(name, values, inputs):
    objective = torch.zeros(())
    for i,y in enumerate(values):
        emit(f"{name}.out{i}", y)
        objective = objective+y.tanh().square().sum()
    gs = torch.autograd.grad(objective, inputs, create_graph=True, allow_unused=True)
    dot = torch.zeros(())
    for i,(x,g) in enumerate(zip(inputs,gs)):
        g = torch.zeros_like(x) if g is None else g
        emit(f"{name}.g{i}",g)
        dot = dot+(g*direction(x,i)).sum()
    hs = torch.autograd.grad(dot,inputs,allow_unused=True) if dot.requires_grad else [None]*len(inputs)
    for i,(x,h) in enumerate(zip(inputs,hs)):
        emit(f"{name}.h{i}",torch.zeros_like(x) if h is None else h)

def scalar(x,y): return (x*y).sin().sum()+.2*y.pow(3).sum()

x,y=leaf([2,3]),leaf([3],.2)
v=scalar(x,y);emit("grad.value",v)
check("grad",list(func.grad(scalar,argnums=(1,0))(x,y)),[x,y])

x,y=leaf([2,3]),leaf([3],.2)
def multi(x,y): return (torch.tanh(x*y),x.sum(0)+y.square())
outputs,pb=func.vjp(multi,x,y)
for i,o in enumerate(outputs): emit(f"vjp.primal{i}",o)
seeds=tuple(direction(o,i) for i,o in enumerate(outputs))
check("vjp",list(pb(seeds)),[x,y])
for i,g in enumerate(pb(tuple(s*.7 for s in seeds))):emit(f"vjp.repeat{i}",g)

x,y=leaf([2,2]),leaf([2],.17)
def vector(x,y): return (x*y).sin()+y.square()
check("jac",list(func.jacrev(vector,argnums=(1,0))(x,y)),[x,y])

x,y=leaf([2,3]),leaf([3],.2)
blocks=func.hessian(scalar,argnums=(0,1))(x,y)
check("hess",[v for block in blocks for v in block],[x,y])

x,y=leaf([2,3]),leaf([3],.2)
tx,ty=leaf([2,3],.3),leaf([3],.4)
outputs,jv=func.jvp(multi,(x,y),(tx,ty))
check("jvp",list(jv),[x,y,tx,ty])

w,b,x,y=leaf([2,3]),leaf([2],.2),leaf([5,3],.1),leaf([5,2],.05)
def single(w,b,x,y): return (F.linear(x,w,b).tanh()-y).square().mean()
per=func.vmap(func.grad(single,argnums=(0,1)),in_dims=(None,None,0,0))(w,b,x,y)
check("persample",list(per),[w,b])

w,b=leaf([2,3]),leaf([2],.2)
train_x,train_y=leaf([4,3],.1).detach(),leaf([4,2],.05).detach()
query_x,query_y=leaf([3,3],.3).detach(),leaf([3,2],-.1).detach()
def meta(w,b):
    gw,gb=func.grad(single,argnums=(0,1))(w,b,train_x,train_y)
    return single(w-.15*gw,b-.15*gb,query_x,query_y)
check("meta",list(func.grad(meta,argnums=(0,1))(w,b)),[w,b])

a,b=leaf([3,4,2]).transpose(0,2),leaf([2,3],.2)
def two(a,b):return ((a*b).tanh(),(a+b).square().sum())
check("mapped",list(func.vmap(two,in_dims=(-2,None),out_dims=(1,-1))(a,b)),[a,b])

x=leaf([2,3,4])
f=func.vmap(func.vmap(lambda x:x.sin().sum()))
check("nested",[f(x)],[x])

x=leaf([3],.2)
check("aliased",list(func.grad(lambda a,b:(a.square()*b).sum(),argnums=(0,1))(x,x)),[x])

Path(__file__).with_name("function_transforms_cpu.txt").write_text("\n".join(rows)+"\n",encoding="utf-8")
print(f"wrote {len(rows)-1} arrays")
