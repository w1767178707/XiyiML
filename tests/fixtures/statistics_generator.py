"""Regenerate CPU statistics references; no Python dependency for Rust tests."""
from pathlib import Path
import math
import torch
torch.set_num_threads(1)
rows=[f"# PyTorch {torch.__version__}; CPU float64; one thread"]
def emit(name,x):
    rows.append(name+"="+",".join(f"{v:.17g}" for v in x.detach().flatten().tolist()))
def case(name,inputs,op):
    out=op(*inputs);emit(name+".value",out)
    loss=out.tanh().square().sum()
    grads=torch.autograd.grad(loss,inputs,create_graph=True)
    dot=sum(g.sum()*0.2 for g in grads)
    hs=torch.autograd.grad(dot,inputs,allow_unused=True)
    for i,(g,h) in enumerate(zip(grads,hs)):
        emit(name+f".grad{i}",g);emit(name+f".hvp{i}",torch.zeros_like(g) if h is None else h)
def leaf(shape,offset):
    return torch.tensor([math.sin(i*.19+offset)*.7+i*.03 for i in range(math.prod(shape))],dtype=torch.float64).reshape(shape).requires_grad_()
x=leaf([2,3,4],.2)
case("mean",[x],lambda x:x.mean(dim=(0,2)))
case("variance",[x],lambda x:x.var(dim=(0,2),correction=1))
case("std",[x],lambda x:x.std(dim=(0,2),correction=0,keepdim=True))
x=leaf([2,4],.2)
case("cumsum",[x],lambda x:x.cumsum(1))
case("logcumsumexp",[x],lambda x:x.logcumsumexp(1))
x=torch.tensor([[.2,0.,.5,-.4],[.3,.7,0.,.2]],dtype=torch.float64,requires_grad=True)
case("cumprod",[x],lambda x:x.cumprod(1))
x=leaf([2,5],.4)
case("sort",[x],lambda x:x.sort(dim=1,descending=True,stable=True).values)
for interpolation in ["linear","lower","higher","midpoint","nearest"]:
    case("quantile_"+interpolation,[x],lambda x:torch.quantile(x,torch.tensor([.1,.5,.8],dtype=x.dtype),dim=1,interpolation=interpolation))
case("median",[x],lambda x:x.median(dim=1).values)
case("cummax",[x],lambda x:x.cummax(dim=1).values)
case("cummin",[x],lambda x:x.cummin(dim=1).values)
case("amax",[x],lambda x:x.amax(dim=1))
case("amin",[x],lambda x:x.amin(dim=1))
x=leaf([3,6],.4)
aw=torch.tensor([.4,.8,1.2,.7,1.8,.9],dtype=torch.float64,requires_grad=True)
fw=torch.tensor([1,2,1,3,2,1])
case("cov",[x],lambda x:torch.cov(x,correction=1))
case("weighted_cov",[x,aw],lambda x,a:torch.cov(x,correction=1,fweights=fw,aweights=a))
case("corrcoef",[x],torch.corrcoef)
for name in ["median","nanmedian"]:
    z=torch.tensor([[float('nan'),2.,1.,1.],[3.,4.,float('nan'),6.]],dtype=torch.float64,requires_grad=True)
    out,indices=getattr(torch,name)(z,dim=1)
    emit(name+"_nan.value",out);emit(name+"_nan.indices",indices)
    emit(name+"_nan.grad",torch.autograd.grad(out.sum(),z)[0])
for mode in ["linear","nearest","midpoint"]:
    z=torch.tensor([[float('nan'),2.,1.,1.],[3.,4.,float('nan'),6.]],dtype=torch.float64,requires_grad=True)
    out=torch.nanquantile(z,.6,dim=1,interpolation=mode);emit("nanquantile_"+mode+".value",out)
    emit("nanquantile_"+mode+".grad",torch.autograd.grad(out.sum(),z)[0])
z=torch.tensor([3,1,3,2,2,1,4])
for consecutive in [False,True]:
    v,i,c=(torch.unique_consecutive if consecutive else torch.unique)(z,return_inverse=True,return_counts=True)
    prefix="consecutive" if consecutive else "unique"
    for k,t in [("values",v),("inverse",i),("counts",c)]:emit(prefix+"."+k,t)
Path(__file__).with_name('statistics_cpu.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(rows[0],'; arrays:',len(rows)-1)
