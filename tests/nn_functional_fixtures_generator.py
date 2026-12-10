"""cdist/pdist second derivatives use the equivalent norm expression because native
PyTorch cdist/pdist backward kernels do not expose a double backward.
"""
from pathlib import Path
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
rows=[f"# PyTorch {torch.__version__}; CPU float64; native first derivatives, algebraic distance HVP"]

def tensor(values,shape): return torch.tensor(values,dtype=torch.float64).reshape(shape).requires_grad_()
def emit(name,output,inputs,hvp=False):
    weights=torch.arange(1,output.numel()+1,dtype=torch.float64).reshape(output.shape)*.17+.3
    objective=(output.square()*weights).sum()
    gradients=torch.autograd.grad(objective,inputs,create_graph=hvp,allow_unused=True)
    gradients=[torch.zeros_like(x) if g is None else g for x,g in zip(inputs,gradients)]
    pairs=[("output",output)]+[(f"grad.{i}",v) for i,v in enumerate(gradients)]
    if hvp:
        directions=[torch.linspace(.2,.7,x.numel(),dtype=torch.float64).reshape(x.shape) for x in inputs]
        second=torch.autograd.grad(sum((g*d).sum() for g,d in zip(gradients,directions)),inputs)
        pairs += [(f"hvp.{i}",v) for i,v in enumerate(second)]
    for label,values in pairs:
        rows.append(name+"."+label+"="+",".join(f"{v:.17g}" for v in values.detach().flatten().tolist()))

orders=[0.,.5,1.,2.,3.,-1.,-2.,float('inf'),-float('inf')]
xv=[.2,-.8,1.3,1.5,.4,-.7]
for i,p in enumerate(orders):
    x=tensor(xv,[2,3]);emit(f"normalize.{i}",F.normalize(x,p=p,dim=-1,eps=.05),[x])
x=tensor([.01,-.02,.015,0.,0.,0.],[2,3]);emit("normalize_clamp",F.normalize(x,p=2.,dim=-1,eps=.1),[x])
x=tensor(xv,[2,3]);emit("normalize_hvp",F.normalize(x,p=2.,dim=-1,eps=.05),[x],True)

for name,small in [("cosine",False),("cosine_small",True)]:
    x=tensor([.01,-.02,.015,.003,.001,-.002] if small else xv,[2,1,3])
    y=tensor([.03,-.01,.007,-.004,.002,.001,.3,.1,-.2,.8,-.4,.1],[1,4,3])
    emit(name,F.cosine_similarity(x,y,dim=-1,eps=.1),[x,y],False)
x=tensor(xv,[2,1,3]);y=tensor([.03,-.01,.007],[3])
emit("cosine_rank",F.cosine_similarity(x,y,dim=-1,eps=.1),[x,y])

for i,p in enumerate(orders):
    x=tensor(xv,[2,1,3]);y=tensor([-.4,.7,.1,.6,-.2,.9],[1,2,3]);
    emit(f"pairwise.{i}",F.pairwise_distance(x,y,p=p,eps=.03,keepdim=True),[x,y])

xx=[.1,-.3,.8,.6,1.1,-.9]
yy=[-.5,.2,1.3,.9,-.7,.4,1.2,.5,-.1,-.4,.8,.7]
for i,p in enumerate([0.,.5,1.,2.,3.,float('inf')]):
    x=tensor(xx,[2,1,3]);y=tensor(yy,[1,4,3])
    native=torch.cdist(x,y,p=p,compute_mode="donot_use_mm_for_euclid_dist")
    emit(f"cdist.{i}",native,[x,y])
    if p in [2.,3.]:
        x=tensor(xx,[2,1,3]);y=tensor(yy,[1,4,3])
        emit(f"cdist_hvp.{i}",torch.linalg.vector_norm(x.unsqueeze(-2)-y.unsqueeze(-3),p,dim=-1),[x,y],True)
pv=[.1,-.3,.8,.6,1.1,-.9,-.5,.2,1.3,.9,-.7,.4]
for i,p in enumerate([0.,.5,1.,2.,3.,float('inf')]):
    x=tensor(pv,[4,3]);emit(f"pdist.{i}",F.pdist(x,p),[x])
    if p in [2.,3.]:
        x=tensor(pv,[4,3]);left,right=torch.triu_indices(4,4,offset=1)
        emit(f"pdist_hvp.{i}",torch.linalg.vector_norm(x[left]-x[right],p,dim=-1),[x],True)

for name,op in [("softsign",F.softsign),("tanhshrink",F.tanhshrink),("softmin",lambda x:F.softmin(x,dim=-1))]:
    x=tensor(xv,[2,3]);emit(name,op(x),[x],True)

Path(__file__).with_name("fixtures").joinpath("nn_functional_cpu.txt").write_text("\n".join(rows)+"\n",encoding="utf-8")
