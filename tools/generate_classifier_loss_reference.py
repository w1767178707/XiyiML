"""PyTorch CPU linear CE / custom triplet oracle, dense reference with high AD.

Native chunked linear CE has no higher AD; we compare our recomputed path with
the native dense mathematical objective, not native chunk implementation state.
"""
from pathlib import Path
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
rows = [f"# PyTorch {torch.__version__}; CPU; one thread", "# Dense native linear CE and native custom-distance triplet; joint VJP/HVP"]
def emit(name, value):
    values = value.detach().reshape(-1).tolist()
    rows.append(name + "|" + ",".join(format(v, ".17g") for v in values))
def parameter(shape, shift, dtype):
    count = 1
    for n in shape: count *= n
    return torch.tensor([((i*17+5)%37)*.03-.4+shift for i in range(count)],dtype=dtype).reshape(shape).requires_grad_()

for dtype, suffix in [(torch.float64,"f64"),(torch.float32,"f32")]:
    for case in ["indexed","spatial","soft","single"]:
        name = f"{case}.{suffix}"
        single = case == "single"
        spatial = case == "spatial"
        x = parameter((3,) if single else (5,3), .13,dtype)
        w = parameter((4,2,3) if spatial else (4,3),-.09,dtype)
        b = parameter((4,2) if spatial else (4,),.02,dtype)
        if case == "soft":
            y = torch.tensor([[.1,.2,.3,.4],[.4,.1,.2,.3],[.3,.4,.1,.2],[.2,.3,.4,.1],[.25]*4],dtype=dtype,requires_grad=True)
        elif single:
            y = torch.tensor(2,dtype=torch.int64)
        elif spatial:
            y = torch.tensor([[0,1],[2,3],[-100,1],[3,0],[2,2]],dtype=torch.int64)
        else:
            y = torch.tensor([0,2,-100,3,1],dtype=torch.int64)
        weights = torch.tensor([.7,1.2,2.,.4],dtype=dtype)
        call = lambda reduction: F.linear_cross_entropy(x,w,y,linear_bias=b,weight=weights,reduction=reduction,label_smoothing=.17)
        raw, mean = call("none"),call("mean")
        for key,value in [("x",x),("w",w),("b",b),("target",y),("out",raw),("mean",mean),("sum",call("sum"))]: emit(name+"."+key,value)
        seed = torch.tensor([.2+i*.07 for i in range(raw.numel())],dtype=dtype).reshape(raw.shape)
        objective = (raw*seed).sum()+mean*.17
        args = [x,w,b]+([y] if case == "soft" else [])
        gradients = torch.autograd.grad(objective,args,create_graph=True)
        dot = 0
        for i,g in enumerate(gradients):
            emit(name+f".g{i}",g)
            vector = torch.tensor([.11+j*.03 for j in range(g.numel())],dtype=dtype).reshape(g.shape)
            dot = dot+(g*vector).sum()
        for i,h in enumerate(torch.autograd.grad(dot,args)): emit(name+f".h{i}",h)

    for metric in ["square","cosine","default","tie"]:
        name = f"triplet.{metric}.{suffix}"
        if metric == "tie":
            a=torch.tensor([[0.,0.],[1.,0.]],dtype=dtype,requires_grad=True)
            p=torch.tensor([[0.,0.],[1.,0.]],dtype=dtype,requires_grad=True)
            n=torch.tensor([[.3,.4],[1.3,.4]],dtype=dtype,requires_grad=True)
        else:
            a=parameter((4,3),.13,dtype)
            p=parameter((4,3),.43,dtype)
            n=parameter((4,3),-.27,dtype)
        distance = None if metric=="default" else ((lambda a,b: 1-F.cosine_similarity(a,b,dim=-1,eps=1e-8)) if metric=="cosine" else (lambda a,b:(a-b).square().sum(-1)))
        value=F.triplet_margin_with_distance_loss(a,p,n,distance_function=distance,margin=.7,swap=True,reduction="none")
        for key,t in [("a",a),("p",p),("n",n),("out",value)]:emit(name+"."+key,t)
        objective=value.square().sum()
        gradients=torch.autograd.grad(objective,[a,p,n],create_graph=True)
        dot=0
        for i,g in enumerate(gradients):
            emit(name+f".g{i}",g)
            v=torch.tensor([.11+j*.03 for j in range(g.numel())],dtype=dtype).reshape(g.shape)
            dot=dot+(g*v).sum()
        for i,h in enumerate(torch.autograd.grad(dot,[a,p,n])):emit(name+f".h{i}",h)

for i, (weight, labels) in enumerate([
    ([1., 2.], [-100, -100]), ([0., 1.], [0, -100]), ([-2., .5], [0, 1]), ([1., -1.], [0, 1])
]):
    x = torch.tensor([[1., -2.], [3., 5.]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor(labels)
    w = torch.tensor(weight, dtype=x.dtype)
    for name, objective in [
        ("nll", F.nll_loss(x, y, weight=w)),
        ("ce", F.cross_entropy(x, y, weight=w, label_smoothing=.1)),
        ("linear", F.linear_cross_entropy(x, torch.eye(2, dtype=x.dtype), y,
                                          weight=w, label_smoothing=.1)),
    ]:
        emit(f"edge{i}.{name}", objective)
        emit(f"edge{i}.{name}.dx", torch.autograd.grad(objective, x)[0])

for i, target in enumerate([[[2.,1.],[-.2,.1]], [[0.,0.],[0.,0.]]]):
    x = torch.tensor([[1., -2.], [3., 5.]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor(target, dtype=x.dtype, requires_grad=True)
    w = torch.tensor([1., -1.], dtype=x.dtype)
    for name, objective in [
        ("ce", F.cross_entropy(x, y, weight=w, label_smoothing=.1)),
        ("linear", F.linear_cross_entropy(x, torch.eye(2, dtype=x.dtype), y,
                                          weight=w, label_smoothing=.1)),
    ]:
        emit(f"raw{i}.{name}", objective)
        grads = torch.autograd.grad(objective, (x, y), create_graph=True)
        hvps = torch.autograd.grad(grads[0].square().sum()+grads[1].square().sum(), (x, y))
        for j, grad in enumerate([*grads, *hvps]):
            emit(f"raw{i}.{name}.{j}", grad)

x = torch.tensor([0., 1e-15, .2, .9, 1.], dtype=torch.float64, requires_grad=True)
y = torch.full_like(x, .4, requires_grad=True)
bce = F.binary_cross_entropy(x, y, reduction="sum")
dx, dy = torch.autograd.grad(bce, (x, y), create_graph=True)
emit("bce.dx", dx)
emit("bce.dy", dy)
for i, t in enumerate(torch.autograd.grad(dx.sum(), (x, y))):
    emit(f"bce.h{i}", t)

path=Path(__file__).resolve().parents[1]/"tests/fixtures/classifier_loss_cpu.txt"
path.write_text("\n".join(rows)+"\n",encoding="utf-8")
print(f"wrote {len(rows)-2} arrays to {path}")
