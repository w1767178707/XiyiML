"""Native sparse forwards/first derivatives plus dense mathematical HVP oracle.

Torch sparse backward is incomplete for sparse@sparse and double backward.
HVPs therefore use a differentiable dense expression with fixed sparse support.
No Python is required for running Rust tests.
"""
from pathlib import Path
import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
rows = [f"# PyTorch {torch.__version__}; CPU float64; threads=1; HVP=fixed-support dense expression"]


def emit(name, x):
    rows.append(name + "|" + ",".join(format(v, ".17g") for v in x.detach().reshape(-1).tolist()))


def leaf(values):
    return torch.tensor(values, requires_grad=True)


ai = torch.tensor([[2,0,2,1,0,2],[1,3,1,0,3,2]])
bi = torch.tensor([[3,1,0,2,1,2],[2,0,1,1,2,1]])
av = leaf([.4,-.7,.2,1.3,.5,-.8])
bv = leaf([-.2,.6,.7,-.5,.3,.2])
ci = torch.tensor([[0,1,2,2],[3,1,1,3]])
cv = leaf([.3,-.5,.7,.2])


def dense(indices, values, shape):
    flat = torch.zeros(shape).reshape(-1)
    offsets = torch.zeros(indices.shape[1], dtype=torch.long)
    for a, n in enumerate(shape):
        offsets = offsets * n + indices[a]
    return flat.scatter_add(0, offsets, values).reshape(shape)


def check(name, out, inputs, native=None):
    emit(name + ".out", out)
    if native is not None:
        torch.testing.assert_close(out, native, rtol=2e-12, atol=2e-12)
    gs = torch.autograd.grad(out.tanh().square().sum(), inputs, create_graph=True, retain_graph=True, allow_unused=True)
    dot = torch.zeros(())
    for i, (x, g) in enumerate(zip(inputs, gs)):
        g = torch.zeros_like(x) if g is None else g
        emit(f"{name}.g{i}", g)
        direction = torch.arange(x.numel()).reshape(x.shape) * .031 + .17
        dot = dot + (g * direction).sum()
    hs = torch.autograd.grad(dot, inputs, allow_unused=True, retain_graph=True) if dot.requires_grad else (None,)*len(inputs)
    for i, (x,h) in enumerate(zip(inputs,hs)):
        emit(f"{name}.h{i}", torch.zeros_like(x) if h is None else h)


a = torch.sparse_coo_tensor(ai,av,(3,4)).coalesce()
b = torch.sparse_coo_tensor(bi,bv,(4,3)).coalesce()
c = torch.sparse_coo_tensor(ci,cv,(3,4)).coalesce()
ad, bd, cd = dense(ai,av,(3,4)), dense(bi,bv,(4,3)), dense(ci,cv,(3,4))
for dim in (0,1):
    native = torch.sparse.softmax(a,dim)
    native_log = torch.sparse.log_softmax(a,dim)
    present = torch.zeros((3,4),dtype=torch.bool)
    present[a.indices().unbind()] = True
    masked = ad.masked_fill(~present,float('-inf'))
    ix = a.indices().unbind()
    # select stored support to exclude the unspecified all-empty groups.
    check(f"softmax{dim}",masked.softmax(dim)[ix],[av],native.values())
    check(f"logsoftmax{dim}",masked.log_softmax(dim)[ix],[av],native_log.values())
    ng = torch.autograd.grad(native.values().tanh().square().sum(),av,retain_graph=True)[0]
    dg = torch.autograd.grad(masked.softmax(dim)[ix].tanh().square().sum(),av,retain_graph=True)[0]
    torch.testing.assert_close(ng,dg,rtol=2e-12,atol=2e-12)

for axes in ((1,), (0,), (0,1)):
    key = "".join(str(v) for v in axes)
    native = torch.sparse.sum(a,axes)
    if native.layout != torch.strided:
        native = native.to_dense()
    check("sum"+key,ad.sum(axes),[av],native)
check("sum_keep",ad.sum((1,),keepdim=True),[av])
check("add",ad+cd,[av,cv],(a+c).to_dense())
check("mul",ad*cd,[av,cv],(a*c).to_dense())
check("mm",ad@bd,[av,bv],torch.sparse.mm(a,b).to_dense())
csc = a.to_sparse_csc()
emit("csc.ptr",csc.ccol_indices())
emit("csc.rows",csc.row_indices())
emit("csc.values",csc.values())
rhs = leaf([.1,.4,.7,1.,1.3,1.6,1.9,2.2]).reshape(4,2)
check("csc_mm",ad@rhs,[av,rhs],torch.sparse.mm(csc,rhs))

indices3 = torch.tensor([[1,0,1,1,0,1],[2,1,2,0,1,1],[3,0,3,1,2,2]])
v3 = leaf([.3,-.4,.7,.2,-.5,.8])
s3 = torch.sparse_coo_tensor(indices3,v3,(2,3,4)).coalesce()
d3 = dense(indices3,v3,(2,3,4))
present = torch.zeros((2,3,4),dtype=torch.bool)
present[s3.indices().unbind()] = True
for dim in (0,1,2):
    out = d3.masked_fill(~present,float('-inf')).softmax(dim)[s3.indices().unbind()]
    check(f"rank3_{dim}",out,[v3],torch.sparse.softmax(s3,dim).values())
Path(__file__).with_name("sparse_ops_cpu.txt").write_text("\n".join(rows)+"\n", encoding="utf-8")
print(f"wrote {len(rows)-1} arrays")
