"""Development oracle for GQA, rectangular causal masks, and MHA projections."""
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
lines = [f"# torch={torch.__version__}; device=cpu; dtype=f64; threads=1"]

def values(shape, offset=0):
    n = 1
    for d in shape: n *= d
    return (torch.sin(torch.arange(n) * .17 + offset * .31) * .6).reshape(shape)

def save(name, tensor):
    lines.append(name + "=" + ",".join(format(x, ".17g") for x in tensor.detach().reshape(-1).tolist()))

for name,ql,kl,offset,masked,scale in [
    ("gqa",3,5,None,False,None),
    ("gqa_mask",3,5,None,True,.4),
    ("lower_right",2,5,3,False,None),
    ("upper_left",2,5,0,False,None),
    ("negative_offset",3,2,-1,False,None),
]:
    q=values((2,4,ql,2),0).requires_grad_()
    k=values((2,2,kl,2),1).requires_grad_()
    v=values((2,2,kl,3),2).requires_grad_()
    mask=None
    if masked:
        mask=torch.tensor([[True,False,True,True,False],[False]*5,[True,True,False,True,True]])
    if offset is not None:
        mask=torch.arange(kl)[None,:] <= torch.arange(ql)[:,None]+offset
    out=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,scale=scale,enable_gqa=True)
    out.square().sum().backward()
    for label,tensor in [("output",out),("q_grad",q.grad),("k_grad",k.grad),("v_grad",v.grad)]:save(name+"."+label,tensor)

for name,embed,heads,kv,kdim,vdim in [("cross",4,2,2,3,5),("mha_gqa",8,4,2,3,5)]:
    q=values((2,3,embed),0).requires_grad_();k=values((2,5,kdim),1).requires_grad_();v=values((2,5,vdim),2).requires_grad_()
    dim=embed//heads
    params=[values((embed,embed),1),values((kv*dim,kdim),2),values((kv*dim,vdim),3),values((embed,embed),4),values((embed,),5),values((kv*dim,),6),values((kv*dim,),7),values((embed,),8)]
    params=[p.requires_grad_() for p in params]
    qw,kw,vw,ow,qb,kb,vb,ob=params
    qp=F.linear(q,qw,qb).reshape(2,3,heads,dim).transpose(1,2)
    kp=F.linear(k,kw,kb).reshape(2,5,kv,dim).transpose(1,2)
    vp=F.linear(v,vw,vb).reshape(2,5,kv,dim).transpose(1,2)
    out=F.scaled_dot_product_attention(qp,kp,vp,enable_gqa=kv!=heads).transpose(1,2).reshape(2,3,embed)
    out=F.linear(out,ow,ob);out.square().sum().backward()
    save(name+".output",out)
    for label,tensor in [("q_grad",q.grad),("k_grad",k.grad),("v_grad",v.grad)]:save(name+"."+label,tensor)
    for i,p in enumerate(params):save(name+f".param_grad.{i}",p.grad)

path=Path(__file__).parent/"fixtures"/"attention_cpu.txt"
content="\n".join(lines)+"\n"
if "--check" in sys.argv:
    if path.read_text(encoding="utf-8")!=content:raise SystemExit("attention reference differs; review oracle/version changes")
else:path.write_text(content,encoding="utf-8")
print(f"{len(lines)-1} attention reference arrays verified/generated")
