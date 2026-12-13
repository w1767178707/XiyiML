"""Generate small independent CPU reference cases using the Mamba-3 step equations."""
import math
from pathlib import Path
import torch
from torch.nn import functional as F

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)


def case(mimo, norm, length=7):
    b, t, h, g, p, n, d = 2, length, 4, 2, 2, 8, 4
    r = 2 if mimo else 1
    f = n // (4 if norm else 2)
    widths = [h*p, h*p, r*g*n, r*g*n, h, h, h, f]
    data = {}

    def param(name, *shape, bias=0.0):
        values = torch.arange(math.prod(shape)).reshape(shape)
        v = ((values * 23 + 17 * len(data)) % 61 - 30) / 73 + bias
        data[name] = v.requires_grad_()
        return v

    x = param("input", b, t, d)
    projs = x @ param("in_proj.weight", sum(widths), d).T
    z, v, k, q, delta, a, gate, omega = torch.split(projs, widths, dim=-1)
    dt = F.softplus(delta + param("dt_bias", h, bias=-1.2))
    decay = torch.where(a >= 0, a + 1, 1 / (1 - a)).clamp_min(1e-4)
    alpha = (-decay * dt).exp()
    trap = gate.sigmoid()
    bk = param("B_bias", h, r, n, bias=1)
    bq = param("C_bias", h, r, n, bias=1)
    wk = param("B_norm.weight", n, bias=1)
    wq = param("C_norm.weight", n, bias=1)
    vx, vz, vo = (param("mimo_"+tag, h, r, p, bias=0.5) if mimo else 1 for tag in ("x","z","o"))
    skip = param("D", h, bias=1)
    if norm:
        scale = param("norm.weight", h*p, bias=1)
    wo = param("out_proj.weight", d, h*p)
    angle = param("angle", b,h,f)
    state = param("ssm", b,h,p,n)
    prev = param("key", b,h,r,n)
    value = param("value", b,h,p)

    def rotate(values, weight, bias):
        a = F.rms_norm(values.reshape(b,r,g,n), (n,), weight, 1e-5)
        a = a.transpose(1,2).repeat_interleave(h//g, dim=1) + bias
        phase = F.pad(angle, (0,n//2-f)).unsqueeze(2)
        left, right = a.chunk(2,-1) if mimo else (a[...,::2], a[...,1::2])
        parts = [left*phase.cos()-right*phase.sin(), left*phase.sin()+right*phase.cos()]
        return torch.cat(parts,-1) if mimo else torch.stack(parts,-1).flatten(-2)

    out=[]
    for i in range(t):
        angle = angle + omega[:,i,None].tanh()*dt[:,i,:,None]*math.pi
        kt, qt = rotate(k[:,i],wk,bk), rotate(q[:,i],wq,bq)
        values = v[:,i].reshape(b,h,p)
        lam, step, a = (u[:,i,:,None,None] for u in (trap,dt,alpha))
        vk = torch.einsum("bhrp,bhrn->bhpn",values.unsqueeze(2)*vx,kt)
        prev_vk = torch.einsum("bhrp,bhrn->bhpn",value.unsqueeze(2)*vx,prev)
        state = a*state + (1-lam)*step*a*prev_vk + lam*step*vk
        out_r = torch.einsum("bhpn,bhrn->bhrp",state,qt)+skip[:,None,None]*values.unsqueeze(2)*vx
        if norm:
            out_r = F.rms_norm(out_r,(p,),eps=1e-5)*scale.reshape(h,1,p)
        y=(out_r*F.silu(z[:,i].reshape(b,h,1,p)*vz)*vo).sum(2)
        out.append(y.flatten(1) @ wo.T)
        prev, value = kt, values
    outputs = dict(y=torch.stack(out,1),angle=angle,ssm=state,key=prev,value=value)
    sum(v.square().sum() for v in outputs.values()).backward()
    return {**data, **{"end."+k:v for k,v in outputs.items()}, **{"grad."+k:v.grad for k,v in data.items()}}


if __name__ == "__main__":
    dest=Path(__file__).resolve().parents[1]/"tests/fixtures/mamba3.tsv"
    with dest.open("w", encoding="utf-8", newline="\n") as file:
        for mimo,norm in [(False,False),(True,True),(False,True),(True,False)]:
            for name,values in case(mimo,norm).items():
                row=",".join(format(x,".17g") for x in values.detach().flatten().tolist())
                print(f"{int(mimo)}{int(norm)}.{name}",row,sep="\t",file=file)
