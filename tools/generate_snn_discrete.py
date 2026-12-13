"""Regenerate offline CPU fixtures with SpikingJelly 2.1.0 and PyTorch."""
from pathlib import Path
import torch
from spikingjelly.activation_based import functional as F, surrogate as S, neuron, encoding

torch.set_default_dtype(torch.float64)
rows = []
def record(name, *tensors):
    def values(t):
        return ",".join(map(str, t.detach().flatten().tolist()))
    rows.append("\t".join([name, *map(values, tensors)]))

def weighted(t):
    return (t * torch.arange(1, t.numel()+1, dtype=t.dtype).reshape_as(t)).sum()

def sample():
    return torch.tensor([[1.5, -1.75], [0.38, 0.72], [-2.1, 2.75], [3.8, -1.3],
                         [0.19, 0.94], [1.3, -0.2]], requires_grad=True)

sg = S.Sigmoid(alpha=4.)
for name in ("ternary_if", "ternary_lif", "half", "cuba", "raf", "clif", "ilif",
             "aware", "nonspiking_if", "nonspiking_lif", "alif"):
    x = sample()
    v = torch.full((2,), 0.5 if name=="half" else (0.125 if name=="ternary_if" else 0.))
    m = torch.zeros_like(v)
    th = torch.tensor([0.9, 0.85], requires_grad=True)
    offset = torch.tensor([0.15, -0.2], requires_grad=True)
    seq, voltage, aux = [], [], []
    for frame in x:
        if name=="ternary_if":
            y,v = F.ternary_if_step(frame,v,1.,0.125,sg)
        elif name=="ternary_lif":
            y,v = F.ternary_lif_step(frame,v,2.5,True,1.,None,sg,True)
        elif name=="half":
            y,v = F.if_step(frame,v,1.,None,sg)
        elif name=="cuba":
            y,m,v = F.cuba_lif_step(frame,m,v,0.5,0.75,1.,0.,sg)
        elif name=="raf":
            y,m,v = F.raf_step(frame,m,v,-0.2,1.1,0.7,1.,None,sg)
        elif name=="clif":
            y,v,m = F.clif_step(frame,v,m,2.,1.,S.Rect(alpha=1.))
        elif name=="ilif":
            y,v = F.ilif_step(frame,v,2.5,1.,S.MultiLevelSpikeCount(3))
        elif name=="aware":
            y,v = F.activation_aware_if_step(frame,v,th,offset,None,sg)
        elif name=="alif":
            a = 1. + 0.4*m
            h = v*0.6+frame
            y = sg(h-a)
            v = h-y*a
            m = 0.8*m+y
        else:
            v = v+frame if name=="nonspiking_if" else v+(frame-v)/2.5
            y = v
        seq.append(y)
        voltage.append(v)
        aux.append(m)
    y,v,m = map(torch.stack, (seq,voltage,aux))
    (weighted(y)+0.125*weighted(v)+0.25*weighted(m)).backward()
    record(name,x,y,v,m,x.grad,*([th.grad,offset.grad] if name=="aware" else []))

for name,op in (("super",S.SuperSpike(alpha=2.)),("rect",S.Rect(alpha=1.)),("pass",S.DeterministicPass())):
    x = torch.tensor([-1.,-0.5,-0.125,0.,0.25,0.5,1.],requires_grad=True)
    y = op(x)
    weighted(y).backward()
    record(name,x,y,x.grad)

for name,op in (("psn",neuron.PSN(6)), ("masked",neuron.MaskedPSN(3,6,1.,step_mode="m")),
                ("relaxed",neuron.MaskedPSN(3,6,0.4,step_mode="m")),("sliding",neuron.SlidingPSN(3,step_mode="m")),
                ("gated",neuron.GatedLIFNode(6,2))):
    op.double()
    x = sample()
    params = list(op.parameters())
    with torch.no_grad():
        for i,p in enumerate(params):
            p.copy_(torch.linspace(-0.65,0.77,p.numel()).reshape_as(p)+0.02*i)
    y = op(x.unsqueeze(1))
    weighted(y).backward()
    record(name,x,y,x.grad,*params,*(p.grad for p in params))

for name,kind in (("pop",encoding.PopEncoder),("det",encoding.PopSpikeEncoderDeterministic)):
    op = kind(2,3,5,(-1.,1.),0.55).double()
    x = torch.tensor([[0.,0.1],[0.5,-0.45]],requires_grad=True)
    y = op(x)
    weighted(y).backward()
    record(name,x,y,x.grad,op.mean.grad,op.std.grad)
Path(__file__).resolve().parents[1].joinpath("tests/fixtures/snn_discrete.tsv").write_text("\n".join(rows)+"\n",encoding="utf8",newline="\n")
print(len(rows), "cases")
