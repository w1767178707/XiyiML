"""Independent F64 reference for temporal and membrane normalization."""
from pathlib import Path
import torch
from torch import nn

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
lines = []


def record(key, *values):
    fields = [' '.join(map(str, v.detach().flatten().tolist())) for v in values]
    lines.append('\t'.join([key, *fields]))


def sample():
    return torch.tensor([1., 0., 0., 1., 2., 4., 3., 0., 0., 2., 1., 0.5]).view(2,3,2).requires_grad_()


def loss(y):
    return (y * torch.arange(1.,13.).view_as(y) / 10.).sum()


x = sample()
bn = nn.BatchNorm1d(2)
scale = nn.Parameter(torch.tensor([1.2, 0.5]))
y = bn(x.flatten(0,1)).view_as(x) * scale[:, None, None]
loss(y).backward()
record("tebn", y, x.grad, scale.grad, bn.running_mean, bn.running_var)

x = sample()
layers = [nn.BatchNorm1d(2) for _ in x]
for layer in layers:
    layer.bias = None
y = torch.stack([layer(frame) for layer,frame in zip(layers,x)])
loss(y).backward()
record("bntt", y, x.grad, layers[1].weight.grad, layers[0].running_mean, layers[1].running_var)

x = sample()
v = torch.zeros_like(x[0])
a = nn.Parameter(torch.tensor([-0.1,0.2]))
bn = nn.BatchNorm1d(2)
spikes, trace = [], []
for frame in x:
    h = bn(v*0.5 + frame)
    diff = h - a.exp()
    smooth = (4*diff).sigmoid()
    spike = (diff>=0.).double() + (smooth-smooth.detach())
    v = h * (1. - spike)
    spikes.append(spike)
    trace.append(v)
s = torch.stack(spikes)
u = torch.stack(trace)
(loss(s) + loss(u)*0.25).backward()
record("mpbn", s, u, x.grad, a.grad, bn.weight.grad, bn.bias.grad, bn.running_mean, bn.running_var)
out = Path(__file__).resolve().parents[1] / 'tests/fixtures/snn_normalization.tsv'
out.write_text('\n'.join(lines)+'\n',encoding='utf8')
