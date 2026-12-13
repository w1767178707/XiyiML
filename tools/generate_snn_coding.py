"""Refresh CPU coding tests using the SpikingJelly 2.1.0 Python modules."""
from pathlib import Path
import torch
from spikingjelly.activation_based.neuron.dsr import DSRIFNode, DSRLIFNode
from spikingjelly.activation_based.neuron.few_spike import (
    FewSpikeTable, FewSpikeNode, HGNode, OutlierAwareThresholdNode,
)

torch.set_num_threads(1)
torch.set_default_dtype(torch.float32)
rows = []

def record(name, *values):
    rows.append("\t".join([name, *(" ".join(map(str, x.detach().flatten().tolist())) for x in values)]))

for tag, node in (
    ("dsr_if", DSRIFNode(T=4, v_threshold=1., alpha=.5, v_threshold_grad_scaling=.75)),
    ("dsr_lif", DSRLIFNode(T=4, v_threshold=1., alpha=.3, tau=2., delta_t=.5, v_threshold_grad_scaling=.75)),
):
    x = torch.tensor([[-1.,0.,1.,5.,.25],[-1.,0.,1.,6.,1.],[-1.,0.,1.,7.,.75],[-1.,0.,1.,8.,2.]], requires_grad=True)
    y = node(x)
    g = torch.arange(1.,21.).reshape_as(y) / 8.
    (y * g).sum().backward()
    record(tag,x,g,y,x.grad,node.v_threshold.grad)

a=FewSpikeTable([.5,.25,.125],[.5,.25,.125],[1.,.5,.25])
b=FewSpikeTable([2.,1.,.5],[2.,1.,.5],[4.,2.,1.])
for tag, node in (
    ("few", FewSpikeNode(a)),
    ("hg", HGNode([a,b],[1.])),
    ("outlier", OutlierAwareThresholdNode(a,b,1.,3.)),
):
    x = torch.tensor([-4.,-1.5,-1.,0.,.125,.5,.875,1.,1.25,3.,4.], requires_grad=True)
    y = node(x)
    y.sum().backward()
    seq = torch.stack([x*.25, x*.25, x*.5]).detach().requires_grad_()
    node.step_mode="m"
    spikes = node(seq)
    g = torch.arange(1.,34.).reshape_as(spikes) / 16.
    (spikes * g).sum().backward()
    record(tag,x,y,x.grad,seq,g,spikes,seq.grad)

dest=Path(__file__).resolve().parents[1]/'tests/fixtures/snn_coding.tsv'
dest.write_text("\n".join(rows)+"\n",encoding="utf8")
