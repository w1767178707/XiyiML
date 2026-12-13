"""Regenerate CPU references for streaming state and surrogate extension points."""
from pathlib import Path
import torch
from spikingjelly.activation_based import encoding, functional, neuron, surrogate

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
rows=[]


def save(key, x):
    rows.append(key + "\t" + ",".join(format(v, ".17g") for v in x.detach().flatten().tolist()))


x = torch.tensor([[0., 0.25, 0.875], [0.125, 0.5, 0.625]])
for name, enc in [("lat", encoding.LatencyEncoder(4)), ("log", encoding.LatencyEncoder(4, "log")),
                  ("phase", encoding.WeightedPhaseEncoder(3))]:
    save(name,torch.stack([enc(x if i == 0 else 0*x) for i in range(9)]))
    enc.reset()
    save(name+".reset",enc(0*x))

s = torch.tensor([[-1.2, 0., 0.5],[0.2,-0.1,0.7]],requires_grad=True)
fn = surrogate.Sigmoid(alpha=2.)
for active in (True,False):
    fn.set_spiking_mode(active)
    y = fn(s)
    save("sigmoid"+str(int(active)),y)
    save("grad"+str(int(active)),torch.autograd.grad(y.sum(),s)[0])

labels = torch.tensor([[0.,1.,1.],[0.,0.,1.]])
cell = neuron.IFNode(v_reset=None)
for active in (True, False):
    cell.reset()
    cell.train(active)
    functional.set_threshold_margin(cell, labels)
    save("margin"+str(int(active)),cell(torch.ones_like(labels)))
    save("voltage"+str(int(active)),cell.v)
(Path(__file__).resolve().parents[1]/"tests/fixtures/snn_runtime.tsv").write_text("\n".join(rows)+"\n",encoding="utf8")
