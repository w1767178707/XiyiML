"""Generate official NIR 1.0.8 graphs and CPU forward/gradient references."""
from pathlib import Path
from tempfile import TemporaryDirectory

import nir
import numpy as np
import torch
from spikingjelly.activation_based.nir_exchange import import_from_nir

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
rows = []


def save(key, tensor):
    rows.append(key + "\t" + ",".join(format(f, ".17g") for f in tensor.detach().flatten().tolist()))


def graph(key, nodes, edges):
    with TemporaryDirectory() as d:
        path = Path(d) / "model.nir"
        nir.write(path, nir.NIRGraph(nodes=nodes, edges=edges))
        restored = nir.read(path)
        rows.append(key + ".bytes\t" + path.read_bytes().hex())
        return restored


def sample(name):
    x = torch.linspace(-1.5, 2.5, 28).reshape(2, 7, 2).requires_grad_()
    save(name + ".input", x)
    return x


def port(cls):
    return cls(np.array([2]))


weight = np.array([[0.5, 0.2], [-0.3, 1.0]])
feedback = np.array([[1.0, 0.2], [-0.1, 1.0]])
g = graph("rec", {"input":port(nir.Input), "a":nir.Linear(weight),
                  "r":nir.Linear(feedback), "out":port(nir.Output)},
          [("input","a"), ("a","r"), ("r","a"), ("a","out")])
model = import_from_nir(g, dt=1e-4, step_mode="s", dtype=torch.float64)
x = sample("rec")
state = None
out = []
for frame in x.unbind(1):
    y, state = model(frame, state)
    out.append(y)
y = torch.stack(out, dim=1)
save("rec.output", y)
save("rec.carry",state["r_prev_output"])
(y.square().sum()+state["r_prev_output"].sum()).backward()
save("rec.dx",x.grad)
save("rec.da",model.a.weight.grad)
save("rec.dr",model.r.weight.grad)

# nirtorch does not map arbitrary multiple ports or per-channel delays.
graph("multi", {"left":port(nir.Input), "right":port(nir.Input), "a":nir.Linear(weight),
                "out":port(nir.Output), "skip":port(nir.Output)},
      [("left","a"), ("right","a"), ("a","out"), ("left","skip")])
x = sample("multi")
r = x.detach().flip(1).requires_grad_()
save("multi.right",r)
a = torch.tensor(weight,requires_grad=True)
y = (x + r) @ a.T
save("multi.output", y)
(y.square().sum() + x.sum()).backward()
save("multi.dx",x.grad)
save("multi.dr",r.grad)
save("multi.da",a.grad)

graph("delay", {"input":port(nir.Input),"delay":nir.Delay(np.array([0.,3e-4])),
                 "scale":nir.Scale(np.array([2.,3.])), "out":port(nir.Output)},
      [("input","delay"),("delay","scale"),("scale","out")])
x = sample("delay")
scale = torch.tensor([2.,3.],requires_grad=True)
y = torch.stack((x[:,:,0], torch.nn.functional.pad(x[:,:-3,1],(3,0))), dim=-1)*scale
save("delay.output",y)
(y.square().sum() + x[:,-3:].sum()).backward()
save("delay.dx",x.grad)
save("delay.ds",scale.grad)

(Path(__file__).resolve().parents[1] / "tests/fixtures/snn_graph.tsv").write_text(
    "\n".join(rows) + "\n", encoding="utf8")
