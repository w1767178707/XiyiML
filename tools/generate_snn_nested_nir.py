"""Create hierarchical NIR 1.0.8 and SpikingJelly 2.1.0 CPU test vectors."""
from pathlib import Path
from tempfile import TemporaryDirectory

import nir
import numpy as np
import torch
from spikingjelly.activation_based.nir_exchange import import_from_nir

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
rows = []


def save(key, x):
    values = x.detach().flatten().tolist()
    rows.append(key + "\t" + ",".join(format(v, ".17g") for v in values))


def inp():
    return nir.Input(np.array([2]))


def out():
    return nir.Output(np.array([2]))


def reference(key, graph):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "hierarchy.nir"
        nir.write(path, graph)
        reloaded = nir.read(path)
        rows.append(key + ".bytes\t" + path.read_bytes().hex())
        return reloaded


loop = nir.NIRGraph(
    {"drive": inp(), "readout": out(),
     "a": nir.Linear(np.array([[0.375, -0.25], [0.125, 0.625]])),
     "r": nir.Linear(np.array([[1., 0.25], [-0.25, 1.]]))},
    [("drive", "a"), ("a", "readout"), ("a", "r"), ("r", "a")])
block = nir.NIRGraph(
    {"start": inp(), "end": out(), "cell": loop, "analog": nir.Linear(np.eye(2) * 0.75)},
    [("start", "cell"), ("cell", "analog"), ("analog", "end")])
graph = reference("nested", nir.NIRGraph(
    {"input": inp(), "output": out(), "block": block},
    [("input", "block"), ("block", "output")]))
model = import_from_nir(graph, dt=1e-4, step_mode="s", dtype=torch.float64)
x = torch.linspace(-0.75, 1.25, 76).reshape(2, 19, 2).requires_grad_()
save("input", x)
state = None
outputs = []
for frame in x.unbind(1):
    y, state = model(frame, state)
    outputs.append(y)
sequence = torch.stack(outputs, dim=1)
carry = state["block"]["cell"]["r_prev_output"]
save("output", sequence)
save("carry", carry)
(sequence.square().sum() + carry.sum()).backward()
save("dx", x.grad)
for name, param in model.named_parameters():
    save(name, param.grad)

reference("ports", nir.NIRGraph(
    {"left": inp(), "right": inp(), "head": out(), "skip": out(), "branch": block},
    [("left", "branch"), ("right", "branch"), ("branch", "head"), ("left", "skip")]))

path = Path(__file__).resolve().parents[1] / "tests/fixtures/snn_nested_nir.tsv"
path.write_text("\n".join(rows) + "\n", encoding="utf8")
