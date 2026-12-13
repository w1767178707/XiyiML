"""Regenerate native NIR 1.0.8 and SpikingJelly 2.1.0 CPU fixtures."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import nir
import torch
from spikingjelly.activation_based import lava_exchange as lava

rows = []
with TemporaryDirectory() as directory:
    path = Path(directory) / "affine.nir"
    graph = nir.NIRGraph.from_list(
        nir.Affine(np.array([[1., 0., -.5], [0., 1., 0.]]), np.array([0., .25])),
        nir.IF(r=np.full(2, 1e4), v_threshold=np.ones(2)),
    )
    nir.write(path, graph)
    nir.read(path)
    rows.append(path.read_bytes().hex())

torch.set_default_dtype(torch.float64)
x = torch.tensor([[-.335, .151], [.269, .742], [.605, -.91], [1.07, .314],
                  [-.36, .46], [.105, -.318]], requires_grad=True)
node = lava.CubaLIFNode(.25, .125, v_threshold=.875, scale=64,
                        requires_grad=True, step_mode="m").double()
y = node(x)
loss = (y * torch.arange(1, 13).reshape_as(y)).sum()
loss = loss + node.voltage_state.sum() * .75 + node.current_state.sum() * .5
loss.backward()
for t in [x, y, node.current_state, node.voltage_state, x.grad, node.current_decay.grad,
          node.voltage_decay.grad, lava.quantize_8b(x, 64)]:
    rows.append("\t".join(str(v) for v in t.detach().flatten().tolist()))
(Path(__file__).resolve().parents[1] / "tests/fixtures/snn_exchange.tsv").write_text(
    "\n".join(rows) + "\n", encoding="utf8")
