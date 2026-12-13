"""Regenerate the CPU QIF/EIF integration fixture from native SpikingJelly nodes."""
import itertools
from importlib.metadata import version
from pathlib import Path

import torch
from spikingjelly.activation_based import neuron, surrogate

from generate_snn_reference import DS, DV, V0, X, numbers


DESTINATION = Path(__file__).resolve().parents[1] / "tests/fixtures/snn_nonlinear.tsv"
FAMILIES = {"qif": neuron.QIFNode, "eif": neuron.EIFNode}
PRECISIONS = {"f64": torch.float64, "f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}


def reference(name, precision, reset, sg, detach):
    dtype = PRECISIONS[precision]
    torch.set_default_dtype(dtype)
    options = dict(tau=2.7, v_rest=0.23, v_threshold=0.85, v_reset=None if reset == "soft" else -0.25,
                   detach_reset=detach, store_v_seq=True, backend="torch", step_mode="m",
                   surrogate_function=surrogate.Sigmoid(alpha=3.5) if sg == "sigmoid" else surrogate.ATan(alpha=1.7))
    options.update(dict(v_c=0.78, a0=0.83) if name == "qif" else dict(theta_rh=0.58, delta_T=0.71))
    node = FAMILIES[name](**options)
    assert list(node.parameters()) == []
    x = torch.tensor(X, requires_grad=True)
    initial = torch.tensor(V0, requires_grad=True)
    w = torch.nn.Parameter(torch.tensor(1.375))
    b = torch.nn.Parameter(torch.tensor(-0.125))
    ds, dv = torch.tensor(DS), torch.tensor(DV)
    node.v = initial
    drive = x * w + b
    spikes = node(drive)
    expected = [spikes, node.v_seq]
    loss = (spikes * ds).sum() + (node.v * dv).sum()
    leaves = (x, initial, w, b)
    hvp = precision == "f64" and reset == "hard" and sg == "atan" and not detach
    grad = torch.autograd.grad(loss, leaves, create_graph=hvp)
    expected.extend(grad)
    second = []
    if hvp:
        directional = (grad[0] * ds).sum() + (grad[1] * dv).sum() + 0.25 * grad[2] - 0.375 * grad[3]
        second = torch.autograd.grad(directional, leaves)
    node.reset()
    with torch.no_grad():
        expected.extend([node(drive), node.v_seq])
        w.grad, b.grad = grad[2].detach(), grad[3].detach()
        torch.optim.SGD([w, b], lr=0.125).step()
        expected.extend([w, b])
        node.reset()
        node.v = initial.detach()
        expected.extend([node(x * w + b), node.v_seq])
    key = "/".join([name, precision, reset, sg, str(int(detach))])
    return [key, *(numbers(t) for t in [*expected, *second])]


def main():
    if version("spikingjelly") != "0.0.0.0.14" or torch.__version__.split("+")[0] != "2.14.0":
        raise RuntimeError("Fixture requires spikingjelly==0.0.0.0.14 and torch==2.14.0")
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    rows = [["# SpikingJelly 0.0.0.0.14 / PyTorch 2.14.0 CPU; tools/generate_snn_nonlinear.py"],
            ["# Case fields: spikes, voltages, dx, dv0, dw, db, default spikes/volts, SGD w/b, updated spikes/volts, optional joint HVP"]]
    rows.extend([name, numbers(torch.tensor(value))] for name, value in [("x", X), ("v0", V0), ("ds", DS), ("dv", DV)])
    for name, dt, reset, sg, detach in itertools.product(
            FAMILIES, PRECISIONS, ["soft", "hard"], ["sigmoid", "atan"], [False, True]):
        if dt in ("f16", "bf16") and (sg, detach) != ("atan", True):
            continue
        rows.append(reference(name, dt, reset, sg, detach))
    DESTINATION.write_bytes(("\n".join("\t".join(row) for row in rows) + "\n").encode("ascii"))


if __name__ == "__main__":
    main()
