"""Regenerate tests/fixtures/snn_spikingjelly.tsv using SpikingJelly CPU neurons."""
import itertools
from importlib.metadata import version
from pathlib import Path

import torch
from spikingjelly.activation_based import neuron, surrogate


TARGET = Path(__file__).resolve().parents[1] / "tests/fixtures/snn_spikingjelly.tsv"
X = [[0.4, 2.6], [2.15, -0.4], [-0.1, 1.3], [2.3, 0.7]]
V0 = [0.2, -0.18]
DS = [[0.7, -0.3], [-0.2, 1.1], [1.3, 0.2], [-0.8, 0.5]]
DV = [0.65, -0.4]
TAU = 2.5
LR = 0.125


def cell(family, reset, sg, detach, decay):
    sg = surrogate.Sigmoid(alpha=3.5) if sg == "sigmoid" else surrogate.ATan(alpha=1.7)
    options = dict(v_threshold=0.75, v_reset={"soft": None, "zero": 0.0, "nonzero": -0.25}[reset],
                   surrogate_function=sg, detach_reset=detach, step_mode="m", backend="torch",
                   store_v_seq=True)
    if family == "if":
        return neuron.IFNode(**options)
    if family == "lif":
        return neuron.LIFNode(tau=TAU, decay_input=decay, **options)
    return neuron.ParametricLIFNode(init_tau=TAU, decay_input=decay, **options)


def numbers(data):
    return ",".join(format(x, ".17g") for x in data.detach().flatten().tolist())


def reference(dtype, family, reset, sg, detach, decay):
    torch.set_default_dtype(dtype)
    model = cell(family, reset, sg, detach, decay)
    x = torch.tensor(X, requires_grad=True)
    initial = torch.tensor(V0, requires_grad=True)
    ds, dv = torch.tensor(DS), torch.tensor(DV)
    model.v = initial
    spikes = model(x)
    trace = model.v_seq
    loss = (spikes * ds).sum() + (model.v * dv).sum()
    loss.backward()
    expected = [spikes, trace, x.grad, initial.grad]
    if family == "plif":
        tau = torch.tensor(TAU, requires_grad=True)
        parameterized = cell(family, reset, sg, detach, decay)
        parameterized.v = initial.detach()
        output = torch.func.functional_call(parameterized, {"w": -(tau - 1.0).log()}, x.detach())
        tau_grad, = torch.autograd.grad((output * ds).sum() + (parameterized.v * dv).sum(), tau)
        expected.extend([model.w.grad, tau_grad])
        torch.optim.SGD(model.parameters(), lr=LR).step()
        model.reset()
        model.v = initial.detach()
        with torch.no_grad():
            updated = model(x)
        expected.extend([model.w, updated, model.v_seq])
    label = "f64" if dtype == torch.float64 else "f32"
    key = "/".join([label, family, reset, sg, str(int(detach)), str(int(decay))])
    return [key, *(numbers(t) for t in expected)]


def hessian_vector(sg, reset, detach, decay):
    torch.set_default_dtype(torch.float64)
    model = cell("plif", reset, sg, detach, decay)
    x = torch.tensor(X, requires_grad=True)
    initial = torch.tensor(V0, requires_grad=True)
    model.v = initial
    ds, dv = torch.tensor(DS), torch.tensor(DV)
    spikes = model(x)
    leaves = (x, initial, model.w)
    dx, d_initial, dw = torch.autograd.grad((spikes * ds).sum() + (model.v * dv).sum(),
                                            leaves, create_graph=True)
    direction = (dx * ds).sum() + (d_initial * dv).sum() + dw * 0.3
    return ["hvp/" + sg, *(numbers(t) for t in torch.autograd.grad(direction, leaves))]


def leak_boundary(label, dtype, reset, decay):
    tau = 3.0 if label == "f64" else 2.3
    if reset == "nonzero":
        values = {
            ("f64", True): (1.53125, 0.3125, 0.6354166666666667),
            ("f32", True): (0.65625, 0.0625, 0.21195653080940247),
            ("f64", False): (0.0, 0.0625, -0.04166666666666666),
            ("f32", False): (0.0, 0.25, 0.03260870277881622),
        }
    else:
        values = {
            ("f64", True): (0.3125, 0.0, 0.10416666666666667),
            ("f32", True): (0.0625, 0.0, 0.02717391401529312),
            ("f64", False): (0.0, 0.3125, 0.20833333333333337),
            ("f32", False): (0.0, 0.4375, 0.24728260934352875),
        }
    x, v, threshold = values[label, decay]
    x = torch.tensor([[x]], dtype=dtype, requires_grad=True)
    v = torch.tensor([v], dtype=dtype, requires_grad=True)
    options = dict(tau=tau, v_reset={"soft": None, "zero": 0., "nonzero": -0.25}[reset],
                   decay_input=decay, v_threshold=threshold, step_mode="m", backend="torch")
    train = neuron.LIFNode(**options)
    train.v = v
    spikes = train(x)
    dx, d_initial = torch.autograd.grad((spikes + train.v * 0.25).sum(), (x, v))
    eval_node = neuron.LIFNode(**options).eval()
    eval_node.v = v.detach()
    with torch.no_grad():
        eval_spikes = eval_node(x)
    assert torch.equal(eval_spikes, spikes) == (reset != "zero" or decay)
    row = [spikes, train.v, dx, d_initial, eval_spikes, eval_node.v]
    return [f"leak/{label}/{reset}/{int(decay)}", repr(tau), numbers(x), numbers(v), repr(threshold),
            *(numbers(t) for t in row)]


def main():
    if version("spikingjelly") != "0.0.0.0.14" or torch.__version__.split("+")[0] != "2.14.0":
        raise RuntimeError("Fixture requires spikingjelly==0.0.0.0.14 and torch==2.14.0")
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    rows = [["# Generated by tools/generate_snn_reference.py using SpikingJelly 0.0.0.0.14 and PyTorch 2.14.0 on CPU"],
            ["# Case fields: spikes, membrane trace, input gradient, initial voltage gradient; PLIF also has w gradient, tau gradient, updated w, updated spikes, updated trace"]]
    rows += [[k, numbers(torch.tensor(v))] for k, v in [("x", X), ("v0", V0), ("ds", DS), ("dv", DV)]]
    for label, dtype, delta in [("f16", torch.float16, 2.0**-12), ("bf16", torch.bfloat16, 2.0**-10),
                                ("f32", torch.float32, 2.0**-27), ("f64", torch.float64, 2.0**-27)]:
        threshold = 1.0 + delta
        one = torch.tensor(1.0, dtype=dtype)
        low = torch.nextafter(one, torch.zeros_like(one))
        high = torch.nextafter(one, torch.full_like(one, 2.0))
        x = torch.stack([low, one, high]).unsqueeze(0)
        model = neuron.IFNode(v_threshold=threshold, step_mode="m", backend="torch")
        spikes = model(x)
        voltage = model.v
        model.reset()
        model.eval()
        assert torch.equal(model(x), spikes) and torch.equal(model.v, voltage)
        rows.append(["threshold/" + label, repr(threshold), numbers(x), numbers(spikes), numbers(voltage)])
    for name, fn in [("sigmoid", surrogate.Sigmoid(alpha=3.5)), ("atan", surrogate.ATan(alpha=1.7))]:
        value = torch.tensor([-3.0, -0.125, 0.0, 0.125, 3.0], requires_grad=True)
        spike = fn(value)
        grad, = torch.autograd.grad(spike.sum(), value, create_graph=True)
        second, = torch.autograd.grad(grad.sum(), value)
        rows.append(["surrogate/" + name, numbers(value), numbers(spike), numbers(grad), numbers(second)])
    for family, reset, sg, detach in itertools.product(
            ["if", "lif", "plif"], ["soft", "zero", "nonzero"], ["sigmoid", "atan"], [False, True]):
        for decay in ([False] if family == "if" else [False, True]):
            rows.append(reference(torch.float64, family, reset, sg, detach, decay))
    for args in [("if", "soft", "atan", True, False), ("lif", "zero", "sigmoid", False, False),
                 ("plif", "nonzero", "atan", False, True)]:
        rows.append(reference(torch.float32, *args))
    rows.append(hessian_vector("sigmoid", "soft", True, False))
    rows.append(hessian_vector("atan", "nonzero", False, True))
    for label, dtype in [("f32", torch.float32), ("f64", torch.float64)]:
        for reset, decay in itertools.product(["zero", "soft", "nonzero"], [False, True]):
            rows.append(leak_boundary(label, dtype, reset, decay))
    for label, dtype in [("f16", torch.float16), ("bf16", torch.bfloat16), ("f32", torch.float32)]:
        for sign in [1.0, -1.0]:
            for train in [False, True]:
                node = neuron.IFNode(v_reset=sign * 1e40, step_mode="m", backend="torch").train(train)
                try:
                    node(torch.ones(1, 2, dtype=dtype))
                except RuntimeError as error:
                    if "overflow" not in str(error):
                        raise
                else:
                    raise AssertionError("expected initial voltage overflow")
        rows.append(["overflow/" + label, "-1e40,1e40"])
    TARGET.write_bytes(("\n".join("\t".join(row) for row in rows) + "\n").encode("ascii"))


if __name__ == "__main__":
    main()
