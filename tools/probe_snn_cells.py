"""Regenerate CPU behavior fixtures directly from SpikingJelly 2.1.0 and PyTorch."""
from importlib.metadata import version
from pathlib import Path
import torch
from spikingjelly.activation_based import neuron as n, surrogate as s


def values(t):
    return ",".join(format(v, ".17g") for v in t.detach().flatten().tolist())


def probe():
    if version("spikingjelly") != "2.1.0":
        raise RuntimeError("expected SpikingJelly 2.1.0")
    data = torch.tensor([[.5, -.75, 1.], [.5, -.25, .125], [1.5, 2., -1.25],
                         [-1., .125, 2.25], [.25, -1., .5]], dtype=torch.double)
    yield ["drive", data]
    seed = torch.arange(1, 16, dtype=torch.double).view_as(data) / 16.
    cells = {
        name: getattr(n, name + "Node") for name in [
            "IF", "LIF", "ParametricLIF", "HalfThresholdIF", "ActivationAwareIF",
            "TernaryIF", "TernaryLIF", "CUBALIF", "ComplementaryLIF", "KLIF", "ILIF",
            "RAF", "QIF", "EIF", "Izhikevich",
        ]
    }
    cells["LIAF"] = lambda: n.LIAFNode(torch.tanh, True)
    cells["aware"] = lambda: n.ActivationAwareIFNode(
        torch.tensor([.5, .75, 1.]), torch.tensor([.125, -.25, 0.]), channel_dim=0)
    cells["adaptive"] = lambda: n.IzhikevichNode(
        tau=2.5, v_reset=None, v_rest=-.25, w_rest=.25, tau_w=3., a=.125, b=.25,
        v_threshold=.75, detach_reset=True)
    for name, make in cells.items():
        for training in [True, False]:
            cell = make().double().train(training)
            cell.step_mode = "m"
            x = data.clone().requires_grad_()
            y = cell(x)
            if y.requires_grad:
                dx, = torch.autograd.grad(y, x, seed)
            else:
                dx = torch.zeros_like(x)
            yield [f"cell/{name}/{int(training)}", y, dx, torch.tensor([int(y.requires_grad)])]
            if training and name in ("Izhikevich", "adaptive"):
                cell.reset()
                cell.step_mode = "s"
                v, w = [], []
                for frame in x:
                    cell(frame)
                    v.append(cell.v)
                    w.append(cell.w)
                v, w = torch.stack(v), torch.stack(w)
                dx, = torch.autograd.grad(v + .25 * w, x, seed)
                yield ["trace/" + name, v, w, dx]
    for family in ("IF", "LIF"):
        for decode in ("max-mem", "max-abs-mem", "mean-mem", "last-mem"):
            x = data.clone().requires_grad_()
            y = getattr(n, "NonSpiking" + family + "Node")(decode=decode)(x)
            dx, = torch.autograd.grad(y.sum(), x)
            yield [f"decode/{family}/{decode}", y, dx]

    points = torch.tensor([-4., -1., -.5, -.125, 0., .125, .5, 1., 4.], dtype=torch.double)
    yield ["points", points]
    for name in ["PiecewiseQuadratic", "PiecewiseExp", "Sigmoid", "SoftSign", "ATan",
                 "NonzeroSignLogAbs", "Erf", "PiecewiseLeakyReLU", "SquarewaveFourierSeries",
                 "S2NN", "QPseudoSpike", "LeakyKReLU", "LogTailedReLU", "DeterministicPass",
                 "Rect", "SuperSpike", "FakeNumericalGradient"]:
        for hard in [True, False]:
            if not hard and name in ("SuperSpike", "FakeNumericalGradient"):
                continue
            rule = getattr(s, name)() if hard else getattr(s, name)(spiking=False)
            x = points.clone().requires_grad_()
            y = rule(x)
            dx, = torch.autograd.grad(y.sum(), x)
            yield [f"rule/{name}/{int(hard)}", y, dx]
    for dtype in [torch.float16, torch.bfloat16, torch.float32]:
        for name, sg in [("rect", s.Rect(alpha=5./7.)), ("leaky", s.PiecewiseLeakyReLU(w=.7))]:
            x = torch.tensor([-.7, -.625, .625, .7], dtype=dtype, requires_grad=True)
            dx, = torch.autograd.grad(sg(x).sum(), x)
            yield [f"window/{name}/{dtype}", x, dx]


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "tests/fixtures/snn_spikingjelly_cells.tsv"
    rows = ["\t".join([name, *map(values, tensors)]) for name, *tensors in probe()]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} SpikingJelly CPU probes to {path}")
