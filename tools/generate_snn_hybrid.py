"""Generate independent CPU traces, BPTT, mixed HVP and SGD references."""
from importlib.metadata import version
from math import sqrt
from pathlib import Path

import torch
from spikingjelly.activation_based import neuron, surrogate


def data(family):
    steps = torch.arange(14).reshape(7, 2)
    if family == "adex":
        return 900. + 23. * steps, [[-41.2, -51.], [22., 4.]]
    if family == "izhikevich":
        return 6. + 0.75 * steps, [[28., -45.], [-10., -12.5]]
    if family == "ifb":
        return 7. + 0.25 * steps, [[-35.3, -60.15], [0.8, 0.7]]
    events = torch.stack([800. - 37. * steps, 22. * (steps % 3 == 0),
                          17. * (steps % 4 == 1)], dim=-1)
    return events, [[-56., -66.], [40., 1.5], [0., 3.]]


def rhs(family, y, current):
    v, q = y[:2]
    if family == "adex":
        v = torch.clamp_max(v, -40.4)
        dv = (30. * (-70.6 - v) + 60. * torch.exp((v + 50.4) / 2.) - q + current) / 281.
        dq = (4. * (v + 70.6) - q) / 144.
    elif family == "izhikevich":
        dv, dq = 0.04 * v.square() + 5. * v + 140. - q + current, 0.02 * (0.2 * v - q)
    elif family == "ifb":
        activated = v > -60.
        dv = (current - 0.035 * (v + 65.) - 0.07 * activated * q * (v - 120.)) / 2.
        dq = torch.where(activated, -q / 20., (1. - q) / 100.)
    else:
        dv = (current - (v + 70.) * (250. / 15.) - q * v - y[2] * (v + 85.)) / 250.
        return torch.stack([dv, -q / 0.2, -y[2] / 2.])
    return torch.stack([dv, dq])


def step(family, method, state, drive, dt):
    slope = rhs(family, state, drive)
    if method == "euler":
        return state + dt * slope
    mid = rhs(family, state + 0.5 * dt * slope, drive)
    if method == "midpoint":
        return state + dt * mid
    mid2 = rhs(family, state + 0.5 * dt * mid, drive)
    end = rhs(family, state + dt * mid2, drive)
    return state + dt / 6. * (slope + 2. * mid + 2. * mid2 + end)


def spikingjelly_izhikevich(drive, initial, sg):
    # Factor the cortical polynomial into a0*(v-v_rest)*(v-v_c).
    # The transformed recovery variable is w=u-b*v_rest.
    rest, critical = [(-5. + s * sqrt(2.6)) / 0.08 for s in (-1., 1.)]
    cell = neuron.IzhikevichNode(tau=10., a0=0.04, v_rest=rest, v_c=critical,
                                 tau_w=500., a=0.2, b=8., v_reset=-65.,
                                 v_threshold=30., surrogate_function=sg, backend="torch")
    cell.v, cell.w = initial[0], initial[1] - 0.2 * rest
    spikes, states = [], []
    for frame in drive:
        spikes.append(cell(frame - 0.2 * rest))
        states.append(torch.stack([cell.v, cell.w + 0.2 * rest]))
    return torch.stack(spikes), torch.stack(states, dim=1)


def simulate(family, method, drive, initial):
    sg = surrogate.ATan(alpha=0.25)
    if method == "spikingjelly":
        return spikingjelly_izhikevich(drive, initial, sg)
    peak, reset, increment = {
        "adex": (-40.4, -70.6, 80.5),
        "izhikevich": (30., -65., 8.),
        "ifb": (-35., -50., 0.),
        "conductance": (-55., -70., 0.),
    }[family]
    substeps = 2 if method == "midpoint" else 1
    spikes, states = [], []
    state = torch.stack(initial)
    for frame in drive:
        if family == "conductance":
            current, excitatory, inhibitory = frame.unbind(-1)
            state = state + torch.stack([torch.zeros_like(current), excitatory, inhibitory])
        else:
            current = frame
        count = torch.zeros_like(current)
        for _ in range(substeps):
            y = step(family, method, state, current, 0.1 / substeps)
            spike = sg(y[0] - peak)
            gate = spike.detach() if method == "midpoint" else spike
            if method == "midpoint":
                v = y[0] - gate * (peak - reset)
            else:
                v = (1. - gate) * y[0] + gate * reset
            state = torch.stack([v, y[1] + gate * increment, *y[2:]])
            count = count + spike
        spikes.append(count)
        states.append(state)
    return torch.stack(spikes), torch.stack(states, dim=1)


def reference(family, method):
    values, state = data(family)
    x = values.requires_grad_()
    initial = [torch.tensor(row, requires_grad=True) for row in state]
    gain = torch.nn.Parameter(torch.tensor(1.))
    spikes, trajectories = simulate(family, method, x * gain, initial)
    assert spikes.sum() > 0
    loss = spikes.sum() + sum(y.sum() * ((j+1)*0.001) for j, y in enumerate(trajectories))
    inputs = (x, *initial, gain)
    curvature = method == "euler"
    gradients = torch.autograd.grad(loss, inputs, create_graph=curvature)
    hvp = []
    if curvature:
        direction = sum(g.sum() * (0.125 * (j+1)) for j, g in enumerate(gradients))
        hvp = torch.autograd.grad(direction, inputs)
    gain.grad = gradients[-1].detach()
    torch.optim.SGD([gain], lr=0.01).step()
    tensors = (x, *initial, spikes, *trajectories, *gradients, gain, *hvp)
    assert all(t.isfinite().all() for t in tensors)
    return "\t".join([f"{family}/{method}", *[",".join(map(repr, t.detach().flatten().tolist())) for t in tensors]])


def main():
    if version("spikingjelly") != "0.0.0.0.14" or torch.__version__.split("+")[0] != "2.14.0":
        raise RuntimeError("Expected spikingjelly 0.0.0.0.14 and torch 2.14.0")
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    lines = ["# PyTorch 2.14.0 CPU / SpikingJelly 0.0.0.0.14, tools/generate_snn_hybrid.py",
             "# drive, initial states, spikes, post-reset trajectories, gradients of drive/initial states/gain, SGD gain, optional mixed HVP"]
    for name in ("adex", "izhikevich", "ifb", "conductance"):
        for method in ("euler", "midpoint", "rk4"):
            lines.append(reference(name, method))
    lines.append(reference("izhikevich", "spikingjelly"))
    destination = Path(__file__).resolve().parents[1] / "tests/fixtures/snn_hybrid.tsv"
    destination.write_bytes(("\n".join(lines) + "\n").encode("ascii"))


if __name__ == "__main__":
    main()
