"""CPU PyTorch reference for the continuous ionic and bursting cells.

HH kinetics: https://github.com/neuronsimulator/nrn/blob/master/src/nrnoc/hh.mod
Wang–Buzsáki: https://www.cns.nyu.edu/wanglab/publications/pdf/wang_buzaski1996.pdf#page=2
Morris–Lecar: https://mathworld.wolfram.com/Morris-LecarModel.html
Three-state model: https://models.physiomeproject.org/e/3c/morris_1981.cellml/@@cellml_codegen/Python
Hindmarsh–Rose: https://doi.org/10.1098/rspb.1984.0024
"""
from pathlib import Path

import torch


OUTPUT = Path(__file__).resolve().parents[1] / "tests/fixtures/snn_ionic.tsv"
MODELS = {
    # frame duration, current, trajectory length, surrogate slope
    "hh": (0.025, 10., 1200, 0.3),
    "wb": (0.02, 3., 1500, 0.3),
    "ml": (0.05, 120., 2000, 0.3),
    "ml_full": (0.025, 540., 2600, 0.3),
    "hr": (0.02, 3.25, 2400, 1.7),
}


def rates(v, wb):
    a_m = (v + (35 if wb else 40)) / 10.
    a_n = (v + (34 if wb else 55)) / 10.
    return (
        -a_m / torch.expm1(-a_m), 4 * torch.exp(-(v + (60 if wb else 65)) / 18),
        0.07 * torch.exp(-(v + (58 if wb else 65)) / 20), torch.sigmoid((v + (28 if wb else 35)) / 10),
        -0.1 * a_n / torch.expm1(-a_n), 0.125 * torch.exp(-(v + (44 if wb else 65)) / 80),
    )


def initial(model):
    if model == "ml_full":
        return torch.tensor([-50., 0.1, 0.1])
    if model == "hr":
        return torch.tensor([-1.6, -11.8, 0.])
    if model == "ml":
        return torch.tensor([-60., torch.sigmoid(torch.tensor(-124. / 30.))])
    v = torch.tensor(-65.)
    am, bm, ah, bh, an, bn = rates(v, model == "wb")
    gates = [ah / (ah + bh), an / (an + bn)]
    return torch.stack([v, *gates] if model == "wb" else [v, am / (am + bm), *gates])


def rhs(model, state, current):
    v = state[0]
    if model == "ml_full":
        m, n = state[1:]
        dv = (current + 4. * m * (100. - v) + 8. * n * (-70. - v) + 2. * (-50. - v)) / 20.
        dm = (torch.sigmoid(v / 7.5) - m) * torch.cosh(v / 30.)
        dn = (torch.sigmoid((v - 10.) / 5.) - n) * torch.cosh((v - 10.) / 20.) / 10.
        return torch.stack([dv, dm, dn])
    if model == "ml":
        w = state[1]
        m_inf = torch.sigmoid((v + 1.2) / 9.)
        w_inf = torch.sigmoid((v - 2.) / 15.)
        tau_w = 25. / torch.cosh((v - 2.) / 60.)
        calcium = 4.4 * m_inf * (120. - v)
        dv = (current + calcium + 8. * w * (-84. - v) + 2. * (-60. - v)) / 20.
        return torch.stack([dv, (w_inf - w) / tau_w])
    if model == "hr":
        y, z = state[1:]
        return torch.stack([y + v**2 * (3. - v) + current - z,
                            1. - 5. * v**2 - y, 0.006 * (4. * (v + 1.6) - z)])
    wb = model == "wb"
    am, bm, ah, bh, an, bn = rates(v, wb)
    h, n = state[-2:]
    dh, dn = ah - h * (ah + bh), an - n * (an + bn)
    if wb:
        m = am / (am + bm)
        dv = current + 35. * m**3 * h * (55. - v) + 9. * n**4 * (-90. - v) + 0.1 * (-65. - v)
        return torch.stack([dv, 5. * dh, 5. * dn])
    m = state[1]
    dv = current + 120. * m**3 * h * (50. - v) + 36. * n**4 * (-77. - v) + 0.3 * (-54.387 - v)
    return torch.stack([dv, am - m * (am + bm), dh, dn])


def integrate(model, state, current, solver, dt):
    def velocity(y):
        return rhs(model, y, current) * dt

    k1 = velocity(state)
    if solver == "euler":
        return state + k1
    k2 = velocity(state + 0.5 * k1)
    if solver == "midpoint":
        return state + k2
    k3 = velocity(state + 0.5 * k2)
    k4 = velocity(state + k3)
    return state + (k1 + k4 + 2 * (k2 + k3)) / 6


def trajectory(model):
    dt, current, length, _ = MODELS[model]
    y = initial(model)
    history = [y]
    spikes = []
    period, active = (1600, 400) if model == "ml_full" else (length, length)
    for frame in range(length):
        drive = current if frame % period < active else 0.
        next_y = integrate(model, y, drive, "rk4", dt)
        if y[0] < 0 <= next_y[0]:
            spikes.append(frame)
        y = next_y
        history.append(y)
    assert len(spikes) >= 2, (model, spikes)
    sample = sorted({1, 3, 10, 20, length, *range(100, length, 100),
                     *(i + offset for i in spikes for offset in (0, 1, 2))})
    return [torch.tensor([length, current, period, active]), torch.tensor(spikes), torch.tensor(sample),
            torch.stack([history[k] for k in sample])], history[spikes[0] - 5]


def train(model, start, solver, substeps):
    dt, level, _, alpha = MODELS[model]

    def fire(x):
        smooth = torch.sigmoid(alpha * x)
        return (x >= 0.).double() + (smooth - smooth.detach())

    x = (level + (torch.arange(24).reshape(12, 2) % 5 - 2) * 0.03125).requires_grad_()
    initial_y = start[:, None].repeat(1, 2).requires_grad_()
    weight = torch.tensor([0.875, 1.125], requires_grad=True)
    state = initial_y
    spikes = []
    for input_frame in x * weight:
        count = 0.
        for _ in range(substeps):
            new = integrate(model, state, input_frame, solver, dt / substeps)
            count = count + (1. - fire(state[0])) * fire(new[0])
            state = new
        spikes.append(count)
    spikes = torch.stack(spikes)
    assert spikes.sum() > 0.
    ds = (torch.arange(24).reshape(12, 2) % 7 - 3) / 8.
    dy = (torch.arange(state.numel()).reshape(state.shape) + 1) / 64.
    loss = (spikes * ds).sum() + (state * dy).sum()
    loss.backward()
    torch.optim.SGD([weight], lr=0.125).step()
    return [x, initial_y, ds, dy, spikes, state, x.grad, initial_y.grad, weight.grad, weight]


def numbers(t):
    assert torch.isfinite(t).all()
    return ",".join(f"{v:.17g}" for v in t.detach().flatten().tolist())


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    rows = [f"# Torch {torch.__version__} CPU float64, tools/generate_snn_ionic.py",
            "# Trace: [length,current,period,active], zero-based firing frames, completed steps, selected states",
            "# Train: input, initial state, spike/state seeds, spikes, final state, dx, dy0, dw, SGD weights"]
    for name in MODELS:
        trace, near_crossing = trajectory(name)
        rows.append("\t".join([name, *map(numbers, trace)]))
        for method, count in [("euler", 3), ("midpoint", 2), ("rk4", 1)]:
            result = train(name, near_crossing, method, count)
            rows.append("\t".join([f"{name}/{method}", *map(numbers, result)]))
    OUTPUT.write_bytes(("\n".join(rows) + "\n").encode("ascii"))
