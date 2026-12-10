"""Generate GRU/LSTM CPU fixtures using native PyTorch modules, including packed input."""
from math import prod
from pathlib import Path

import torch
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

torch.set_num_threads(1)
torch.backends.mkldnn.enabled = False  # Second derivatives through the reference LSTM.
rows = [f"# PyTorch {torch.__version__}, CPU single thread, oneDNN off"]


def values(shape, seed, dtype):
    flat = [((i * 7 + seed * 13) % 41 - 20) / 32 for i in range(prod(shape))]
    return torch.tensor(flat, dtype=dtype).reshape(shape)


def emit(name, value):
    rows.append(name + "|" + ",".join(f"{n:.17g}" for n in value.detach().flatten().tolist()))


def check(case, outputs, args):
    loss = 0
    for i, y in enumerate(outputs):
        emit(f"{case}.output{i}", y)
        loss += y.square().sum() / (i + 1)
    derivatives = torch.autograd.grad(loss, args, create_graph=True)
    dot = 0
    for i, g in enumerate(derivatives):
        emit(f"{case}.grad{i}", g)
        dot += (g * values(g.shape, i + 3, g.dtype)).sum()
    for i, h in enumerate(torch.autograd.grad(dot, args)):
        emit(f"{case}.hvp{i}", h)


def fixture(kind, layout, bias, dtype, amp=None, initial=True):
    name = f"{kind}.{layout}.{int(bias)}.{str(dtype).split('.')[-1]}"
    cell = layout in ("single", "batch")
    proj = 2 if kind == "proj" else 0
    lstm = kind != "gru"
    # Projected standalone cells use a native projected sequence of length one.
    native_cell = cell and not proj
    opts = {"input_size": 2, "hidden_size": 3, "bias": bias, "dtype": dtype}
    layers = 1 if cell else 2
    dirs = 1 if cell else 2
    if native_cell:
        model = (torch.nn.LSTMCell if lstm else torch.nn.GRUCell)(**opts)
    else:
        if lstm:
            opts["proj_size"] = proj
        model = (torch.nn.LSTM if lstm else torch.nn.GRU)(
            **opts, num_layers=layers, bidirectional=dirs == 2, batch_first=True
        )
    params = []
    keys = ["weight_ih"] + (["bias_ih"] if bias else []) + ["weight_hh"] + (["bias_hh"] if bias else []) + (["weight_hr"] if proj else [])
    with torch.no_grad():
        for layer in range(layers):
            for direction in range(dirs):
                suffix = "" if native_cell else f"_l{layer}" + ("_reverse" if direction else "")
                for key in keys:
                    p = getattr(model, key + suffix)
                    p.copy_(values(p.shape, len(params) + 5, dtype))
                    params.append(p)
    x_prefix = {"single": (), "batch": (2,), "dense": (3,), "packed": (2, 3)}[layout]
    h_prefix = x_prefix if cell else ((4, 2) if layout == "packed" else (4,))
    x = values(x_prefix + (2,), 0, dtype).requires_grad_()
    h = values(h_prefix + (proj or 3,), 1, dtype).requires_grad_()
    c = values(h_prefix + (3,), 2, dtype).requires_grad_() if lstm else None
    args = [x, h] + ([c] if lstm else [])
    if cell and proj:
        # [B?, F] -> [B, T=1, F] and [B?, H] -> [1, B, H].
        _, (last, mem) = model(x.reshape(-1, 1, 2), (h.reshape(1, -1, proj), c.reshape(1, -1, 3)))
        _, (zero_h, zero_c) = model(x.reshape(-1, 1, 2))
        outputs = [last.reshape_as(h), mem.reshape_as(c)]
        zero = [zero_h.reshape_as(h), zero_c.reshape_as(c)]
    elif native_cell:
        y = model(x, (h, c) if lstm else h)
        outputs = list(y) if lstm else [y]
        no_state = model(x)
        zero = list(no_state) if lstm else [no_state]
    else:
        payload = pack_padded_sequence(x, [1, 3], batch_first=True, enforce_sorted=False) if layout == "packed" else x
        state = ((h, c) if lstm else h) if initial else None
        with torch.autocast("cpu", enabled=amp is not None, dtype=amp or torch.bfloat16):
            y, last = model(payload, state)
        if not initial:
            args = [x]
        if layout == "packed":
            y = pad_packed_sequence(y, batch_first=True)[0]
        outputs = [y] + (list(last) if lstm else [last])
        zero = []
    for i, z in enumerate(zero):
        emit(f"{name}.zero{i}", z)
    if amp is None:
        check(name, outputs, args + params)
    else:
        name += f".{str(amp).split('.')[-1]}.{int(initial)}"
        assert [y.dtype for y in outputs] == [amp, amp, torch.float32]
        loss = 0
        for i, y in enumerate(outputs):
            emit(f"{name}.output{i}", y)
            loss += y.float().square().sum() / (i + 1)
        for i, g in enumerate(torch.autograd.grad(loss, args + params)):
            emit(f"{name}.grad{i}", g)


for dt in (torch.float32, torch.float64):
    for family in ("gru", "lstm", "proj"):
        for layout in ("single", "batch"):
            for bias in (False, True):
                fixture(family, layout, bias, dt)
        for layout in ("dense", "packed"):
            fixture(family, layout, False, dt)

for amp in (torch.bfloat16, torch.float16):
    for layout in ("dense", "packed"):
        for initial in (True, False):
            fixture("proj", layout, False, torch.float32, amp, initial)

path = Path(__file__).resolve().parents[1] / "tests/fixtures/gated_recurrent_cpu.txt"
path.write_text("\n".join(rows) + "\n", encoding="utf-8")
print(f"{len(rows) - 1} arrays, PyTorch {torch.__version__}")
