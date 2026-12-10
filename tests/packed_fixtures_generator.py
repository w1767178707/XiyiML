"""Development-only PyTorch CPU oracle for packed/variable-length sequences."""
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
lines = [f"# torch={torch.__version__}; device=cpu; dtype=f64; threads=1; explicit weights"]

def values(n, offset=0):
    return torch.sin(torch.arange(n) * 0.13 + offset * 0.37) * 0.4

def save(name, x):
    lines.append(name + "=" + ",".join(format(v, ".17g") for v in x.detach().reshape(-1).tolist()))

lengths = [2, 4, 3]
x = values(30).reshape(3, 5, 2).requires_grad_()
packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
save("pack.data", packed.data)
padded, actual_lengths = pad_packed_sequence(packed, batch_first=True, padding_value=-0.7, total_length=6)
save("pack.padded", padded)
padded.square().sum().backward()
save("pack.input_grad", x.grad)
sequences = [values(n * 2, i).reshape(n, 2) for i, n in enumerate(lengths)]
save("pad.left", pad_sequence(sequences, batch_first=False, padding_value=0.25, padding_side="left"))

for name, cls in [("rnn", nn.RNN), ("gru", nn.GRU), ("lstm", nn.LSTM)]:
    model = cls(2, 3, num_layers=2, bidirectional=True, batch_first=True, dropout=0)
    ordered = []
    for layer in range(2):
        for direction in range(2):
            suffix = f"_l{layer}" + ("_reverse" if direction else "")
            ordered += [getattr(model, prefix + suffix) for prefix in ["weight_ih", "bias_ih", "weight_hh", "bias_hh"]]
    with torch.no_grad():
        for i, p in enumerate(ordered):
            p.copy_(values(p.numel(), i).reshape(p.shape))
    x = values(30).reshape(3, 5, 2).requires_grad_()
    h0 = values(36, 2).reshape(4, 3, 3).requires_grad_()
    c0 = values(36, 4).reshape(4, 3, 3).requires_grad_() if name == "lstm" else None
    packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
    output, state = model(packed, (h0, c0) if c0 is not None else h0)
    hn, cn = state if c0 is not None else (state, None)
    save(name + ".packed", output.data)
    save(name + ".padded", pad_packed_sequence(output, batch_first=True, total_length=5)[0])
    save(name + ".hidden", hn)
    if cn is not None:
        save(name + ".cell", cn)
    objective = output.data.square().sum() + 0.2 * hn.square().sum()
    if cn is not None:
        objective = objective + 0.3 * cn.square().sum()
    objective.backward()
    save(name + ".input_grad", x.grad)
    save(name + ".hidden_grad", h0.grad)
    if cn is not None:
        save(name + ".cell_grad", c0.grad)
    for i, p in enumerate(ordered):
        save(name + f".parameter_grad.{i}", p.grad)

path = Path(__file__).with_name("fixtures") / "packed_cpu.txt"
path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Generated {len(lines) - 1} packed CPU reference arrays with PyTorch {torch.__version__}")
