"""Development-only PyTorch CPU oracle for projected LSTM and stateful norms."""
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
lines = [f"# torch={torch.__version__}; device=cpu; dtype=f64; threads=1; explicit weights"]

def values(n, offset=0):
    return torch.sin(torch.arange(n) * 0.13 + offset * 0.37) * 0.4

def save(name, x):
    lines.append(name + "=" + ",".join(format(v, ".17g") for v in x.detach().reshape(-1).tolist()))

for packed in (False, True):
    name = "projection.packed" if packed else "projection.full"
    model = nn.LSTM(2, 3, proj_size=2, num_layers=2, bidirectional=True, batch_first=True)
    ordered = []
    for layer in range(2):
        for direction in range(2):
            suffix = f"_l{layer}" + ("_reverse" if direction else "")
            ordered += [getattr(model, prefix + suffix) for prefix in
                        ["weight_ih", "bias_ih", "weight_hh", "bias_hh", "weight_hr"]]
    with torch.no_grad():
        for i, p in enumerate(ordered):
            p.copy_(values(p.numel(), i).reshape(p.shape))
    x = values(30).reshape(3, 5, 2).requires_grad_()
    h0 = values(24, 2).reshape(4, 3, 2).requires_grad_()
    c0 = values(36, 4).reshape(4, 3, 3).requires_grad_()
    source = pack_padded_sequence(x, [2, 4, 1], batch_first=True, enforce_sorted=False) if packed else x
    output, (hn, cn) = model(source, (h0, c0))
    out = output.data if packed else output
    save(name + ".output", out)
    if packed:
        save(name + ".padded", pad_packed_sequence(output, batch_first=True, total_length=5)[0])
    save(name + ".hidden", hn)
    save(name + ".cell", cn)
    (out.square().sum() + 0.2 * hn.square().sum() + 0.3 * cn.square().sum()).backward()
    save(name + ".input_grad", x.grad)
    save(name + ".hidden_grad", h0.grad)
    save(name + ".cell_grad", c0.grad)
    for i, p in enumerate(ordered):
        save(name + f".parameter_grad.{i}", p.grad)

def norm_loss(output):
    return output.square().sum() + 0.2 * (output * values(output.numel(), 3).reshape(output.shape)).sum()

def norm_fixture(name, model, spatial):
    with torch.no_grad():
        model.weight.copy_(torch.tensor([0.7, 1.3]))
        model.bias.copy_(torch.tensor([-0.2, 0.4]))
    for batch, offset in ((2, 0), (3, 7)):
        model.zero_grad()
        shape = (batch, 2, *spatial)
        x = values(torch.Size(shape).numel(), offset).reshape(shape).requires_grad_()
        prefix = name + f".train{batch}"
        out = model(x)
        save(prefix + ".output", out)
        norm_loss(out).backward()
        save(prefix + ".input_grad", x.grad)
        save(prefix + ".weight_grad", model.weight.grad)
        save(prefix + ".bias_grad", model.bias.grad)
        save(prefix + ".running_mean", model.running_mean)
        save(prefix + ".running_var", model.running_var)
        save(prefix + ".counter", model.num_batches_tracked)
    model.zero_grad()
    model.eval()
    shape = (2, 2, *spatial)
    x = values(torch.Size(shape).numel(), 3).reshape(shape).requires_grad_()
    out = model(x)
    save(name + ".eval.output", out)
    norm_loss(out).backward()
    save(name + ".eval.input_grad", x.grad)
    save(name + ".eval.weight_grad", model.weight.grad)
    save(name + ".eval.bias_grad", model.bias.grad)
    if name.startswith("instance"):
        save(name + ".unbatched", model(x.detach()[0]))

norm_fixture("batch", nn.BatchNorm1d(2, eps=1e-5, momentum=None), (3,))
for dimensions, spatial in ((1, (3,)), (2, (2, 3)), (3, (2, 2, 2))):
    cls = getattr(nn, f"InstanceNorm{dimensions}d")
    norm_fixture(f"instance{dimensions}", cls(2, eps=1e-5, affine=True,
                 track_running_stats=True, momentum=0.25), spatial)

path = Path(__file__).with_name("fixtures") / "projection_norm_cpu.txt"
path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Generated {len(lines) - 1} projection/norm CPU arrays with PyTorch {torch.__version__}")
