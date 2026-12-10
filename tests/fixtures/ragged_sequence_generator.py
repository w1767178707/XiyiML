"""Generate native CPU references for sample-major jagged storage and trainable padding."""
from pathlib import Path
import torch
from torch.nn.utils.rnn import pack_sequence, pad_sequence

torch.set_num_threads(1)
lines = [f"# torch {torch.__version__} jagged/unbind, RNN and where"]


def record(name, x):
    lines.append(name + "=" + ",".join(format(v, ".17g") for v in x.detach().flatten().tolist()))


data = torch.arange(12, dtype=torch.float64).reshape(2, 6).T.div(8).sub(0.4).detach().requires_grad_()
offsets = torch.tensor([0, 2, 2, 5, 6])
lengths = offsets.diff()
nested = torch.nested.nested_tensor_from_jagged(data.detach(), offsets)
samples = data.split(lengths.tolist())
for view, sample in zip(nested.unbind(), samples):
    torch.testing.assert_close(view, sample)
fill = torch.tensor(-0.625, dtype=data.dtype, requires_grad=True)
for side in ["left", "right"]:
    zero = pad_sequence(samples, batch_first=True, padding_side=side)
    extra = zero.new_zeros((4, 1, 2))
    zero = torch.cat((extra, zero) if side == "left" else (zero, extra), dim=1)
    times = torch.arange(4)[None, :]
    mask = times < (4 - lengths[:, None]) if side == "left" else times >= lengths[:, None]
    y = torch.where(mask[..., None], fill, zero)
    record(f"{side}.padded", y)
    weights = torch.arange(1, y.numel() + 1, dtype=y.dtype).reshape_as(y) / 8
    d = torch.autograd.grad((y.square() * weights).sum(), (data, fill), create_graph=True, retain_graph=True)
    record(f"{side}.dx", d[0])
    record(f"{side}.dfill", d[1])
    h = torch.autograd.grad(d[0].sum() + d[1], (data, fill), retain_graph=True)
    record(f"{side}.hx", h[0])
    record(f"{side}.hfill", h[1])
packed = pack_sequence([sample for sample in samples if len(sample)], enforce_sorted=False)
record("packed.data", packed.data)
record("packed.batch_sizes", packed.batch_sizes)
record("packed.sorted_indices", packed.sorted_indices)
Path(__file__).with_name("ragged_sequence_cpu.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
