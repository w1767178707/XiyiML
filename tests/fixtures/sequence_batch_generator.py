"""PyTorch CPU references for variable-length train-time collation and recovery."""
from pathlib import Path

import torch
from torch.nn.utils.rnn import (
    invert_permutation, pack_sequence, pad_sequence, unpack_sequence, unpad_sequence,
)

torch.set_num_threads(1)
lengths = torch.tensor([2, 5, 2, 3])
lines = [f"# PyTorch {torch.__version__}, CPU, F64"]


def record(name, values):
    flat = values.detach().reshape(-1).tolist()
    lines.append(name + "=" + ",".join(str(int(x) if isinstance(x, bool) else x) for x in flat))


samples = [
    (torch.arange(length * 2, dtype=torch.float64).view(2, length).T + 16 * i)
    .requires_grad_()
    for i, length in enumerate(lengths.tolist())
]
packed = pack_sequence(samples, enforce_sorted=False)
record("data", packed.data)
record("sizes", packed.batch_sizes)
record("order", packed.sorted_indices)
record("inverse", invert_permutation(packed.sorted_indices))
recovered = unpack_sequence(packed)
record("last", torch.stack([sample[-1] for sample in recovered]))
unpacked = torch.cat(recovered)
record("unpacked", unpacked)
weights = torch.arange(unpacked.numel(), dtype=torch.float64).reshape_as(unpacked)
((unpacked.square() * weights).sum() + sum(sample[-1].sum() for sample in recovered)).backward()
record("grad", torch.cat([s.grad for s in samples]))

for side in ("left", "right"):
    padded = pad_sequence(samples, batch_first=True, padding_value=-3, padding_side=side)
    extra = torch.full((len(samples), 2, 2), -3, dtype=torch.float64)
    padded = torch.cat((padded, extra) if side == "right" else (extra, padded), dim=1)
    record(side, padded)
    record(side + ".mask", padded[:, :, 0] == -3)

padded = torch.arange(36, dtype=torch.float64).reshape(3, 4, 3).requires_grad_()
items = unpad_sequence(padded, torch.tensor([2, 0, 3]), batch_first=True)
record("unpad", torch.cat(items))
torch.cat(items).square().sum().backward()
record("unpad.grad", padded.grad)

Path(__file__).with_name("sequence_batch_cpu.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
