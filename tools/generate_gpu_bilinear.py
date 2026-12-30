"""Regenerate the independent CUDA F64 forward, VJP and mixed HVP fixtures."""
from pathlib import Path
import torch
from torch.nn.functional import bilinear, mse_loss

torch.set_default_dtype(torch.float64)
rows = [f"# torch {torch.__version__}, {torch.cuda.get_device_name()}"]

for key, dims, a, b, o, bias in [
    ("outer", (2, 2), 2, 3, 4, True),
    ("projected", (3,), 3, 5, 2, True),
    ("vector", (), 2, 4, 1, False),
]:
    def tensor(shape, phase):
        t = torch.arange(torch.Size(shape).numel(), device="cuda", dtype=torch.float64)
        return ((t * 0.321 + phase).sin().reshape(shape)).requires_grad_()

    args = [tensor((*dims, a), .1), tensor((*dims, b), .2), tensor((o, a, b), .3)]
    if bias:
        args.append(tensor((o,), .4))
    output = bilinear(*args)
    seed = tensor(output.shape, .5).detach()
    direction = [tensor(t.shape, .6 + i).detach() for i, t in enumerate(args)]
    vjp = torch.autograd.grad(output, args, seed, retain_graph=True)
    first = torch.autograd.grad(mse_loss(output, seed), args, create_graph=True)
    hvp = torch.autograd.grad(first, args, direction)
    for tag, tensors in [("args", args), ("out", [output, seed]), ("dir", direction),
                         ("vjp", vjp), ("hvp", hvp)]:
        for i, t in enumerate(tensors):
            shape = ",".join(map(str, t.shape))
            values = ",".join(map(str, t.detach().flatten().tolist()))
            rows.append(f"{key}.{tag}.{i}\t{shape}\t{values}")

path = Path(__file__).resolve().parents[1] / "crates/xiyiml-gpu/tests/fixtures/bilinear64.tsv"
path.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
print(rows[0], len(rows) - 1, "tensors")
