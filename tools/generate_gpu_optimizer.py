"""Generate small CUDA training traces for the XiyiML GPU optimizers."""

from pathlib import Path

import torch
from torch import nn

if not torch.cuda.is_available():
    raise RuntimeError("The optimizer fixture requires CUDA")
torch.backends.cuda.matmul.allow_tf32 = False
rows = [f"# PyTorch {torch.__version__} CUDA F32: SGD, Adam, AdamW, AMSGrad"]


def save(name, values):
    rows.append(name + "\t" + "\t".join(f"{v:.9g}" for v in values))


def weights(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def network():
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2)).cuda()
    with torch.no_grad():
        for i, p in enumerate(model.parameters()):
            t = torch.arange(p.numel(), device="cuda", dtype=torch.float32)
            p.copy_(0.45 * (t * 0.8 + i).cos().reshape_as(p))
    return model


save("initial", weights(network()).tolist())
batches = []
for step, batch in enumerate([5, 3, 4, 5]):
    x = torch.arange(batch * 3, device="cuda", dtype=torch.float32)
    x = (x * 0.7 + step).sin().reshape(batch, 3)
    y = (torch.arange(batch, device="cuda") + step) % 2
    lr = 0.03 if step < 2 else 0.011
    batches.append((x, y, lr))
    save(f"batch{step}", [lr, batch, *y.tolist(), *x.flatten().tolist()])

for name in ["sgd", "adam", "adamw", "amsgrad"]:
    model = network()
    if name == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=0.03, foreach=False)
    else:
        cls = torch.optim.AdamW if name == "adamw" else torch.optim.Adam
        opt = cls(model.parameters(), lr=0.03, betas=(0.8, 0.75), eps=1e-6,
                  weight_decay=0.06, amsgrad=name == "amsgrad", foreach=False)
    for step, (x, y, lr) in enumerate(batches):
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        save(f"{name}{step}", [loss.item(), *weights(model).tolist()])

dest = Path(__file__).resolve().parents[1] / "crates/xiyiml-gpu/tests/fixtures/optim_cuda.tsv"
dest.parent.mkdir(exist_ok=True)
dest.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
print(torch.__version__, torch.cuda.get_device_name(), f"16 optimizer updates -> {dest}")
