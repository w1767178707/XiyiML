"""Frozen CPU AMP trainer oracle; Python/PyTorch are development-only tools."""
from pathlib import Path
import torch

torch.set_num_threads(1)
x = torch.tensor([[.25, -.5], [.5, .75], [-.25, 1.], [1., -.75],
                  [.75, .25], [-.5, -.25], [1.25, .5]], dtype=torch.float32)
y = torch.tensor([[.3], [-.2], [.6], [.1], [-.4], [.2], [.7]], dtype=torch.float32)
layer = torch.nn.Linear(2, 1, bias=False)
with torch.no_grad():
    layer.weight.copy_(torch.tensor([[.25, -.5]]))
optimizer = torch.optim.SGD(layer.parameters(), lr=.04)
scaler = torch.amp.GradScaler("cpu", init_scale=8., growth_interval=2)
rows = [f"# PyTorch {torch.__version__}, CPU BF16, F32 master weights",
        "# 7 samples, batch_size=2, accumulation=2, sample-weighted last window"]

def record(name, values):
    values = torch.as_tensor(values).flatten().tolist()
    rows.append(name + "|" + ",".join(format(v, ".17g") for v in values))

step = 0
for epoch in range(2):
    for start in (0, 4):
        stop = min(start + 4, len(x))
        optimizer.zero_grad()
        for micro in range(start, stop, 2):
            end = min(micro + 2, stop)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                value = layer(x[micro:end])
                loss = torch.nn.functional.mse_loss(value, y[micro:end])
            scaler.scale(loss * ((end - micro) / (stop - start))).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(layer.parameters(), .35)
        scaler.step(optimizer)
        scaler.update()
        record(f"step{step}.weight", layer.weight.detach())
        record(f"step{step}.scale", [scaler.get_scale()])
        step += 1
record("prediction", layer(x).detach())

# Real F16 backward overflow through a cast from the stable F32 objective.
layer = torch.nn.Linear(2, 1, bias=False)
with torch.no_grad():
    layer.weight.fill_(1.)
optimizer = torch.optim.SGD(layer.parameters(), lr=.01)
scaler = torch.amp.GradScaler("cpu")
for step in range(4):
    optimizer.zero_grad()
    with torch.autocast("cpu", dtype=torch.float16):
        loss = torch.nn.functional.mse_loss(layer(torch.ones(1, 2)), torch.zeros(1, 1))
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    record(f"f16.step{step}.weight", layer.weight.detach())
    record(f"f16.step{step}.scale", [scaler.get_scale()])
output = Path(__file__).resolve().parents[1] / "tests/fixtures/trainer_amp_cpu.txt"
output.write_text("\n".join(rows) + "\n", encoding="utf-8")
print(f"wrote {len(rows)-2} arrays to {output}")
