"""Generate calibration, delay and streaming vectors from SpikingJelly 2.1.0 CPU."""
from pathlib import Path

import torch
from torch import nn
from spikingjelly.activation_based import ann2snn, functional, neuron

torch.set_num_threads(1)
rows = []


def save(name, x):
    data = torch.as_tensor(x).detach().flatten().tolist()
    rows.append(name + "\t" + ",".join(format(v, ".17g") for v in data))


for dtype in (torch.float32, torch.float64):
    name = "single." if dtype == torch.float32 else "double."
    torch.set_default_dtype(dtype)
    model = nn.Sequential(
        nn.Sequential(nn.ReLU(), nn.MaxPool2d(2)),
        nn.Flatten(),
        nn.Linear(4, 3, bias=False),
        nn.ReLU(),
    ).eval()
    model[2].weight.data.copy_(torch.tensor([
        [0.25, -0.25, 1.0, 0.5],
        [1.0, 0.5, -0.5, 0.25],
        [-1.0, -0.5, -0.5, -0.25],
    ]))
    batches = [torch.arange(48).view(3, 2, 2, 4) % 11 / 8 - 0.875,
               torch.arange(32).view(2, 2, 2, 4) % 13 / 4 - 1.75]
    for i, batch in enumerate(batches):
        save(name + f"batch{i}", batch)
    net = ann2snn.FXConverter(
        ann2snn.LocalThresholdBalancingRecipe(batches), device="cpu"
    ).convert(model).eval()
    scalers = [m for m in net.modules() if isinstance(m, ann2snn.ChannelVoltageScaler)]
    for i, m in enumerate(scalers[1::2]):
        save(name + f"threshold{i}", m.scale)
    for t in [4, 9, 32]:
        start = ann2snn.estimate_delay_start(net, batches, "cpu", t, len(batches))
        save(name + f"delay{t}", start)
    with torch.no_grad():
        frames = torch.arange(7 * 2 * 2 * 2 * 4).view(7, 2, 2, 2, 4) % 17 / 8 - 1.125
        save(name + "frames", frames)
        functional.reset_net(net)
        save(name + "out", torch.stack([net(x) for x in frames]))
        nodes = [m for m in net.modules() if isinstance(m, neuron.HalfThresholdIFNode)]
        for i, m in enumerate(nodes):
            save(name + f"voltage{i}", m.v)
        functional.reset_net(net)
        save(name + "rate", torch.stack([net(frames[0]) for _ in range(16)])[3:].mean(0))

path = Path(__file__).resolve().parents[1] / "tests/fixtures/snn_converter.tsv"
path.write_text("\n".join(rows) + "\n", encoding="utf8")
