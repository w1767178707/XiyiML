"""CPU reference for standardized weights and frame containers."""
from pathlib import Path
import torch
from spikingjelly.activation_based import layer, functional, neuron
from spikingjelly.activation_based.model import spiking_vggws_ottt

torch.set_num_threads(1)
torch.manual_seed(13)
torch.set_default_dtype(torch.float64)
rows = []


def save(key, x):
    vals = ",".join(format(v, ".17g") for v in x.detach().flatten().tolist())
    rows.append(f"{key}\t{vals}")


for key, m, dims in [
    ("linear", layer.WSLinear(4, 3), (5, 2, 4)),
    ("conv", layer.WSConv2d(4, 4, 2, groups=2, stride=2, step_mode="m"), (2, 1, 4, 4, 4)),
    ("fixed", layer.WSLinear(3, 2, bias=False, gain=False), (3, 3)),
]:
    with torch.no_grad():
        if m.gain is not None:
            m.gain.uniform_(0.3, 1.4)
    x = torch.randn(*dims, requires_grad=True)
    y = m(x)
    (y * torch.linspace(-0.4, 0.6, y.numel()).reshape_as(y)).sum().backward()
    save(key + ".y", y)
    for name, v in [("x", x), *m.named_parameters()]:
        save(key + "." + name, v)
        save(key + "." + name + ".grad", v.grad)

x = torch.randn(2, 3, 31, requires_grad=True)
save("last.x", x)
for name in ("t_last_multi_step_forward", "t_last_seq_to_ann_forward"):
    y = getattr(functional, name)(x, lambda t: (t * t).mean(0))
    save(name, y)
    save(name + ".grad", torch.autograd.grad(y.sum(), x)[0])

# Same three pooling stages at 1/64 channel width.
net = spiking_vggws_ottt.OTTTSpikingVGG(
    cfg=[1, 2, "A", 4, 4, "A", 8, 8, "A", 8, 8], num_classes=3,
    spiking_neuron=neuron.OTTTLIFNode,
)
net.classifier[-1] = layer.Linear(8, 3)
with torch.no_grad():
    for m in net.features:
        if isinstance(m, layer.WSConv2d):
            m.bias.uniform_(0.35, 1.1)
x = torch.randn(3, 1, 3, 8, 8, requires_grad=True)
y = torch.stack([net(frame) for frame in x])
y.sum().backward()
assert y.std(dim=0).max() > 0 and x.grad.abs().max() > 0
save("vgg.y", y)
for i, v in enumerate([x, *net.parameters()]):
    save(f"vgg.{i}", v)
    save(f"vgg.{i}.grad", v.grad)

path = Path(__file__).resolve().parents[1] / "tests/fixtures/snn_containers.tsv"
path.write_text("\n".join(rows) + "\n", encoding="utf-8")
