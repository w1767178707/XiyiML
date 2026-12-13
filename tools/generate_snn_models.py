"""Offline SpikingJelly 2.1.0 CPU fixtures for batch-first model tests."""
from pathlib import Path
import torch
from spikingjelly.activation_based import functional, layer, neuron, surrogate
from spikingjelly.activation_based.model import parametric_lif_net

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
rows = []


def record(name, *items):
    rows.append("\t".join([name, *(",".join(map(str, t.detach().flatten().tolist())) for t in items)]))


def pattern(shape, seed):
    n = torch.empty(shape).numel()
    return ((torch.arange(n, dtype=torch.float64) * 13 + seed * 11) % 37 - 18).reshape(shape) / 17


def run(name, model, shape, training):
    functional.set_step_mode(model, "m")
    model.train(training)
    params = list(model.parameters())
    with torch.no_grad():
        for i, p in enumerate(params):
            p.copy_(pattern(p.shape, i + 1) * 0.35 + (1.1 if p.ndim == 1 else 0.0))
    x = pattern(shape, 91).requires_grad_()
    y = model(x.transpose(0, 1).contiguous()).transpose(0, 1)
    (y * pattern(y.shape, 18)).sum().backward()
    if name == "vote":
        # Avoid a large fixture while checking every frame and parameter tensor.
        def moments(t):
            return torch.stack([t.sum(), t.square().sum(), (t * pattern(t.shape, 30)).sum()])
        record(name, y, moments(x.grad), *(moments(p.grad) for p in params))
    else:
        record(name, y, x.grad, *(p.grad for p in params))
    print(name, y.shape, y.sum().item(), x.grad.norm().item(), len(params))


for training in (True, False):
    ssa = layer.SpikingSelfAttention(dim=4, num_heads=2, spiking_neuron=neuron.LIFNode,
                                     tau=2.0, v_threshold=0.41, detach_reset=True,
                                     surrogate_function=surrogate.Sigmoid(alpha=4.0))
    run("ssa_train" if training else "ssa_eval", ssa, (2, 3, 4, 7), training)

net = parametric_lif_net.NMNISTNet(2, neuron.ParametricLIFNode, init_tau=2.0,
                                    detach_reset=True, v_threshold=0.43,
                                    surrogate_function=surrogate.Sigmoid(alpha=4.0))
net.conv_fc[-6] = layer.Linear(128, 7)
net.conv_fc[-3] = layer.Linear(7, 100)
run("vote", net, (2, 3, 2, 34, 34), False)
path = Path(__file__).resolve().parents[1] / "tests/fixtures/snn_models.tsv"
path.write_text("\n".join(rows) + "\n", encoding="utf8")
