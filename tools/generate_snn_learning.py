"""Generate CPU learning and quantization checks with SpikingJelly 2.1.0."""
from pathlib import Path

import torch
from spikingjelly.activation_based import layer, neuron, quantize
from spikingjelly.activation_based.functional import learning
from spikingjelly.activation_based.learning.online_learning import ottt_online_training

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
rows = []


def record(name, *values):
    def flat(x):
        return ",".join(map(str, x.detach().reshape(-1).tolist()))
    rows.append("\t".join([name, *map(flat, values)]))


def sample(shape, seed):
    n = torch.empty(shape).numel()
    x = ((torch.arange(n) * 7 + 3 * seed) % 17 - 8) / 8.0
    return x.reshape(shape).requires_grad_()


def plasticity(name, function, pre, post, weight, **kwargs):
    x, y, p, q, w = [sample(s, i) for i, s in enumerate((pre, post, pre, post, weight))]
    delta, (a, b) = function(x, y, (p, q), w, tau_pre=2.5, tau_post=3.75,
                             f_pre=lambda t: t.square() + 0.125, f_post=lambda t: 1.0 - t, **kwargs)
    loss = delta.square().sum() + a.sum() * 0.3 + b.sum() * 0.2
    record(name, delta, a, b, *torch.autograd.grad(loss, (x, y, p, q, w)))


plasticity("stdp", learning.stdp_linear_step, (2, 3), (2, 2), (2, 3))
plasticity("mstdp", learning.mstdp_linear_step, (2, 3), (2, 2), (2, 3))
plasticity("mstdpet", learning.mstdpet_linear_step, (3,), (2,), (2, 3))
plasticity("conv1d", learning.stdp_conv1d_step, (2, 2, 7), (2, 3, 3), (3, 2, 3), stride=(2,))
plasticity("conv2d", learning.stdp_conv2d_step, (2, 2, 4, 5), (2, 2, 2, 3), (2, 2, 2, 3), stride=(2, 1))
reward, eligibility, history = sample((2, 1), 0), sample((2, 3), 1), sample((2, 3), 2)
delta, state = learning.mstdpet_reward_step(reward, eligibility, history, tau_trace=2.75)
record("reward", delta, state, *torch.autograd.grad(delta.square().sum(), (reward, eligibility, history)))
x, w, b = sample((3, 4), 0), sample((4,), 1), sample((4,), 2)
y = quantize.affine_k_bit_quantize(x, 3, w, b)
record("quant", y, *torch.autograd.grad(y.square().sum(), (x, w, b)))
y = quantize.clamp_by_linear(x)
record("scale", y, *torch.autograd.grad(y.square().sum(), (x,)))
for track in (True, False):
    for online in (True, False):
        cell = neuron.OTTTLIFNode if track else neuron.SLTTLIFNode
        network = layer.OTTTSequential(torch.nn.Linear(3, 2, bias=False),
                                       cell(tau=2.5, decay_input=False, v_reset=None,
                                            v_threshold=0.4, detach_reset=True),
                                       torch.nn.Identity(), torch.nn.Linear(2, 2, bias=False))
        for i, p in enumerate(network.parameters()):
            with torch.no_grad():
                p.copy_(sample(p.shape, i + 1))
        x, target = sample((2, 4, 3), 0).detach(), sample((2, 4, 2), 1).detach()
        opt = torch.optim.SGD(network.parameters(), lr=0.05)
        total, out = ottt_online_training(network, opt, x, target, torch.nn.functional.mse_loss, online)
        record(("ottt" if track else "sltt") + str(int(online)), out, total,
               *network.parameters(), network[1].v, *([network[1].trace] if track else []))
out = Path(__file__).resolve().parents[1] / 'tests/fixtures/snn_learning.tsv'
out.write_text("\n".join(rows) + "\n", encoding='utf8')
print(len(rows))
