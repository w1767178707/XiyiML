"""Float64 fixtures using the SpikingJelly 2.1.0 CPU base classes."""
from pathlib import Path

import torch
from spikingjelly.activation_based import surrogate
from spikingjelly.activation_based.neuron.adapt import AdaptBaseNode
from spikingjelly.activation_based.neuron.base_node import SimpleBaseNode, NonSpikingBaseNode
from spikingjelly.activation_based.neuron.inter_layer_connection import ILCBaseNode
from spikingjelly.activation_based.neuron.noisy import (
    NoisyBaseNode, NoisyILCBaseNode, NoisyNonSpikingBaseNode,
)


class Sum:
    def neuronal_charge(self, x):
        self.v = self.v + x


class Simple(Sum, SimpleBaseNode):
    pass


class Analog(Sum, NonSpikingBaseNode):
    pass


class Noisy(Sum, NoisyBaseNode):
    pass


class NoisyAnalog(Sum, NoisyNonSpikingBaseNode):
    pass


class Ilc(Sum, ILCBaseNode):
    pass


class NoisyIlc(Sum, NoisyILCBaseNode):
    pass


def emit(key, value, *parameters):
    values = [value, *torch.autograd.grad(value.square().sum(), [x, *parameters])]
    rows.append(key + "\t" + "\t".join(
        ",".join(map(str, v.flatten().tolist())) for v in values))


torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
rows = []
x = torch.tensor([(i * 7 % 15 - 4) / 10 for i in range(40)]).view(5, 2, 4).requires_grad_()
noise = torch.tensor([(i * 13 % 17 - 8) / 7 for i in range(80)]).view(2, 5, 8)
emit("simple", Simple(v_reset=-0.2, step_mode="m")(x))
for name in ["mean-mem", "last-mem", "max-abs-mem", "max-mem"]:
    emit(name, Analog(name)(x))
m = Noisy(4, surrogate_function=surrogate.Sigmoid())
m.load_colored_noise(noise)
emit("noisy", m(x))
m = NoisyAnalog(4, decode="mean-mem").double()
m.load_colored_noise(noise[:, :, :4])
emit("noisy_readout", m(x), m.sigma)
for key, cls in [("ilc", Ilc), ("noisy_ilc", NoisyIlc)]:
    m = cls(2, 2, surrogate_function=surrogate.Sigmoid())
    with torch.no_grad():
        m.conn.weight.copy_(torch.tensor([.4, -.25, .6, .3, -.7, .45, .2, .8]).view(4, 1, 2))
        m.conn.bias.copy_(torch.tensor([.11, -.22, .13, -.04]))
    if cls is NoisyIlc:
        m.load_colored_noise(noise)
    emit(key, m(x.clone()), m.conn.weight, m.conn.bias)
m = AdaptBaseNode(a=0.3, b=0.12)
m.v, m.w = m.materialize_states((x,), (m.v, m.w), "m")
states = []
for frame in x:
    m.v = m.v + frame - m.w
    spike = m.surrogate_function(m.v - m.v_threshold)
    m.neuronal_adaptation()
    m.w = m.w + spike * m.b
    m.v = m.apply_hard_reset(m.v, spike, m.v_reset)
    states.append(torch.stack([spike, m.v, m.w]))
emit("adaptive", torch.stack(states, 1))
(Path(__file__).resolve().parents[1] / "tests/fixtures/snn_base.tsv").write_text(
    "\n".join(rows) + "\n", encoding="utf8")
