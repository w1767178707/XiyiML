"""Generate a two-stream reference with SpikingJelly 2.1.0 on CPU."""
from pathlib import Path
import torch
from spikingjelly.activation_based import base, neuron, surrogate

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
model = torch.nn.Sequential(
    neuron.IFNode(v_reset=None, surrogate_function=surrogate.Sigmoid(3.0)),
    torch.nn.Sequential(neuron.LIFNode(tau=2., v_threshold=0.7, v_reset=None,
                                       surrogate_function=surrogate.Sigmoid(3.0))))
forward = base.to_functional_forward(model)
streams = [base.extract_memories(model), base.extract_memories(model)]
x = torch.tensor([[0.7, 0.8], [0.1, 1.1], [0.55, 0.35], [1.1, 1.1],
                  [0.23, 0.33], [1.4, 0.4], [0.8, 0.9], [0.1, 0.2]], requires_grad=True)
outputs = []
for i, frame in enumerate(x):
    stream = i % 2
    (y,), streams[stream] = forward((frame[None],), tuple(streams[stream]))
    outputs.append(y)
y = torch.cat(outputs)
final = torch.cat([v for s in streams for v in s])
grad, = torch.autograd.grad(y.sum() + final.square().sum(), x)
with (Path(__file__).resolve().parents[1]/'tests/fixtures/snn_memories.tsv').open('w') as out:
    for name, value in [('input', x), ('output', y), ('final', final), ('grad', grad)]:
        print(name, ','.join(format(n, '.17g') for n in value.detach().reshape(-1).tolist()), sep='\t', file=out)
