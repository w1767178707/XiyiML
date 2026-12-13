"""Generalized quadratic cell, voltage and little-endian CPU fixtures."""
from pathlib import Path
import torch
from spikingjelly.activation_based import functional as f, surrogate

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
rows = []


def save(key, x):
    rows.append(key + "\t" + ",".join(format(v, ".17g") for v in x.detach().flatten().tolist()))


x = torch.tensor([[2.3, 0.1], [0.4, 1.7], [-0.1, 3.0], [1.5, -0.1]], requires_grad=True)
v = torch.tensor([0.2, 0.5], requires_grad=True)
w = torch.tensor([0.1, -0.4], requires_grad=True)
for reset in (None, -0.2):
    for detach in (False, True):
        key = ("s" if reset is None else "h") + str(int(detach))
        out = f.izhikevich_multi_step(
            x, v, w, tau=2.2, v_threshold=0.9, v_reset=reset, v_rest=0.1, a=0.3, b=0.4,
            tau_w=1.8, v_c=0.7, a0=0.8, detach_reset=detach, store_state_seq=True,
            surrogate_function=surrogate.Sigmoid(alpha=4.),
        )
        for i, tensor in enumerate(out):
            save(key + str(i), tensor)
        loss = sum((i+1)*y.sum() for i, y in enumerate(out))
        for i, grad in enumerate(torch.autograd.grad(loss, (x,v,w))):
            save(key + "g" + str(i), grad)
        h = f.lif_charge(x[0], v, 2.5, detach, reset)
        save(key + "charge", h)
        save(key + "reset", f.voltage_reset(h, out[0][0], 0.9, reset, detach))

binary = torch.tensor([[0., 0., 1., 0., 1.], [1., 0., 1., 0., 1.], [1., 1., 0., 0., 0.]])
save("packed", f.bit_spike_compress(binary))
save("strided", f.bit_spike_compress(binary.T))
save("decoded", f.bit_spike_decompress(f.bit_spike_compress(binary), tuple(binary.shape), torch.float64))
path = Path(__file__).resolve().parents[1] / "tests/fixtures/snn_functional.tsv"
path.write_text("\n".join(rows) + "\n", encoding="utf8")
