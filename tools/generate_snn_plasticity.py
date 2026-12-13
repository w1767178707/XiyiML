"""Generate CPU STDP references with torch, tensorboard and SpikingJelly 0.0.0.0.14."""
import math
from importlib.metadata import version
from pathlib import Path

import torch
from spikingjelly.activation_based import learning


def events(dims, shift):
    a = torch.arange(math.prod(dims)).reshape(dims)
    return (((a * 7 + a // 5 + shift) % 13) < 5).double()


def write(name, *args):
    for i, x in enumerate(args):
        lines.append(f"{name}.{i}\t" + ",".join(format(v, ".17g") for v in x.flatten().tolist()))


def generate(name, layer, spatial):
    w = layer.weight
    w.copy_(torch.linspace(-0.4, 0.8, w.numel()).view_as(w))
    x = events((5, 2, w.shape[1], *spatial), 1)
    y = events((5, *layer(x[0]).shape), 6)
    pre = lambda u: u.square() + 0.1
    post = lambda u: 1. - u
    p, q, delta = learning.stdp_multi_step(layer, x, y, None, None, 2.5, 3.75, pre, post)
    write(name, w, x, y, p, q, delta)
    if name != "linear":
        return
    reward = torch.tensor([[1., 2.], [0.5, -1.], [-0.2, 1.], [0., 0.7], [-1.5, 0.25]])
    for filtered in (False, True):
        p = torch.zeros_like(x[0])
        q = torch.zeros_like(y[0])
        pair = torch.zeros(2, *w.shape)
        history = torch.zeros_like(pair)
        delta = torch.zeros_like(w)
        for a, b, r in zip(x, y, reward):
            if filtered:
                history = history * math.exp(-1 / 4) + pair / 4
            delta += ((history if filtered else pair) * r[:, None, None]).sum(0)
            if filtered:
                frames = [learning.mstdpet_linear_single_step(
                    layer, a[i], b[i], p[i], q[i], 2.5, 3.75, 4., pre, post) for i in range(2)]
                p, q, pair = map(torch.stack, zip(*frames))
            else:
                p, q, pair = learning.mstdp_linear_single_step(
                    layer, a, b, p, q, 2.5, 3.75, pre, post)
        write("mstdpet" if filtered else "mstdp", reward, delta, p, q, pair, history)


if __name__ == "__main__":
    assert version("spikingjelly") == "0.0.0.0.14"
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    lines = []
    with torch.no_grad():
        generate("linear", torch.nn.Linear(3, 2), ())
        generate("conv1d", torch.nn.Conv1d(2, 3, 3, stride=2, padding=1), (6,))
        generate("conv2d", torch.nn.Conv2d(2, 2, (2, 3), stride=(2, 1),
                                        padding=(1, 1), padding_mode="reflect"), (3, 4))
    target = Path(__file__).resolve().parents[1] / "tests/fixtures/snn_plasticity.tsv"
    target.write_text("\n".join(lines) + "\n", encoding="utf8")
