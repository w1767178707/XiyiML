"""SpikingJelly 2.1.0 reference for streaming spikes and membrane losses."""
import argparse
from itertools import product
from pathlib import Path

import torch
from spikingjelly.activation_based import neuron, surrogate


def run(device, kind, decay, reset, detach, training, single):
    kw = dict(v_reset=reset, detach_reset=detach, store_v_seq=True,
              surrogate_function=surrogate.Sigmoid(alpha=4.0),
              step_mode="s" if single else "m")
    if kind == "if":
        cell = neuron.IFNode(**kw)
    elif kind == "lif":
        cell = neuron.LIFNode(tau=3.0, decay_input=decay, **kw)
    else:
        cell = neuron.ParametricLIFNode(init_tau=3.0, decay_input=decay, **kw)
    cell.to(device).train(training)
    x = torch.tensor([[.125, 1.25], [.375, -.25], [1.625, .625],
                      [.75, 1.375], [-.25, .5]], device=device, requires_grad=True)
    v0 = torch.tensor([.3125, -.1875], device=device, requires_grad=True)
    cell.v = v0
    if single:
        y = torch.stack([cell(t) for t in x])
        v = cell.v_seq
    else:
        a = cell(x[:2])
        first = cell.v_seq
        y = torch.cat((a, cell(x[2:])))
        v = torch.cat((first, cell.v_seq))
    dy = torch.arange(-4, 6, device=device).view_as(x) / 8
    dv = torch.arange(6, -4, -1, device=device).view_as(x) / 16
    end = torch.tensor([.375, -.25], device=device)
    ((y * dy).sum() + (v * dv).sum() + (cell.v * end).sum()).backward()
    tensors = [y, v, x.grad, v0.grad]
    if kind == "plif":
        tensors.append(cell.w.grad)
    before = cell.v_seq.detach().clone()
    cell.detach()
    assert cell.v.grad_fn is None and cell.v_seq.grad_fn is None
    torch.testing.assert_close(before, cell.v_seq, rtol=0, atol=0)
    cell.reset()
    assert cell.v_seq is None
    return tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--out", type=Path, default=Path("tests/fixtures/snn_stream.tsv"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    cases = [("if", False), ("lif", False), ("lif", True),
             ("plif", False), ("plif", True)]
    for (kind, decay), reset, detach in product(cases, [None, 0.0, 0.125], [False, True]):
        ref = None
        for train, single in product([True, False], repeat=2):
            values = run(args.device, kind, decay, reset, detach, train, single)
            if ref is None:
                ref = values
            for a, b in zip(values, ref, strict=True):
                torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)
        key = f"{kind} {int(decay)} {reset} {int(detach)}"
        fields = [",".join(format(v, ".9g") for v in t.flatten().tolist()) for t in ref]
        rows.append("\t".join([key, *fields]))
    args.out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"{args.device}: {len(rows)} configs x train/eval x single/chunked = {4*len(rows)}")


if __name__ == "__main__":
    main()
