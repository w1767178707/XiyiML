"""Offline references from spikingjelly 2.1.0, with no XiyiML dependency."""
import argparse
from pathlib import Path

import torch
from spikingjelly.activation_based import encoding as e, functional as f, layer as l, quantize as q


def generate(path):
    rows = []

    def add(name, *tensors):
        values = [str(v) for x in tensors for v in x.detach().double().flatten().tolist()]
        rows.append(" ".join([name, *values]))

    torch.set_num_threads(1)
    # Halfway values after subtraction/multiplication in the source dtype.
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        values = torch.tensor([0., .05, .15, .25, .35, .45, .55, .65, .75, .85, .95, 1.], dtype=dtype)
        for name in ("linear", "log"):
            spikes = e.LatencyEncoder(11, name).single_step_encode(values)
            add(f"{dtype}.{name}", spikes.float().argmax(0))
        x = torch.tensor([[301., 300.], [299., 300.]], dtype=dtype)
        add(f"{dtype}.gaussian", f.kernel_dot_product(x, x, "gaussian", 2.0))

    x = torch.tensor([[1., -1., 1., 2.], [0., .5, .5, 0.]])
    add("first", f.first_spike_index(x))
    add("integer.expand", l.SpikeCountToBinary(3).eval()(torch.tensor([[2, 3], [1, 0]])))
    add("integer.sum", l.TemporalBinSum(3).eval()(torch.tensor([[2, 3], [1, 0], [5, 9], [1, 4]])))
    x = torch.tensor([[-.5, 1.5], [2.5, 3.5], [.25, 0.]], requires_grad=True)
    for name, op in (("expand", l.SpikeCountToBinary), ("sum", l.TemporalBinSum)):
        for train, always in ((True, False), (False, False), (True, True)):
            y = op(2, always_convert=always).train(train)(x)
            dy = torch.arange(1, y.numel() + 1).view_as(y).float()
            add(f"{name}.{int(train)}.{int(always)}", y, torch.autograd.grad(y, x, dy)[0])
    add("chunks", f.chunk_multi_step_forward(2, x, l.TemporalBinSum(2).eval()))

    labels = torch.tensor([[.75, .25], [.5, .5], [.05, .95]])
    spikes = torch.tensor([[.125, .5, .25], [.75, .25, .125], [.25, .5, .625]], requires_grad=True)
    for kernel, args in (("linear", ()), ("gaussian", (1.25,)), ("polynomial", (3,)), ("sigmoid", (.75,))):
        for loss in ("mse", "l1", "bce"):
            # Self-similarity can be exactly 1. Use true class labels for BCE so
            # the diagonal target is 1 and no divergent soft-target gradient occurs.
            targets = torch.eye(3) if loss == "bce" else labels
            score = f.spike_similar_loss(spikes, targets, kernel, loss, *args)
            add(f"{kernel}.{loss}", score, torch.autograd.grad(score, spikes)[0])
    logits = torch.arange(12.).view(3, 2, 2).div(7).requires_grad_()
    soft = labels[:2].clone().requires_grad_()
    y = f.temporal_efficient_training_cross_entropy(logits, soft)
    add("tce", y, *torch.autograd.grad(y, (logits, soft)))
    x = torch.arange(12.).view(3, 2, 2).div(7).requires_grad_()
    bn = l.TemporalEffectiveBatchNorm1d(3, 2)
    with torch.no_grad():
        bn.scale.copy_(torch.tensor([1.25, -.5, 2.]))
    y = bn(x)
    add("tebn", y, *torch.autograd.grad(y.square().sum(), (x, bn.scale)), bn.running_mean, bn.running_var)
    bntt = l.BatchNormThroughTime1d(3, 2)
    bntt.eval()
    with torch.no_grad():
        for i, step in enumerate(bntt.bn_list):
            step.weight.fill_(i + 1)
    add("bntt", *[bntt(frame) for frame in x])
    f.reset_net(bntt)
    add("bntt.reset", bntt(x[0]))
    a = torch.tensor([-.75, -.5, .125, .25, .5, .75, 1.5], requires_grad=True)
    for name, fn in (("round", q.round), ("floor", q.floor), ("ceil", q.ceil),
                     ("step", lambda a: q.step_quantize(a, .5)), ("k", lambda a: q.k_bit_quantize(a, 3)),
                     ("clamp", lambda a: q.clamp(a, -.5, .75))):
        y = fn(a)
        add(f"q.{name}", y, torch.autograd.grad(y.sum(), a)[0])
    path.write_text(chr(10).join(rows) + chr(10), encoding="utf-8")
    print(f"{len(rows)} reference rows written to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    fixture = root / "tests" / "fixtures" / "snn_layer_behavior.txt"
    if args.device == "cuda" and (not args.output or args.output.resolve() == fixture.resolve()):
        parser.error("give a separate --output file when checking CUDA")
    if args.device == "cuda":
        print("CUDA", torch.cuda.get_device_name())
    print("torch", torch.__version__)
    with torch.device(args.device):
        generate(args.output or fixture)
    if args.device == "cuda":
        print("CPU / CUDA reference, fields: row, values, max_absolute_difference")
        cpu = fixture.read_text(encoding="utf-8").splitlines()
        gpu = args.output.read_text(encoding="utf-8").splitlines()
        for a, b in zip(cpu, gpu, strict=True):
            name, *x = a.split()
            key, *y = b.split()
            if name != key:
                raise ValueError(f"reference rows differ at {name} vs {key}")
            print(name, len(x), max(abs(float(u) - float(v)) for u, v in zip(x, y, strict=True)))
