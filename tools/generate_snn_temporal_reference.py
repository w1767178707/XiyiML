"""Regenerate the temporal loss fixture with SpikingJelly's Torch CPU backend."""
from importlib.metadata import version
from pathlib import Path

import torch
from spikingjelly.activation_based.functional import temporal_efficient_training_cross_entropy

lines = [f"# spikingjelly {version('spikingjelly')}, torch {torch.__version__}, CPU"]
for dtype in (torch.float32, torch.float64):
    for spatial in (False, True):
        shape = (3, 2, 4, 2, 2) if spatial else (3, 2, 4)
        target = torch.tensor([0, -100, 1, 2, 3, 0, -100, 1]).reshape(2, 2, 2) if spatial else torch.tensor([1, 3])
        x = ((torch.arange(torch.Size(shape).numel()) * 29 % 43 - 21).to(dtype) / 8).reshape(shape).requires_grad_()
        loss = temporal_efficient_training_cross_entropy(x, target)
        grad, = torch.autograd.grad(loss, x, create_graph=True)
        hvp, = torch.autograd.grad((grad * x.detach()).sum(), x)
        for name, tensor in [('loss', loss), ('gradient', grad), ('hvp', hvp)]:
            lines.append('\t'.join([str(dtype).split('.')[-1], str(int(spatial)), name,
                                    ','.join(repr(v) for v in tensor.detach().flatten().tolist())]))
path = Path(__file__).resolve().parents[1] / "tests/fixtures/snn_temporal.tsv"
path.write_text('\n'.join(lines) + '\n', encoding="utf-8")
