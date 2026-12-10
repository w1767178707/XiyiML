"""Regenerate CPU training oracles. PyTorch is needed only for development.

Run `python tests/training_fixtures_generator.py --check` to verify a matching
PyTorch installation against the committed fixture without rewriting it.
"""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
records = []


def emit(name, value, gradient=None, extra=None):
    def flatten(values):
        if values is None:
            return ""
        if isinstance(values, torch.Tensor):
            values = values.detach().reshape(-1).tolist()
        return ",".join(format(v, ".17g") for v in values)
    records.append("\t".join([name, flatten(value), flatten(gradient), flatten(extra)]))


constructors = [
    ("rmsprop", lambda p: torch.optim.RMSprop([p], lr=.03, weight_decay=.02, alpha=.95, momentum=.2, centered=True)),
    ("adagrad", lambda p: torch.optim.Adagrad([p], lr=.03, weight_decay=.02, lr_decay=.01, initial_accumulator_value=.2)),
    ("adadelta", lambda p: torch.optim.Adadelta([p], lr=.03, weight_decay=.02)),
    ("adamax", lambda p: torch.optim.Adamax([p], lr=.03, weight_decay=.02)),
    ("radam", lambda p: torch.optim.RAdam([p], lr=.03, weight_decay=.02)),
    ("nadam", lambda p: torch.optim.NAdam([p], lr=.03, weight_decay=.02)),
]
for name, constructor in constructors:
    p = torch.tensor([1., -2., .5], requires_grad=True)
    optimizer = constructor(p)
    for step in range(8):
        p.grad = torch.tensor([.2 + step * .1, -.3 + step * .02, .05 - step * .03])
        optimizer.step()
    emit(name, p)

p = torch.tensor([1., -2.], requires_grad=True)
optimizer = torch.optim.Adam([p], lr=.03, betas=(.9, .5), amsgrad=True)
for gradient in [[4., -.2], [.1, -.1], [.05, -.01]]:
    p.grad = torch.tensor(gradient)
    optimizer.step()
emit("amsgrad", p)

x = torch.tensor([.2, -.4, 1.2, .7, -.3, .5, 1.1, -.6, .4, .9, -.2, .3], requires_grad=True).reshape(2, 3, 2).detach().requires_grad_()
y = F.cross_entropy(x, torch.tensor([[2, -100], [0, 1]]), weight=torch.tensor([1., 2., .5]), label_smoothing=.15)
y.backward()
emit("cross_entropy_spatial", y, x.grad)

x = torch.tensor([[.2, -.4], [1.2, .7]], requires_grad=True)
y = F.binary_cross_entropy_with_logits(x, torch.tensor([[.1, .9], [.2, .7]]), weight=torch.tensor([.5, 2.]), pos_weight=torch.tensor([2., 3.]))
y.backward()
emit("bce_logits_weighted", y, x.grad)

x = torch.tensor([[.3, -.6, 1.3], [.8, -.2, .5]], requires_grad=True)
variance = torch.tensor([.8, 1.2], requires_grad=True)
y = F.gaussian_nll_loss(x, torch.tensor([[.1, .9, .2], [.7, .2, -.1]]), variance, full=True)
y.backward()
emit("gaussian_per_sample", y, x.grad, variance.grad)

x = torch.sin(torch.arange(24) * .7).reshape(4, 2, 3).requires_grad_()
y = F.ctc_loss(x.log_softmax(2), torch.tensor([1, 2, 1]), (4, 3), (2, 1), zero_infinity=True)
y.backward()
emit("ctc_variable", y, x.grad)

destination = Path(__file__).resolve().parent / "fixtures" / "training_cpu.tsv"
content = f"# torch={torch.__version__}; dtype=float64; device=cpu; threads=1\n" + "\n".join(records) + "\n"
parser = argparse.ArgumentParser()
parser.add_argument("--check", action="store_true")
if parser.parse_args().check:
    saved = destination.read_text(encoding="utf-8").splitlines()
    if saved[0] != content.splitlines()[0]:
        raise SystemExit("Fixture version differs; regeneration must be reviewed explicitly")
    actual = {row.split("\t")[0]: row.split("\t")[1:] for row in records}
    for row in saved[1:]:
        columns = row.split("\t")
        expected = columns[1:]
        observed = actual.pop(columns[0])
        for a, b in zip(expected, observed):
            a = [float(v) for v in a.split(",") if v]
            b = [float(v) for v in b.split(",") if v]
            assert len(a) == len(b)
            assert all(abs(x-y) <= 2e-12 * (1 + abs(x)) for x, y in zip(a, b)), columns[0]
    assert not actual
    print(f"Verified {len(records)} PyTorch CPU training fixtures")
else:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")
    print(f"Wrote {len(records)} PyTorch CPU training fixtures to {destination.name}")
