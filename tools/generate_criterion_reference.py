"""Regenerate the configured CPU loss module forward and gradient reference."""
from pathlib import Path
import warnings

import torch
from torch import nn


def emit(name, value):
    values = value.detach().reshape(-1).tolist()
    rows.append(name + "|" + ",".join(format(v, ".17g") for v in values))


def case(name, module, x, y, *, target_grad=True, mean="mean", **options):
    key = f"{name}.{str(x.dtype).split('.')[-1]}"
    x = x.detach().requires_grad_()
    y = y.detach().requires_grad_(target_grad)
    raw = module(reduction="none", **options)(x, y)
    avg = module(reduction=mean, **options)(x, y)
    total = module(reduction="sum", **options)(x, y)
    seed = torch.arange(raw.numel(), dtype=x.dtype).reshape_as(raw) * 0.125 + 0.25
    objective = (raw * seed).sum() + 0.5 * avg
    args = [x, y] if target_grad else [x]
    derivatives = torch.autograd.grad(objective, args)
    for label, value in [("x", x), ("y", y), ("raw", raw), ("mean", avg), ("sum", total),
                         ("dx", derivatives[0])]:
        emit(key + "." + label, value)
    if target_grad:
        emit(key + ".dy", derivatives[1])


torch.set_num_threads(1)
rows = [f"# torch {torch.__version__} CPU; configured loss modules; reduction=none, mean/batchmean, sum"]
for dtype in (torch.float64, torch.float32):
    def tensor(values):
        return torch.tensor(values, dtype=dtype)

    x = tensor([[-1.25, -0.25, 0.25], [0.75, 1.5, 2.0]])
    y = tensor([[0.0, 0.25, 0.75]])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Using a target size")
        case("mse", nn.MSELoss, x, y)
        case("l1", nn.L1Loss, x, y)
        case("smooth", nn.SmoothL1Loss, x, y, beta=0.5)
        case("huber", nn.HuberLoss, x, y, delta=0.75)
    p = tensor([[0.1, 0.4, 0.8], [0.2, 0.6, 0.9]])
    y = tensor([[0.0, 0.4, 1.0], [1.0, 0.25, 0.75]])
    weight = tensor([[0.5], [1.25]])
    classes = tensor([0.5, 1.5, 2.0])
    case("bce", nn.BCELoss, p, y, weight=weight)
    case("logits", nn.BCEWithLogitsLoss, x, y, weight=weight, pos_weight=classes)
    case("multi", nn.MultiLabelSoftMarginLoss, x, y, weight=classes)
    labels = torch.tensor([1, -100])
    case("nll", nn.NLLLoss, x.log_softmax(1), labels, target_grad=False, weight=classes)
    logits = torch.stack((x, x.flip((1,)) * 0.5), dim=2)
    labels = torch.tensor([[0, 2], [-100, 1]])
    case("class", nn.CrossEntropyLoss, logits, labels, target_grad=False, weight=classes,
         label_smoothing=0.2)
    case("prob", nn.CrossEntropyLoss, x, p.softmax(1), weight=classes, label_smoothing=0.2)
    case("kl", nn.KLDivLoss, x.log_softmax(1), p.log_softmax(1), log_target=True, mean="batchmean")
    case("poisson", nn.PoissonNLLLoss, p, y + 1.25, log_input=False, full=True, eps=1e-5)
    signs = tensor([[1, -1, -1], [1, -1, 1]])
    case("softmargin", nn.SoftMarginLoss, x, signs, target_grad=False)
    case("hinge", nn.HingeEmbeddingLoss, x, signs, target_grad=False, margin=1.5)

path = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "criterion_cpu.txt"
path.write_text("\n".join(rows) + "\n", encoding="utf-8")
