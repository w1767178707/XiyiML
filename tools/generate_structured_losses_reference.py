"""CPU PyTorch references for configured multi-input and sequence objectives."""
from pathlib import Path
import torch
from torch import nn

torch.set_num_threads(1)
rows = [f"# torch {torch.__version__}, CPU; inputs, unreduced/mean/sum losses and VJPs"]


def emit(name, tensor):
    rows.append(name + "|" + ",".join(format(x, ".17g") for x in tensor.detach().reshape(-1).tolist()))


for dtype in (torch.float32, torch.float64):
    def data(items, shape):
        return torch.tensor(items, dtype=dtype).reshape(shape).requires_grad_()

    def case(name, module, args, differentiable, curvature=False, **kwargs):
        prefix = name + "." + str(dtype).split(".")[-1]
        for i, value in enumerate(args):
            emit(prefix + f".x{i}", value)
        raw = module(reduction="none", **kwargs)(*args)
        mean = module(reduction="mean", **kwargs)(*args)
        total = module(reduction="sum", **kwargs)(*args)
        seed = (torch.arange(raw.numel(), dtype=dtype) + 1).reshape(raw.shape) * 0.25
        values = [args[i] for i in differentiable]
        derivatives = torch.autograd.grad((raw * seed).sum() + mean, values, create_graph=curvature)
        for field, value in [("raw", raw), ("mean", mean), ("sum", total)]:
            emit(prefix + "." + field, value)
        for i, value in enumerate(derivatives):
            emit(prefix + f".g{i}", value)
        if curvature:
            dot = sum(d.sum() * (i + 1) / 3 for i, d in enumerate(derivatives))
            for i, value in enumerate(torch.autograd.grad(dot, values)):
                emit(prefix + f".h{i}", value)

    a = data([0, .5, 1, -.75, .25, .5], [2, 3])
    b = data([1, .5, .25, -.25, .75, -.5], [2, 3])
    c = data([.75, -.5, 0, -.5, -.25, .25], [2, 3])
    case("gaussian", nn.GaussianNLLLoss, (a, b, data([.0625, 1.5], [2])), [0, 1, 2],
         full=True, eps=.125, curvature=True)
    case("rank", nn.MarginRankingLoss, (a, b[:, :1], data([1,-1,1], [1,3])), [0, 1, 2], margin=.25)
    case("cos", nn.CosineEmbeddingLoss, (a, b, torch.tensor([1,-1])), [0, 1], margin=-.5)
    case("triplet", nn.TripletMarginLoss, (a, b, c), [0, 1, 2], margin=2, p=3, eps=.001, swap=True)
    case("custom", nn.TripletMarginWithDistanceLoss, (a, b, c), [0, 1, 2], margin=2, swap=True,
         distance_function=lambda a,b: (a-b).square().sum(-1))
    case("multi", nn.MultiMarginLoss, (a, torch.tensor([1,0])), [0], p=2, margin=.75,
         weight=torch.tensor([-.5,1.5,.8],dtype=dtype))
    case("multilabel", nn.MultiLabelMarginLoss, (a,torch.tensor([[0,-1,1],[2,2,-1]])), [0])
    logits = (torch.arange(30,dtype=dtype).reshape(5,2,3)*.37).sin().log_softmax(-1).requires_grad_()
    case("ctc", nn.CTCLoss, (logits,torch.tensor([[1,1],[2,0]]),torch.tensor([5,3]),torch.tensor([2,1])), [0])

path = Path(__file__).resolve().parents[1] / "tests/fixtures/structured_losses_cpu.txt"
path.write_text("\n".join(rows) + "\n", encoding="utf-8")
