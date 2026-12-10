"""Generate CPU optimizer trajectories and hypergradients for the Rust tests."""
from pathlib import Path
import torch

output = []


def record(key, values):
    numbers = values.detach().reshape(-1).tolist()
    output.append(key + "|" + ",".join(format(x, ".17g") for x in numbers))


def run(kind, dtype):
    p = torch.tensor([.3, -.7, .9], dtype=dtype, requires_grad=True)
    lr = torch.tensor(.031, dtype=dtype, requires_grad=True)
    original = p
    native = torch.nn.Parameter(p.detach().clone())
    opts = dict(lr=.031, weight_decay=.06, maximize=True, foreach=False)
    if kind == "adagrad":
        opt = torch.optim.Adagrad([native], **opts, lr_decay=.02, initial_accumulator_value=.2, eps=.03)
    elif kind == "adadelta":
        opt = torch.optim.Adadelta([native], **opts, rho=.83, eps=.03)
    else:
        opt = torch.optim.RMSprop([native], **opts, alpha=.83, eps=.03,
                                  momentum=.4 if kind == "centered" else 0., centered=kind == "centered")
    square = torch.full_like(p, .2 if kind == "adagrad" else 0.)
    other = torch.zeros_like(p)
    velocity = torch.zeros_like(p)
    key = f"{kind}.{'f32' if dtype == torch.float32 else 'f64'}"
    for i in range(4):
        raw = .35 * p + (.13 * i - .2)
        native.grad = .35 * native.detach() + (.13 * i - .2)
        opt.step()
        g = -raw + .06 * p
        if kind == "adagrad":
            square = square + g.square()
            update = (lr / (1 + i * .02)) * g / (square.sqrt() + .03)
        elif kind == "adadelta":
            square = .83 * square + .17 * g.square()
            delta = (other + .03).sqrt() / (square + .03).sqrt() * g
            other = .83 * other + .17 * delta.square()
            update = lr * delta
        else:
            square = .83 * square + .17 * g.square()
            if kind == "centered":
                other = .83 * other + .17 * g
                velocity = .4 * velocity + g / ((square - other.square()).sqrt() + .03)
                update = lr * velocity
            else:
                update = lr * g / (square.sqrt() + .03)
        p = p - update
        torch.testing.assert_close(p, native)
        record(f"{key}.step{i+1}", native)
    state = opt.state[native]
    for name, value in state.items():
        if name != "step":
            record(f"{key}.{name}", value)
    gp, glr = torch.autograd.grad(p.square().sum(), (original, lr))
    record(key + ".dp", gp)
    record(key + ".dlr", glr)


for precision in (torch.float32, torch.float64):
    for algorithm in ("adagrad", "adadelta", "rmsprop", "centered"):
        run(algorithm, precision)

path = Path(__file__).resolve().parents[1] / "tests/fixtures/functional_adaptive_cpu.txt"
path.write_text(f"# PyTorch {torch.__version__}, CPU\n" + "\n".join(output) + "\n", encoding="utf-8")
