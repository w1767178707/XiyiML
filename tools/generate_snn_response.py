"""Independent CPU autograd references for sampled SRM and perfect IF."""
from pathlib import Path
import torch

torch.set_default_dtype(torch.float64)
rows = [f"# PyTorch {torch.__version__}, float64 CPU"]


def record(key, items):
    for i, item in enumerate(items):
        values = ",".join(map(repr, item.detach().flatten().tolist()))
        rows.append(f"{key}.{i}\t{values}")


def spike(x):
    soft = torch.sigmoid(4 * x)
    return (x >= 0).double() + (soft - soft.detach())


def reference(detach):
    x = torch.tensor([[1., .2], [1.75, .4], [0., 1.3], [1., -.5], [.5, 1.], [.6, .75], [2., .25]], requires_grad=True)
    eps = torch.tensor([[.25, .1, .05], [.625, .25, .125], [.875, .5, .25]], requires_grad=True)
    eta = torch.tensor([-.7, -.35, -.125, -.05], requires_grad=True)
    theta = torch.tensor([.5, .125], requires_grad=True)
    parameters = [x, eps, eta, theta]
    age = torch.full((2,), 2)
    outputs = []
    for t in range(len(x)):
        bank = eps[age]
        u = .1 + sum(bank[:, k]*x[t-k] for k in range(min(t+1, 3)))
        threshold = .85
        for k, previous in enumerate(reversed(outputs[-4:])):
            feedback = previous.detach() if detach else previous
            u = u + feedback * eta[k]
            if k < len(theta):
                threshold = threshold + feedback * theta[k]
        s = spike(u - threshold) * (age >= 1)
        outputs.append(s)
        age = torch.where(s.bool(), 0, (age+1).clamp(max=2))
    spikes = torch.stack(outputs)
    loss = (spikes * torch.arange(1, 15).reshape(7, 2) / 17).sum() + .375*u.sum()
    grad = torch.autograd.grad(loss, parameters, create_graph=True)
    hvp = torch.autograd.grad(sum((i+1)*g.sum() for i,g in enumerate(grad)), parameters)
    record(f"srm{int(detach)}", [spikes, u, *grad, *hvp])


for detach in [False, True]:
    reference(detach)

x = torch.tensor([2., 8., 4., -2., 3., 1., 1.], requires_grad=True)
v = torch.tensor(-.25, requires_grad=True)
v0 = v
left = torch.tensor(0.)
trace = []
for current in x:
    if left.item() >= .75:
        left = left - .75
        s = torch.tensor(0.)
    else:
        h = v + (current + .25) / 2 * (.75 - left)
        s = spike(h - .5)
        v = h - s * (h + .25)
        left = s*1.125
    trace.append(torch.stack([s, v, left]))
states = torch.stack(trace)
grad = torch.autograd.grad(states[:, 0].sum() + .25*v + .5*left, [x,v0])
record("pif", [*states.T, *grad])
(Path(__file__).resolve().parents[1]/"tests/fixtures/snn_response.tsv").write_text("\n".join(rows)+"\n", encoding="utf8")
