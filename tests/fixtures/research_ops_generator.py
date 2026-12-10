"""PyTorch CPU oracle for differentiable arithmetic and product features.

Native torch.vander in 2.14 has an in-place version error during backward.
Its forward is checked directly; derivative references use independent explicit
polynomial powers, including their analytic extension at zero.
"""
from pathlib import Path
import torch

torch.set_num_threads(1)
rows = [f"# PyTorch {torch.__version__}; CPU; threads=1; F32/F64",
        "# vander gradients/HVP: independent explicit-power polynomial; native forward checked"]

def emit(name, x):
    rows.append(name + '|' + ','.join(format(v, '.17g') for v in x.detach().reshape(-1).tolist()))

def param(shape, shift, dtype):
    count = 1
    for d in shape:
        count *= d
    return torch.tensor([(i % 7) * .17 - .4 + shift for i in range(count)], dtype=dtype).reshape(shape).requires_grad_()

def check(name, y, xs):
    emit(name + '.out', y)
    gs = torch.autograd.grad(y.square().sum(), xs, create_graph=True)
    directional = 0
    for i, g in enumerate(gs):
        emit(name + f'.g{i}', g)
        v = torch.arange(g.numel(), dtype=g.dtype).reshape(g.shape) * .03 + .2
        directional = directional + (g * v).sum()
    hs = torch.autograd.grad(directional, xs, allow_unused=True)
    for i, (h, x) in enumerate(zip(hs, xs)):
        emit(name + f'.h{i}', torch.zeros_like(x) if h is None else h)

for dtype, suffix in [(torch.float64, '64'), (torch.float32, '32')]:
    a = param([2, 1], 0., dtype)
    b = param([1, 3], .15, dtype)
    check('log' + suffix, torch.logaddexp(a, b), [a, b])
    check('log2' + suffix, torch.logaddexp2(a, b), [a, b])
    a = param([2, 3], 0., dtype)
    b = param([2], .1, dtype)
    check('kron' + suffix, torch.kron(a.T.contiguous(), b), [a, b])
    a = torch.tensor([-.4, 0., .3, .8], dtype=dtype, requires_grad=True)
    for increasing in [True, False]:
        exponents = list(range(5)) if increasing else list(range(4, -1, -1))
        y = torch.stack([a ** k for k in exponents], 1)
        torch.testing.assert_close(y.detach(), torch.vander(a.detach(), N=5, increasing=increasing))
        check('vander' + str(int(increasing)) + suffix, y, [a])
    a = param([2, 1], .1, dtype)
    b = param([1, 3], .3, dtype)
    w = torch.tensor([[.2], [.8]], dtype=dtype, requires_grad=True)
    check('lerp' + suffix, torch.lerp(a, b, w), [a, b, w])
    check('lerps' + suffix, torch.lerp(a, b, -.7), [a, b])
    a = param([2, 1], .1, dtype)
    b = param([1, 3], .3, dtype)
    c = param([2, 3], 1.2, dtype)
    check('cmul' + suffix, torch.addcmul(a, b, c, value=-.7), [a, b, c])
    check('cdiv' + suffix, torch.addcdiv(a, b, c, value=.4), [a, b, c])

a = torch.tensor([float('inf'), -float('inf'), float('inf'), -float('inf'), float('nan'), 1000., -1000.], dtype=torch.float64, requires_grad=True)
b = torch.tensor([float('inf'), -float('inf'), 1., 1., 2., 1000., -1000.], dtype=torch.float64, requires_grad=True)
for name, function in [('limits', torch.logaddexp), ('limits2', torch.logaddexp2)]:
    y = function(a, b)
    emit(name + '.out', y)
    for i, g in enumerate(torch.autograd.grad(y.sum(), [a, b])):
        emit(name + f'.g{i}', g)

Path(__file__).with_name('research_ops_cpu.txt').write_text('\n'.join(rows) + '\n', encoding='utf-8')
print(f'{len(rows)-2} reference arrays')
