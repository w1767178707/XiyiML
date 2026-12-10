"""Independent PyTorch CPU references for additional continuous families.

Interior native densities/stats/CDFs/quantiles are used. Native Torch's Cauchy
inverse endpoints have rounded-tangent artifacts; endpoint limit tests are
analytic. HalfCauchy and Weibull KL use explicit expectation identities because
Torch 2.14 has no registered native pair. Random streams are not compared.
"""
from pathlib import Path
import math
import torch
from torch.distributions import Cauchy, HalfCauchy, HalfNormal, Gumbel, Weibull, Kumaraswamy

torch.set_num_threads(1)
rows = [f"# PyTorch {torch.__version__}; CPU; one thread; interior AD; explicit formulas for extra KL"]
def emit(name, tensor):
    rows.append(name + "|" + ",".join(format(v, ".17g") for v in tensor.detach().reshape(-1).tolist()))

families = [Cauchy, HalfCauchy, HalfNormal, Gumbel, Weibull, Kumaraswamy]
def make_parameters(family, dtype):
    if family in [Cauchy, Gumbel]:
        return [torch.tensor([[-.3], [.4]], dtype=dtype, requires_grad=True),
                torch.tensor([[.7, 1.1, 1.4]], dtype=dtype, requires_grad=True)]
    if family in [HalfCauchy, HalfNormal]:
        return [torch.tensor([[.7, 1.1, 1.4]], dtype=dtype, requires_grad=True)]
    return [torch.tensor([[[.8], [1.4]]], dtype=dtype).reshape(2, 1).requires_grad_(),
            torch.tensor([[1.2, 1.7, 2.3]], dtype=dtype, requires_grad=True)]

def hvp(name, y, params):
    emit(name + '.out', y)
    objective = (y.square() * torch.linspace(.7, 1.2, y.numel(), dtype=y.dtype).reshape(y.shape)).sum()
    gs = torch.autograd.grad(objective, params, create_graph=True, allow_unused=True)
    direction = 0
    for i, (p, g) in enumerate(zip(params, gs)):
        if g is None: g = torch.zeros_like(p)
        emit(name + f'.g{i}', g)
        v = torch.linspace(.2, .45, p.numel(), dtype=y.dtype).reshape(p.shape)
        direction = direction + (g * v).sum()
    hs = torch.autograd.grad(direction, params, allow_unused=True, retain_graph=True)
    for i, (p, h) in enumerate(zip(params, hs)):
        emit(name + f'.h{i}', torch.zeros_like(p) if h is None else h)

for dtype, suffix in [(torch.float64, '64'), (torch.float32, '32')]:
    for family in families:
        ps = make_parameters(family, dtype)
        d = family(*ps)
        shape = tuple(d.batch_shape)
        name = family.__name__ + suffix
        xdata = torch.linspace(.15, .75, math.prod(shape), dtype=dtype)
        if family in [Cauchy, Gumbel]: xdata = xdata * 2 - .7
        # Noncontiguous values preserve the logical shape.
        x = xdata.reshape(shape).T.contiguous().T.requires_grad_()
        p = torch.linspace(.12, .87, math.prod(shape), dtype=dtype).reshape(shape).requires_grad_()
        hvp(name+'.logprob', d.log_prob(x), ps+[x])
        hvp(name+'.cdf', d.cdf(x), ps+[x])
        hvp(name+'.icdf', d.icdf(p), ps+[p])
        if family != Cauchy and family != HalfCauchy:
            hvp(name+'.stats', torch.stack([d.mean, d.variance, d.entropy()]), ps)
        else:
            hvp(name+'.entropy', d.entropy(), ps)
        qs = [v.detach().clone().add(.25).requires_grad_() for v in ps]
        q = family(*qs)
        if family == Kumaraswamy: continue
        if family == HalfCauchy:
            kl = 2 * (ps[0] + qs[0]).log() - (4 * ps[0] * qs[0]).log()
        elif family == Weibull:
            a, k = ps; b, l = qs
            ratio = l/k
            kl = (k/l).log() + l * (b/a).log() + .5772156649015329 * (ratio - 1) + ((a/b).log()*l + torch.lgamma(1+ratio)).exp() - 1
        else:
            kl = torch.distributions.kl_divergence(d, q)
        hvp(name+'.kl', kl, ps+qs)

Path(__file__).with_name('real_distributions_cpu.txt').write_text('\n'.join(rows)+'\n', encoding='utf-8')
print(len(rows)-1, 'reference arrays')
