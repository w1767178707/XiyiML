"""PyTorch CPU count-law oracle, with explicit analytic endpoint extensions.

Binomial's native probs endpoints use clipped logits; exact mass limits below
are independent mathematical references. Native Poisson xlogy(0,0) backward is
NaN: the rate=0,count=0 finite derivative -1 is an independent analytic limit.
"""
from pathlib import Path
import torch
from torch.distributions import Poisson, Binomial, NegativeBinomial, Geometric, kl_divergence

torch.set_num_threads(1)
rows = [f"# PyTorch {torch.__version__}; CPU; threads=1; F32/F64",
        "# endpoint mass/finite derivatives are independent analytic limits, not native clipped logits",
        "# Binomial probs log-PMF/entropy HVP: independent smooth log formula; native abs/clamp logit=0 has an incorrect second derivative"]
def emit(name,x):
    rows.append(name+'|'+','.join(format(v,'.17g') for v in x.detach().reshape(-1).tolist()))
def check(name,y,xs):
    emit(name+'.out',y)
    w=torch.linspace(.7,1.2,y.numel(),dtype=y.dtype).reshape(y.shape)
    gs=torch.autograd.grad((y.square()*w).sum(),xs,create_graph=True,allow_unused=True)
    dot=0
    for i,(x,g) in enumerate(zip(xs,gs)):
        if g is None:g=x*0
        emit(name+f'.g{i}',g)
        v=torch.linspace(.2,.45,x.numel(),dtype=x.dtype).reshape(x.shape)
        dot=dot+(g*v).sum()
    hs=torch.autograd.grad(dot,xs,allow_unused=True,retain_graph=True)
    for i,(x,h) in enumerate(zip(xs,hs)):
        emit(name+f'.h{i}',torch.zeros_like(x) if h is None else h)
def binomial_log(n,p,x):
    return torch.lgamma(n+1)-torch.lgamma(x+1)-torch.lgamma(n-x+1)+x*p.log()+(n-x)*(-p).log1p()
for dtype,suffix in [(torch.float64,'64'),(torch.float32,'32')]:
    rate=torch.tensor([[.7],[3.2]],dtype=dtype,requires_grad=True)
    values=torch.tensor([[0.,1.,4.],[2.,3.,5.]],dtype=dtype)
    d=Poisson(rate)
    check('poisson.log'+suffix,d.log_prob(values),[rate])
    check('poisson.stats'+suffix,d.mean+d.variance,[rate])
    q=torch.tensor([1.2,2.7,4.],dtype=dtype,requires_grad=True)
    check('poisson.kl'+suffix,kl_divergence(d,Poisson(q)),[rate,q])
    for family,cls in [('binomial',Binomial),('nb',NegativeBinomial)]:
        n=torch.tensor([[7.],[11.]],dtype=dtype,requires_grad=True)
        p=torch.tensor([.2,.5,.8],dtype=dtype,requires_grad=True)
        d=cls(n,probs=p)
        y=binomial_log(n,p,values) if family=='binomial' else d.log_prob(values)
        torch.testing.assert_close(y,d.log_prob(values))
        native_g=torch.autograd.grad(d.log_prob(values).sum(),[n,p],retain_graph=True)
        math_g=torch.autograd.grad(y.sum(),[n,p],retain_graph=True)
        for actual,expected in zip(native_g,math_g):torch.testing.assert_close(actual,expected)
        check(family+'.log'+suffix,y,[n,p])
        check(family+'.stats'+suffix,d.mean+d.variance,[n,p])
        logits=torch.tensor([-.7,.3,1.2],dtype=dtype,requires_grad=True)
        d=cls(n,logits=logits)
        check(family+'.logits'+suffix,d.log_prob(values),[n,logits])
    p=torch.tensor([.2,.5,.8],dtype=dtype,requires_grad=True)
    d=Binomial(torch.full([3],7.,dtype=dtype),probs=p)
    support=torch.arange(8,dtype=dtype)[:,None]
    logs=binomial_log(torch.full([3],7.,dtype=dtype),p,support)
    entropy=-(logs.exp()*logs).sum(0)
    torch.testing.assert_close(entropy,d.entropy())
    check('binomial.entropy'+suffix,entropy,[p])
    q=torch.tensor([.3,.7,.6],dtype=dtype,requires_grad=True)
    check('binomial.kl'+suffix,kl_divergence(d,Binomial(torch.full([3],7.,dtype=dtype),probs=q)),[p,q])
    d=Geometric(probs=p)
    check('geo.log'+suffix,d.log_prob(values),[p])
    check('geo.stats'+suffix,d.mean+d.variance,[p])
    check('geo.entropy'+suffix,d.entropy(),[p])
    check('geo.kl'+suffix,kl_divergence(d,Geometric(probs=q)),[p,q])
    logits=torch.tensor([-.7,.3,1.2],dtype=dtype,requires_grad=True)
    d=Geometric(logits=logits)
    check('geo.logits'+suffix,d.log_prob(values),[logits])

emit('poisson.zero.log',torch.tensor([0.,-float('inf')],dtype=torch.float64))
emit('poisson.zero.grad',torch.tensor([-1.],dtype=torch.float64))
emit('binomial.endpoint.log',torch.tensor([0.,0.,-float('inf'),-float('inf')],dtype=torch.float64))
emit('binomial.endpoint.grad',torch.tensor([-3.,3.],dtype=torch.float64))
Path(__file__).with_name('count_distributions_cpu.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(f'{len(rows)-3} reference arrays')
