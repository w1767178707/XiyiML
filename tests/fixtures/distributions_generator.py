"""PyTorch CPU density/entropy/CDF/KL and differentiable-parameter references."""
from pathlib import Path
import torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
rows=[f"# PyTorch {torch.__version__}; CPU float64; distributions"]
def emit(name,x):
    rows.append(name+'='+','.join(f'{v:.17g}' for v in x.detach().flatten().tolist()))
def leaf(x): return torch.tensor(x,requires_grad=True)
def check(name,inputs,out):
    emit(name+'.value',out)
    gs=torch.autograd.grad(out.tanh().square().sum(),inputs,create_graph=True,allow_unused=True)
    dot=sum((g*(torch.arange(g.numel(),dtype=g.dtype).reshape(g.shape)*.07+.13)).sum() for g in gs if g is not None)
    hs=torch.autograd.grad(dot,inputs,allow_unused=True,retain_graph=True)
    for i,(g,h) in enumerate(zip(gs,hs)):
        emit(name+f'.grad{i}',torch.zeros_like(inputs[i]) if g is None else g)
        emit(name+f'.hvp{i}',torch.zeros_like(inputs[i]) if h is None else h)
def scalar_case(name,cls,second=True):
    a=leaf([[-.4],[.7]]) if name in ('normal','laplace','lognormal','uniform') else leaf([[.8],[1.6]])
    b=leaf([[.8,1.2,1.7]])
    x=leaf([[.2,.6,1.1],[.8,1.3,2.1]])
    if name=='uniform':a=leaf([[-1.],[-.5]]);b=leaf([[2.,2.5,3.]])
    d=cls(a,b) if second else cls(a)
    xs=[a,b,x] if second else [a,x]
    check(name+'.log_prob',xs,d.log_prob(x))
    for attr in ['mean','variance','entropy']:
        out=getattr(d,attr);out=out() if callable(out) else out
        emit(name+'.'+attr,out)
    if name!='laplace':check(name+'.cdf',xs,d.cdf(x))
    p=leaf([[.1,.4,.8]])
    check(name+'.icdf',([a,b,p] if second else [a,p]),d.icdf(p))
    q=cls(a-.4,b*1.3) if name=='uniform' else cls(a*.3+.4,b*1.3) if second else cls(a*1.3+.2)
    check(name+'.kl',([a,b] if second else [a]),torch.distributions.kl_divergence(d,q))
for name,cls,second in [('normal',torch.distributions.Normal,True),('uniform',torch.distributions.Uniform,True),('laplace',torch.distributions.Laplace,True),('lognormal',torch.distributions.LogNormal,True),('exponential',torch.distributions.Exponential,False)]:
    scalar_case(name,cls,second)
for mode in ['probs','logits']:
    p=leaf([[.2,.7,.4],[.6,.3,.8]]) if mode=='probs' else leaf([[-2.,.4,1.2],[.7,-1.8,.2]])
    d=torch.distributions.Bernoulli(**{mode:p});x=torch.tensor([[0.,1.,1.],[1.,0.,1.]])
    check('bernoulli.'+mode,[p],d.log_prob(x).add(d.entropy()))
    q=torch.distributions.Bernoulli(logits=p*.7+.3)
    check('bernoulli.kl.'+mode,[p],torch.distributions.kl_divergence(d,q))
    emit('bernoulli.mean.'+mode,d.mean);emit('bernoulli.variance.'+mode,d.variance)
    d=torch.distributions.Categorical(**{mode:p});x=torch.tensor([[0,2],[1,1],[2,0]])
    check('categorical.'+mode,[p],d.log_prob(x).add(d.entropy()))
    q=torch.distributions.Categorical(logits=p*.7+.3)
    check('categorical.kl.'+mode,[p],torch.distributions.kl_divergence(d,q))
    oh=torch.distributions.OneHotCategorical(**{mode:p})
    check('onehot.'+mode,[p],oh.log_prob(torch.nn.functional.one_hot(x,3).to(p.dtype)).add(oh.entropy()))
    emit('onehot.mean.'+mode,oh.mean);emit('onehot.variance.'+mode,oh.variance)
a=leaf([[.2,.4,.7],[.9,-.4,-.3]]);b=leaf([.8,1.2,1.5]);x=leaf([[[.3,.8,-.1],[.2,.5,.7]],[[.5,.4,.6],[.8,.7,-.6]]])
d=torch.distributions.Independent(torch.distributions.Normal(a,b),1)
check('independent',[a,b,x],d.log_prob(x).add(d.entropy()))
for name,cls in [('gamma',torch.distributions.Gamma),('beta',torch.distributions.Beta)]:
    a=leaf([[.7],[2.4]]);b=leaf([[.8,1.4,2.3]])
    x=leaf([[.2,.6,1.1],[.8,1.3,2.1]]) if name=='gamma' else leaf([[.1,.3,.6],[.8,.2,.7]])
    d=cls(a,b);q=cls(a*.6+.4,b*1.2+.3)
    check(name+'.density',[a,b,x],d.log_prob(x).add(d.entropy()))
    check(name+'.kl',[a,b],torch.distributions.kl_divergence(d,q))
    emit(name+'.mean',d.mean);emit(name+'.variance',d.variance)
a=leaf([[.7,1.3,2.2],[1.5,.8,3.2]])
x=leaf([[[.2,.3,.5],[.4,.1,.5]],[[.1,.2,.7],[.5,.3,.2]]])
d=torch.distributions.Dirichlet(a);q=torch.distributions.Dirichlet(a*.6+.4)
check('dirichlet.density',[a,x],d.log_prob(x).add(d.entropy()))
check('dirichlet.kl',[a],torch.distributions.kl_divergence(d,q))
emit('dirichlet.mean',d.mean);emit('dirichlet.variance',d.variance)
p=leaf([[-2.,float('-inf'),.8],[float('-inf'),.4,-.3]])
x=torch.tensor([[0,1],[2,2]])
d=torch.distributions.Categorical(logits=p);q=torch.distributions.Categorical(logits=p*.6+.4)
check('categorical.masked',[p],d.log_prob(x).add(d.entropy()))
emit('categorical.masked_kl.native_value',torch.distributions.kl_divergence(d,q))
# Native 2.14 masked KL has NaN gradients from -inf - -inf. Use the equivalent
# finite two-category distribution as the independent derivative reference.
finite=torch.stack([p[0,[0,2]],p[1,[1,2]]])
check('categorical.masked_kl',[p],torch.distributions.kl_divergence(torch.distributions.Categorical(logits=finite),torch.distributions.Categorical(logits=finite*.6+.4)))
oh=torch.distributions.OneHotCategorical(logits=p)
check('onehot.masked',[p],oh.log_prob(torch.nn.functional.one_hot(x,3).to(p.dtype)).add(oh.entropy()))
Path(__file__).with_name('distributions_cpu.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(rows[0],'; arrays:',len(rows)-1)
