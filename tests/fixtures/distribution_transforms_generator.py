"""PyTorch CPU transforms/mixtures with nonuniform mixed HVP references."""
from pathlib import Path
import torch
from torch.distributions import *
from torch.distributions.transforms import *

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
rows=[f"# PyTorch {torch.__version__}; CPU float64; threads=1"]
def emit(name,x):
    rows.append(name+'|'+','.join(format(v,'.17g') for v in x.detach().reshape(-1).tolist()))
def leaf(values,shape): return torch.tensor(values).reshape(shape).requires_grad_()
def seq(shape,shift=0.):
    n=1
    for d in shape:n*=d
    return leaf([(i%11)*.07-.3+shift for i in range(n)],shape)
def check(name,out,inputs):
    emit(name+'.out',out)
    gs=torch.autograd.grad(out.tanh().square().sum(),inputs,create_graph=True,retain_graph=True,allow_unused=True)
    dot=torch.zeros(())
    for i,(x,g) in enumerate(zip(inputs,gs)):
        g=torch.zeros_like(x) if g is None else g
        emit(f'{name}.g{i}',g)
        dot=dot+(g*(torch.arange(x.numel()).reshape(x.shape)*.027+.19)).sum()
    hs=torch.autograd.grad(dot,inputs,retain_graph=True,allow_unused=True) if dot.requires_grad else (None,)*len(inputs)
    for i,(x,h) in enumerate(zip(inputs,hs)):emit(f'{name}.h{i}',torch.zeros_like(x) if h is None else h)

for name,t in [('exp',ExpTransform()),('sigmoid',SigmoidTransform()),('tanh',TanhTransform()),('softplus',SoftplusTransform()),('power',PowerTransform(-1.7))]:
    x=leaf([.3,.8,1.4] if name=='power' else [-.7,.2,1.3],[3])
    y=t(x)
    check('transform.'+name,torch.cat([y,t.inv(y),t.log_abs_det_jacobian(x,y)]),[x])
x=seq([2,3]);a=leaf([-.2,.3],[2,1]);s=leaf([-1.3,.7,1.7],[1,3])
t=AffineTransform(a,s);y=t(x)
check('transform.affine',torch.cat([y.flatten(),t.inv(y).flatten(),t.log_abs_det_jacobian(x,y).flatten()]),[x,a,s])
t=ComposeTransform([AffineTransform(a,s),TanhTransform(),AffineTransform(torch.tensor(.2),torch.tensor(1.3))]);y=t(x)
check('transform.compose',torch.cat([y.flatten(),t.inv(y).flatten(),t.log_abs_det_jacobian(x,y).flatten()]),[x,a,s])

l=leaf([-.2,.3],[2,1]);s=leaf([.7,1.1,1.4],[1,3]);a=leaf([-.2,.1,.3],[3]);b=leaf([1.2,.8,1.4],[3]);x=seq([4,2,3],.3)
d=TransformedDistribution(Normal(l,s),[TanhTransform(),AffineTransform(a,b)])
check('distribution.scalar',d.log_prob(x),[l,s,a,b,x])
check('distribution.cdf',d.cdf(x),[l,s,a,b,x])
p=leaf([.2,.5,.8],[3]);check('distribution.icdf',d.icdf(p),[l,s,a,b,p])
l=seq([2,1,3]);s=seq([1,2,3],1.);x=seq([4,1,2,3],1.4)
d=TransformedDistribution(Independent(Normal(l,s),1),[AffineTransform(torch.tensor(.2),torch.tensor(1.3)),ExpTransform()])
check('distribution.vector',d.log_prob(x),[l,s,x])
l=seq([2,3]);x=seq([4,2,3],.4);d=TransformedDistribution(MultivariateNormal(l,scale_tril=torch.eye(3)*1.2),[TanhTransform()])
check('distribution.mvn',d.log_prob(x),[l,x])
l=leaf([.2],[]);s=leaf([.9],[]);a=seq([2,3]);b=leaf([.7,1.1,1.4],[3]);x=seq([2,3],.6)
d=TransformedDistribution(Normal(l,s),[AffineTransform(a,b)])
check('distribution.expand',d.log_prob(x),[l,s,a,b,x])

l=seq([2,1,3]);s=seq([1,3],1.);w=seq([1,4,3]);x=seq([5,1,4],.6)
d=MixtureSameFamily(Categorical(logits=w),Normal(l,s))
check('mixture.scalar',d.log_prob(x),[l,s,w,x]);emit('mixture.scalar.mean',d.mean);emit('mixture.scalar.variance',d.variance)
check('mixture.cdf',d.cdf(x),[l,s,w,x])
l=seq([2,3,2]);s=seq([3,2],1.);w=seq([3]);x=seq([4,2,2],.6)
d=MixtureSameFamily(Categorical(logits=w),Independent(Normal(l,s),1))
check('mixture.vector',d.log_prob(x),[l,s,w,x]);emit('mixture.vector.mean',d.mean);emit('mixture.vector.variance',d.variance)
l=seq([3,2]);w=seq([2,1,3]);x=seq([4,2,1,2],.6)
d=MixtureSameFamily(Categorical(logits=w),MultivariateNormal(l,scale_tril=torch.eye(2)*1.2))
check('mixture.mvn',d.log_prob(x),[l,w,x]);emit('mixture.mvn.mean',d.mean);emit('mixture.mvn.variance',d.variance)

Path(__file__).with_name('distribution_transforms_cpu.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(f'wrote {len(rows)-1} arrays')

