"""CPU oracle; fixed originals, auxiliary magnitudes and spectral vectors.

WeightNorm native VJPs are compared separately; higher derivatives use the same
explicit norm formula when this Torch build has no native double backward.
"""
from pathlib import Path
import math
import torch
import torch.nn.functional as F
from torch.nn.utils.parametrizations import _SpectralNorm
torch.set_num_threads(1)
rows=[f'# PyTorch {torch.__version__}; CPU float64; 1 thread; fixed parametrization state']
def leaf(shape,offset):
 return torch.tensor([math.sin(i*.23+offset)*.6 for i in range(math.prod(shape))],dtype=torch.float64).reshape(shape).requires_grad_()
def emit(name,x):rows.append(name+'='+','.join(f'{v:.17g}' for v in x.detach().flatten().tolist()))
def derivatives(name,y,inputs,higher=True):
 emit(name+'.output',y)
 loss=y.tanh().square().sum()
 g=torch.autograd.grad(loss,inputs,create_graph=higher)
 for i,x in enumerate(g):emit(name+f'.grad{i}',x)
 if higher:
  dot=sum((x*.2).sum() for x in g)
  for i,x in enumerate(torch.autograd.grad(dot,inputs)):emit(name+f'.hvp{i}',x)
for dim in [None,0,1]:
 name='weight.'+str(dim)
 v=leaf([3,4],.2);x=leaf([2,4],.4);b=leaf([3],.7)
 axes=None if dim is None else tuple(i for i in range(v.ndim) if i!=dim)
 norm=torch.linalg.vector_norm(v,dim=axes,keepdim=dim is not None)
 g=(norm.detach()*torch.linspace(.7,1.1,norm.numel(),dtype=torch.float64).reshape(norm.shape)).requires_grad_()
 emit(name+'.g',g)
 native=torch._weight_norm(v,g,-1 if dim is None else dim)
 derivatives(name+'.native',F.linear(x,native,b),[v,g,x,b],False)
 ref=v*g/norm
 derivatives(name,F.linear(x,ref,b),[v,g,x,b])
for dim in [0,1]:
 for training in [False,True]:
  name=f'spectral.{dim}.{int(training)}'
  v=leaf([3,4],.2);x=leaf([2,4],.4);b=leaf([3],.7)
  matrix=v.movedim(dim,0).flatten(1)
  u=F.normalize(leaf([matrix.shape[0]],.3).detach(),dim=0)
  z=F.normalize(leaf([matrix.shape[1]],.8).detach(),dim=0)
  emit(name+'.u0',u);emit(name+'.v0',z)
  sn=_SpectralNorm(v,n_power_iterations=2,dim=dim,eps=1e-12)
  sn._u.copy_(u);sn._v.copy_(z);sn.train(training)
  normalized=sn(v)
  emit(name+'.u',sn._u);emit(name+'.v',sn._v)
  derivatives(name,F.linear(x,normalized,b),[v,x,b])
v=leaf([2,3,4],.2)
matrix=v.movedim(1,0).flatten(1)
u=F.normalize(leaf([3],.3).detach(),dim=0);z=F.normalize(leaf([8],.8).detach(),dim=0)
sn=_SpectralNorm(v,n_power_iterations=2,dim=1,eps=1e-12);sn._u.copy_(u);sn._v.copy_(z)
emit('spectral.nd.u0',u);emit('spectral.nd.v0',z)
derivatives('spectral.nd',sn(v),[v])
norm=torch.linalg.vector_norm(v,dim=(0,2),keepdim=True)
g=(norm.detach()*.8).requires_grad_();emit('weight.nd.g',g)
derivatives('weight.nd',v*g/norm,[v,g])
for name,shape,op in [
 ('positive',[2,3],lambda v:F.softplus(v)+.1),
 ('unit',[2,3],lambda v:F.normalize(v,dim=-1,eps=1e-8)),
 ('symmetric',[3,3],lambda v:(v+v.T)*.5),
 ('cayley',[2,3,3],lambda v:torch.linalg.solve(torch.eye(3)+(v-v.transpose(-1,-2))*.5,torch.eye(3)-(v-v.transpose(-1,-2))*.5)),
]:
 v=leaf(shape,.2);derivatives(name,op(v),[v])
Path(__file__).with_name('fixtures').joinpath('parametrizations_cpu.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(rows[0],'; arrays',len(rows)-1)
