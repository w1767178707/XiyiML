"""CELU native references use alpha=.75, which is exactly binary-representable.
The independent alpha=.7 reference uses the analytic derivative; native 2.14
narrows alpha to F32 in part of its F64 backward and differs by about 1e-8.
"""
from pathlib import Path
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
rows = [f'# PyTorch {torch.__version__}; CPU; threads=1; F32/F64',
        '# analytic_alpha uses explicit mathematical CELU derivatives (native F32 alpha-backward narrowing excluded)']

def emit(name, value):
    rows.append(name+'|'+','.join(format(v,'.17g') for v in value.detach().flatten().tolist()))

def check(name, y, x):
    emit(name+'.out', y)
    weights = torch.arange(y.numel(),dtype=y.dtype).reshape(y.shape)*.02+.7
    gs = torch.autograd.grad((y.square()*weights).sum(),x,create_graph=True)[0]
    emit(name+'.g', gs)
    direction = torch.arange(x.numel(),dtype=x.dtype).reshape(x.shape)*.03+.2
    hs = torch.autograd.grad((gs*direction).sum(),x,create_graph=True)[0]
    emit(name+'.h', hs)
    if hs.requires_grad:
        third = torch.autograd.grad((hs*direction).sum(),x,allow_unused=True)[0]
    else:
        third = None
    emit(name+'.third', torch.zeros_like(x) if third is None else third)

functions = {
    'celu':lambda x:F.celu(x,.75),
    'threshold':lambda x:F.threshold(x,.15,-.2),
    'softshrink':lambda x:F.softshrink(x,.5),
    'hardshrink':lambda x:F.hardshrink(x,.5),
    'leaky':lambda x:F.leaky_relu(x,.2),
    'elu':lambda x:F.elu(x,.75),
}
for dtype,suffix in [(torch.float64,'64'),(torch.float32,'32')]:
    for name,function in functions.items():
        x=torch.tensor([-2.,-.5,-.2,-0.,0.,.15,.5,1.3,2.,-.8,.2,.6],dtype=dtype).reshape(3,4).requires_grad_()
        check(name+suffix,function(x.T),x)
    for shape in [(3,2,2),(2,3,2,2)]:
        x=(torch.arange(torch.tensor(shape).prod().item(),dtype=dtype)*.13-.8).reshape(shape).requires_grad_()
        check('softmax'+str(len(shape))+suffix,torch.nn.Softmax2d()(x.transpose(-2,-1)),x)
    x=(torch.arange(24,dtype=dtype)*.07-.5).reshape(2,6,2).requires_grad_()
    check('unflatten'+suffix,torch.nn.Unflatten(-2,(2,-1))(x.transpose(0,2)),x)

limits=torch.tensor([-float('inf'),-.5,-0.,0.,.5,float('inf'),float('nan')],dtype=torch.float64,requires_grad=True)
for name,function in functions.items():
    y=function(limits)
    emit(name+'.limits',y)
    emit(name+'.limits_g',torch.autograd.grad(y.sum(),limits)[0])

x=torch.tensor([-.8,-.2,0.,.3],dtype=torch.float64)
alpha=.7
emit('analytic_alpha.out',torch.where(x<=0,alpha*torch.expm1(x/alpha),x))
emit('analytic_alpha.first',torch.where(x<=0,torch.exp(x/alpha),torch.ones_like(x)))
emit('analytic_alpha.second',torch.where(x<0,torch.exp(x/alpha)/alpha,torch.zeros_like(x)))

for dtype,suffix in [(torch.float16,'16'),(torch.bfloat16,'bf16')]:
    for name,function in [
        ('celu',lambda x:F.celu(x,.75)),
        ('threshold',lambda x:F.threshold(x,.15,-.2)),
        ('softshrink',lambda x:F.softshrink(x,.15)),
        ('hardshrink',lambda x:F.hardshrink(x,.15)),
    ]:
        x=torch.tensor([.15,-.15,.4,-.4,0.],dtype=dtype,requires_grad=True)
        y=function(x)
        emit(name+suffix+'.out',y)
        emit(name+suffix+'.g',torch.autograd.grad(y.sum(),x)[0])
    for name,v,function in [
        ('tiny_leaky',-1.,lambda x:F.leaky_relu(x,1e-8)),
        ('tiny_elu',0.,lambda x:F.elu(x,1e-8)),
        ('tail_elu',-20.,lambda x:F.elu(x,.75)),
        ('tail_celu',-20.,lambda x:F.celu(x,.75)),
    ]:
        x=torch.tensor([v],dtype=dtype,requires_grad=True)
        y=function(x)
        emit(name+suffix+'.out',y)
        emit(name+suffix+'.g',torch.autograd.grad(y,x,grad_outputs=torch.tensor([65504.],dtype=dtype))[0])

Path(__file__).with_name('nn_activations_cpu.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(f'{len(rows)-2} reference arrays')
