"""Independent PyTorch CPU oracle for elementary functions, VJPs and HVPs."""
from pathlib import Path
import torch

torch.set_num_threads(1)
rows = [f"# PyTorch {torch.__version__}; CPU; one thread; F32/F64"]

def emit(name, x):
    rows.append(name + '|' + ','.join(format(v, '.17g') for v in x.detach().flatten().tolist()))

def check(name, y, xs):
    emit(name + '.out', y)
    gs = torch.autograd.grad(y.square().sum(), xs, create_graph=True)
    dot = 0
    for i, g in enumerate(gs):
        emit(name + f'.g{i}', g)
        direction = torch.arange(g.numel(), dtype=g.dtype).reshape(g.shape) * .03 + .2
        dot = dot + (direction * g).sum()
    hs = torch.autograd.grad(dot, xs, allow_unused=True)
    for i, (h, x) in enumerate(zip(hs, xs)):
        emit(name + f'.h{i}', torch.zeros_like(x) if h is None else h)

names = ['tan','asin','acos','atan','sinh','cosh','asinh','acosh','atanh','exp2','log2','log10']
for dtype, suffix in [(torch.float64, '64'), (torch.float32, '32')]:
    for name in names:
        shift = 1.6 if name == 'acosh' else (1.2 if name in ['log2','log10'] else 0.)
        x = torch.tensor([(i%7)*.17-.4+shift for i in range(6)], dtype=dtype).reshape(2,3).requires_grad_()
        check(name + suffix, getattr(torch, name)(x.T), [x])
    a = torch.tensor([-.4,.7], dtype=dtype).reshape(2,1).requires_grad_()
    b = torch.tensor([-.8,.3,1.2], dtype=dtype).reshape(1,3).requires_grad_()
    check('atan2'+suffix, torch.atan2(a,b), [a,b])
    check('hypot'+suffix, torch.hypot(a,b), [a,b])

limits = [-float('inf'),-2.,-1.,-0.,0.,1.,2.,float('inf'),float('nan')]
x = torch.tensor(limits, dtype=torch.float64, requires_grad=True)
for name in names:
    y = getattr(torch,name)(x)
    emit(name+'.limits',y)
    emit(name+'.limits_grad',torch.autograd.grad(y.sum(),x)[0])

y = torch.tensor([0.,-0.,0.,-0.,0.,float('inf'),1.,float('nan')], dtype=torch.float64,requires_grad=True)
x = torch.tensor([0.,0.,-0.,-0.,1.,1.,float('inf'),1.], dtype=torch.float64,requires_grad=True)
for name in ['atan2','hypot']:
    z = getattr(torch,name)(y,x)
    emit(name+'.limits',z)
    for i,g in enumerate(torch.autograd.grad(z.sum(),[y,x])):
        emit(name+f'.limits_g{i}',g)
a = torch.tensor([1e-30,1e-20],dtype=torch.float32,requires_grad=True)
b = a.detach().clone().requires_grad_()
for i,g in enumerate(torch.autograd.grad(torch.atan2(a,b).sum(),[a,b])):
    emit(f'atan2.tiny_g{i}',g)
a = torch.tensor([1.401298464324817e-45],dtype=torch.float32,requires_grad=True)
b = a.detach().clone().requires_grad_()
emit('hypot.subnormal',torch.hypot(a,b))
for i,g in enumerate(torch.autograd.grad(torch.hypot(a,b).sum(),[a,b])):
    emit(f'hypot.subnormal_g{i}',g)
for name, value, seed in [('atan',400.,65504.),('asinh',400.,65504.),('acosh',400.,65504.),
                          ('exp2',-30.,65504.),('sinh',20.,5.960464477539063e-8),
                          ('cosh',20.,5.960464477539063e-8)]:
    x = torch.tensor([value],dtype=torch.float16,requires_grad=True)
    y = getattr(torch,name)(x)
    emit(name+'.half_tail',y)
    emit(name+'.half_tail_grad',torch.autograd.grad(y,x,torch.full_like(x,seed))[0])
Path(__file__).with_name('elementary_cpu.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(f'{len(rows)-1} reference arrays')
