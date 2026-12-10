"""PyTorch CPU F16/BF16 bit conversion and differentiable arithmetic references."""
from pathlib import Path
import math
import random
import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
rows=[f"# PyTorch {torch.__version__}; CPU one thread; half storage, no autocast"]
def emit(name, values):
    if isinstance(values, torch.Tensor): values=values.detach().reshape(-1).tolist()
    rows.append(name+'|'+','.join(format(v,'.17g') if isinstance(v,float) else str(v) for v in values))

edge=[0.,-0.,1.,-1.,65504.,65519.,65520.,-65520.,1e40,-1e40,math.inf,-math.inf]
for p in [-149,-134,-133,-132,-127,-126,-25,-24,-23,-15,-14,-13]:
    edge.extend([2.**p,-2.**p,1.5*2.**p,-1.5*2.**p])
for p in [-11,-8]:
    for base in [1.,2.,-1.,-2.]:
        edge.extend([base+2.**p,base+2.**p+2.**-40,base+2.**p-2.**-40])
random.seed(908)
for _ in range(1000): edge.append(math.ldexp(random.uniform(-2.,2.),random.randrange(-150,130)))
emit('cast.input',edge)
for name,dtype in [('f16',torch.float16),('bf16',torch.bfloat16)]:
    t=torch.tensor(edge).to(dtype)
    emit(name+'.bits',[v & 65535 for v in t.view(torch.int16).tolist()])
    emit(name+'.values',t.to(torch.float64))
    x=torch.tensor([.25,-.5,1.5,2.,-.75,.125],dtype=dtype).reshape(2,3).requires_grad_()
    w=torch.tensor([.5,-.25,1.,.75,-.5,.125],dtype=dtype).reshape(3,2).requires_grad_()
    out=x@w
    emit(name+'.mm',out)
    objective=out.sin().square().sum()
    g=torch.autograd.grad(objective,[x,w],create_graph=True)
    direction=sum((v*(torch.arange(v.numel(),dtype=dtype).reshape(v.shape)*.125+.25)).sum() for v in g)
    h=torch.autograd.grad(direction,[x,w])
    for i,(a,b) in enumerate(zip(g,h)):
        emit(f'{name}.g{i}',a)
        emit(f'{name}.h{i}',b)
    emit(name+'.nonlinear',x.exp().log1p().sigmoid())
Path(__file__).with_name('half_dtypes_cpu.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(f'wrote {len(rows)-1} arrays')
