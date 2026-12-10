"""PyTorch CPU oracle for exact remainder and floating representation tools."""
from pathlib import Path
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
import torch

torch.set_num_threads(1)
rows=[f'# PyTorch {torch.__version__}; CPU; threads=1; F32/F64/I64/half']
def emit(name,x):
    values=x.detach().flatten().tolist()
    rows.append(name+'|'+','.join(str(int(v)) if isinstance(v,(int,bool)) else format(v,'.17g') for v in values))
def check(name,y,xs):
    emit(name+'.out',y)
    gs=torch.autograd.grad(y.square().sum(),xs,create_graph=True)
    dot=0
    for i,g in enumerate(gs):
        emit(name+f'.g{i}',g)
        dot=dot+(g*(torch.arange(g.numel(),dtype=g.dtype).reshape(g.shape)*.03+.2)).sum()
    hs=torch.autograd.grad(dot,xs,allow_unused=True) if dot.requires_grad else [None]*len(xs)
    for i,(h,x) in enumerate(zip(hs,xs)):
        emit(name+f'.h{i}',torch.zeros_like(x) if h is None else h)
for dtype,suffix in [(torch.float64,'64'),(torch.float32,'32')]:
    a=torch.tensor([[-2.3],[1.7]],dtype=dtype,requires_grad=True)
    b=torch.tensor([[-.7,1.2,2.8]],dtype=dtype,requires_grad=True)
    for name in ['remainder','fmod','copysign']:
        check(name+suffix,getattr(torch,name)(a,b),[a,b])
    emit('floor'+suffix,torch.floor_divide(a,b))
    for name in ['trunc','frac']:
        check(name+suffix,getattr(torch,name)(a.T),[a])
    check('round'+suffix,torch.round(a.T,decimals=1),[a])
    m,e=torch.frexp(a.T)
    check('frexp'+suffix,m,[a]);emit('frexp'+suffix+'.e',e)
    check('ldexp'+suffix,torch.ldexp(a.expand(2,3),torch.tensor([[-2,0,3]])),[a])
    values=torch.tensor([-0.,0.,-1.,1.,-torch.finfo(dtype).tiny,torch.finfo(dtype).tiny,
                         -float('inf'),float('inf'),float('nan')],dtype=dtype)
    emit('signbit'+suffix,torch.signbit(values))
    emit('nextup'+suffix,torch.nextafter(values,torch.full_like(values,float('inf'))))
    emit('nextdown'+suffix,torch.nextafter(values,torch.full_like(values,-float('inf'))))
ints=torch.tensor([[-9223372036854775808,9223372036854775807],[(1<<60)+1,-((1<<60)+1)]],dtype=torch.int64)
divisors=torch.tensor([[3,-3],[7,-7]],dtype=torch.int64)
for name in ['remainder','fmod','floor_divide']:emit('integer.'+name,getattr(torch,name)(ints,divisors))
values=torch.tensor([-0.,-1.,1.,float('inf'),-float('inf'),float('nan')],dtype=torch.float64)
other=torch.tensor([2.,float('inf'),0.,2.,-2.,1.],dtype=torch.float64)
for name in ['remainder','fmod','floor_divide']:emit('limits.'+name,getattr(torch,name)(values,other))
for dtype,name in [(torch.float16,'f16'),(torch.bfloat16,'bf16')]:
    values=torch.tensor([-float('inf'),-torch.finfo(dtype).max,-1.,-0.,0.,1.,torch.finfo(dtype).max,float('inf')],dtype=dtype)
    for direction,suffix in [(float('inf'),'up'),(-float('inf'),'down')]:
        out=torch.nextafter(values,torch.full_like(values,direction))
        emit(name+'.next'+suffix+'.bits',out.view(torch.int16).to(torch.int64)&65535)
with localcontext() as ctx:
    ctx.prec=800
    for d in [309,318,323,324]:
        xs=[1.234567891234e-300,-1.234567891234e-300,5e-324,-5e-324,1e-323]
        reference=[float(Decimal.from_float(x).quantize(Decimal(1).scaleb(-d),rounding=ROUND_HALF_EVEN)) for x in xs]
        emit(f'round_decimal_math.{d}',torch.tensor(reference,dtype=torch.float64))
rows.insert(1,'# round_decimal_math: Python Decimal exact binary input with 800-digit precision; native overflowing decimal kernel not used')
Path(__file__).with_name('number_ops_cpu.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(f'{sum(not s.startswith("#") for s in rows)} reference arrays')
