"""PyTorch CPU reference for eight polynomial bases and four Bessel functions.

Native special polynomial kernels do not register input derivatives. Values are
checked natively; derivative references use independent defining recurrences.
Native I1 freezes its first derivative at zero; our unscaled I1 additionally
uses the analytic extension I1'''(0)=3/8, checked separately in Rust.
"""
from pathlib import Path
import torch

torch.set_num_threads(1)
rows = [f"# PyTorch {torch.__version__}; CPU; one thread; F32/F64",
        "# polynomial AD: independent defining recurrence; native forward checked"]
names = ['chebyshev_polynomial_t','chebyshev_polynomial_u','chebyshev_polynomial_v','chebyshev_polynomial_w',
         'hermite_polynomial_h','hermite_polynomial_he','laguerre_polynomial_l','legendre_polynomial_p']

def emit(name,x):
    rows.append(name+'|'+','.join(format(v,'.17g') for v in x.detach().reshape(-1).tolist()))

def polynomial(x,n,name):
    prev=x*0+1
    if n==0:return prev
    current={'chebyshev_polynomial_t':x,'chebyshev_polynomial_u':2*x,'chebyshev_polynomial_v':2*x-1,
             'chebyshev_polynomial_w':2*x+1,'hermite_polynomial_h':2*x,'hermite_polynomial_he':x,
             'laguerre_polynomial_l':1-x,'legendre_polynomial_p':x}[name]
    for k in range(1,n):
        if name.startswith('chebyshev'): nxt=2*x*current-prev
        elif name=='hermite_polynomial_h':nxt=2*x*current-2*k*prev
        elif name=='hermite_polynomial_he':nxt=x*current-k*prev
        elif name=='laguerre_polynomial_l':nxt=((2*k+1-x)*current-k*prev)/(k+1)
        else:nxt=((2*k+1)*x*current-k*prev)/(k+1)
        prev,current=current,nxt
    return current

def check(name,y,x):
    emit(name+'.out',y)
    g=torch.autograd.grad(y.square().sum(),x,create_graph=True)[0]
    emit(name+'.grad',g)
    v=torch.arange(x.numel(),dtype=x.dtype).reshape(x.shape)*.03+.2
    h=torch.autograd.grad((g*v).sum(),x,allow_unused=True)[0] if g.requires_grad else None
    emit(name+'.hvp',torch.zeros_like(x) if h is None else h)

for dtype,suffix in [(torch.float64,'64'),(torch.float32,'32')]:
    for name in names:
        for n in [0,1,4,7]:
            x=torch.tensor([-.8,-.3,0.,.2,.5,.9],dtype=dtype).reshape(2,3).requires_grad_()
            y=polynomial(x.T,n,name)
            native=getattr(torch.special,name)(x.detach().T,n)
            torch.testing.assert_close(y.detach(),native,rtol=1e-5 if dtype==torch.float32 else 1e-11,atol=2e-5 if dtype==torch.float32 else 1e-11)
            check(f'{name}.{n}.{suffix}',y,x)
    for name in ['i0','i1','i0e','i1e']:
        x=torch.tensor([-8.,-2.,-.01,0.,.01,.3,2.,8.],dtype=dtype).reshape(2,4).requires_grad_()
        check(name+'.'+suffix,getattr(torch.special,name)(x.T),x)

for name in ['i0','i1','i0e','i1e']:
    x=torch.tensor([-700.,-100.,-32.,-1e-6,0.,1e-6,32.,32.001,100.,700.],dtype=torch.float64)
    emit(name+'.wide',getattr(torch.special,name)(x))
    x=torch.tensor([-float('inf'),-1e300,-1000.,-0.,0.,1000.,1e300,float('inf'),float('nan')],dtype=torch.float64)
    emit(name+'.limits',getattr(torch.special,name)(x))

for name in names:
    x=torch.tensor([-float('inf'),float('nan'),0.,1.,-1.,float('inf')],dtype=torch.float64)
    emit(name+'.constant',getattr(torch.special,name)(x,0))

Path(__file__).with_name('orthogonal_special_cpu.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(f'{len(rows)-2} reference arrays')
