"""PyTorch CPU packed reflectors and diagnostic solver oracle.

ormqr HVP uses an explicit independent product of H=I-tau*v*v.T; native forward
is checked after explicit batch expansion. Cholesky-ex derivatives use the
selected-triangle mathematical projection rather than native symmetric extension.
"""
from pathlib import Path
import torch
torch.set_num_threads(1)
rows=[f'# PyTorch {torch.__version__}; CPU; threads=1; F32/F64',
      '# ormqr derivatives: explicit reflector product; chol-ex derivatives: selected-triangle projection']
def emit(n,x): rows.append(n+'|'+','.join(format(v,'.17g') for v in x.detach().flatten().tolist()))
def param(shape,shift,dtype):
    count=1
    for n in shape: count*=n
    return torch.tensor([((i*37+3)*(i*73+11)%883)*.003-.9+shift for i in range(count)],dtype=dtype).reshape(shape).requires_grad_()
def check(n,y,xs):
    emit(n+'.out',y)
    gs=torch.autograd.grad(y.square().sum(),xs,create_graph=True)
    dot=0
    for i,g in enumerate(gs):
        emit(n+f'.g{i}',g)
        v=torch.arange(g.numel(),dtype=g.dtype).reshape(g.shape)*.03+.2
        dot=dot+(g*v).sum()
    hs=torch.autograd.grad(dot,xs,allow_unused=True)
    for i,(h,x) in enumerate(zip(hs,xs)): emit(n+f'.h{i}',torch.zeros_like(x) if h is None else h)
def full_q(a,t):
    m=a.shape[-2]
    q=torch.eye(m,dtype=a.dtype).expand(a.shape[:-2]+(m,m))
    for i in range(t.shape[-1]):
        v=torch.cat([torch.zeros(a.shape[:-2]+(i,),dtype=a.dtype),torch.ones(a.shape[:-2]+(1,),dtype=a.dtype),a[...,i+1:,i]],-1)
        h=torch.eye(m,dtype=a.dtype)-t[...,i,None,None]*(v[...,None]*v[...,None,:])
        q=q@h
    return q
for dtype,suffix in [(torch.float64,'64'),(torch.float32,'32')]:
    for i,shape in enumerate([(4,3),(3,5),(2,3,2)]):
        a=param(shape,.2,dtype)
        h,t=torch.geqrf(a)
        emit(f'geqrf{i}{suffix}.a',h); emit(f'geqrf{i}{suffix}.tau',t)
    a=param((2,3,4),-.2,dtype); t=param((2,2),.5,dtype)
    h=a.transpose(-2,-1)
    q=torch.linalg.householder_product(h,t)
    explicit=full_q(h,t)[...,:3]
    torch.testing.assert_close(q,explicit,rtol=5e-5,atol=1e-6)
    check('product'+suffix,q,[a,t])
    a=param((1,4,2),-.1,dtype); t=param((1,2),.4,dtype)
    for left in [True,False]:
        for trans in [False,True]:
            b=param((3,4,2) if left else (3,2,4),.3,dtype)
            q=full_q(a,t)
            if trans:q=q.transpose(-2,-1)
            y=q@b if left else b@q
            native=torch.ormqr(a.expand(3,4,2),t.expand(3,2),b,left=left,transpose=trans)
            torch.testing.assert_close(native,y,rtol=5e-5,atol=1e-5)
            check(f'orm{int(left)}{int(trans)}'+suffix,y,[a,t,b])
    a=param((2,1,3,3),.1,dtype)
    a=(a.detach()+torch.eye(3,dtype=dtype)*4).requires_grad_()
    for left in [True,False]:
        b=param((1,4,3,2) if left else (1,4,2,3),.2,dtype)
        result=torch.linalg.solve_ex(a,b,left=left)
        emit(f'solve{int(left)}{suffix}.info',result.info)
        check(f'solve{int(left)}{suffix}',result.result,[a,b])
    a=param((2,3,3),.1,dtype)
    a=(a.detach()+torch.eye(3,dtype=dtype)*4).requires_grad_()
    result=torch.linalg.inv_ex(a)
    emit('inverse'+suffix+'.info',result.info)
    check('inverse'+suffix,result.inverse,[a])
    a=torch.tensor([[[4.,20.,30.],[.2,5.,40.],[-.1,.3,6.]],[[3.,-10.,-20.],[.1,4.,-30.],[.2,-.1,5.]]],dtype=dtype,requires_grad=True)
    off=torch.tril(a,-1)
    symmetric=off+off.transpose(-2,-1)+torch.diag_embed(a.diagonal(dim1=-2,dim2=-1))
    for upper in [False,True]:
        matrix=a.transpose(-2,-1) if upper else a
        result=torch.linalg.cholesky_ex(matrix,upper=upper)
        expected=torch.linalg.cholesky_ex(symmetric,upper=upper).L
        torch.testing.assert_close(result.L,expected)
        emit(f'chol{int(upper)}{suffix}.info',result.info)
        check(f'chol{int(upper)}{suffix}',expected,[a])
a=torch.zeros(2,1,dtype=torch.float64,requires_grad=True)
t=torch.ones(1,dtype=torch.float64,requires_grad=True)
check('singular_product',full_q(a,t)[...,:1],[a,t])
a=torch.tensor([[[1.,0.],[0.,1.]],[[1.,2.],[2.,4.]],[[0.,1.],[0.,2.]]],dtype=torch.float64)
b=torch.ones(3,2,1,dtype=torch.float64)
emit('singular.info',torch.linalg.solve_ex(a,b).info)
a=torch.tensor([[[1.,0.],[0.,1.]],[[1.,2.],[2.,1.]],[[0.,0.],[0.,1.]]],dtype=torch.float64)
emit('nonspd.info',torch.linalg.cholesky_ex(a).info)
Path(__file__).with_name('householder_cpu.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(f'{len(rows)-2} reference arrays')
