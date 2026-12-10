"""Development-only PyTorch CPU oracle; Rust reads the committed TSV."""
from pathlib import Path
import torch
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
rows = [f"# torch={torch.__version__}; dtype=f64; device=cpu; threads=1"]
def put(name,t):
    rows.append("\t".join((name,",".join(map(str,t.shape)),",".join(format(v,".17g") for v in t.detach().reshape(-1).tolist()))))
for name,shape in [('tall',(4,3)),('wide',(3,4)),('square',(3,3)),('batch',(2,4,3))]:
    torch.manual_seed(193)
    a=torch.randn(shape,requires_grad=True)
    put(name+'_a',a)
    u,s,vh=torch.linalg.svd(a,full_matrices=False)
    # canonical U signs, identical to the Rust contract
    pivots=u.abs().argmax(dim=-2,keepdim=True)
    signs=u.gather(-2,pivots).sign().squeeze(-2).detach()
    u=u*signs.unsqueeze(-2);vh=vh*signs.unsqueeze(-1)
    put(name+'_u',u);put(name+'_s',s);put(name+'_vh',vh)
    for suffix,out in [('u',u),('s',s),('vh',vh)]:
        weights=torch.arange(out.numel(),dtype=out.dtype).reshape(out.shape)*0.07+0.1
        put(name+'_'+suffix+'_da',torch.autograd.grad((out*weights).sum(),a,retain_graph=True)[0])
    put(name+'_svdsq_da',torch.autograd.grad(s.square().sum(),a,retain_graph=True)[0])
    p=torch.linalg.pinv(a)
    put(name+'_pinv',p)
    put(name+'_pinv_da',torch.autograd.grad(p.square().sum(),a,retain_graph=True)[0])
    b=torch.randn((*shape[:-2],shape[-2],2),requires_grad=True)
    put(name+'_b',b)
    result=torch.linalg.lstsq(a,b,driver='gelsd')
    put(name+'_solution',result.solution);put(name+'_residuals',result.residuals);put(name+'_rank',result.rank);put(name+'_singular',result.singular_values)
    ga,gb=torch.autograd.grad(result.solution.square().sum(),(a,b),retain_graph=True)
    put(name+'_lstsq_da',ga);put(name+'_lstsq_db',gb)
    put(name+'_norm_fro',torch.linalg.matrix_norm(a,ord='fro'));put(name+'_norm_nuc',torch.linalg.matrix_norm(a,ord='nuc'))
    put(name+'_cond',torch.linalg.cond(a))
for name,values,shape in [('deficient',[1.,2.,3.,2.,4.,6.],(2,3)),('zero',[0.]*6,(3,2)),('repeated',[2.,0.,0.,2.],(2,2))]:
    a=torch.tensor(values).reshape(shape).requires_grad_()
    put(name+'_a',a);put(name+'_s',torch.linalg.svdvals(a));put(name+'_pinv',torch.linalg.pinv(a));put(name+'_rank',torch.linalg.matrix_rank(a))
    put(name+'_pinv_da',torch.autograd.grad(torch.linalg.pinv(a).square().sum(),a,retain_graph=True)[0])
a=torch.tensor([[2.,.3],[.1,.5],[.2,-.4]],requires_grad=True)
p=torch.linalg.pinv(a,rtol=.4)
weights=torch.arange(p.numel(),dtype=p.dtype).reshape(p.shape)*.13+.2
put('truncated_a',a);put('truncated_pinv',p)
put('truncated_pinv_da',torch.autograd.grad((p*weights).sum(),a)[0])
x=torch.tensor([[0.2,-0.7,1.3],[1.1,0.4,-0.5]],requires_grad=True)
for order in [0.,1.,2.,3.5,-1.,-2.,float('inf'),-float('inf')]:
    result=torch.linalg.vector_norm(x,ord=order,dim=-1)
    key=str(order)
    put('vnorm_'+key,result)
    g=torch.autograd.grad(result.sum(),x,retain_graph=True,allow_unused=True)[0]
    put('vnorm_'+key+'_dx', torch.zeros_like(x) if g is None else g)
Path(__file__).with_name('linalg_decompositions_cpu.tsv').write_text('\n'.join(rows)+'\n',encoding='utf-8')
