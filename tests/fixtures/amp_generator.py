"""PyTorch CPU autocast and GradScaler oracle (no runtime Python dependency)."""
from pathlib import Path
import torch

torch.set_num_threads(1)
rows=[f"# PyTorch {torch.__version__}; CPU; one thread; FP32 masters"]
def emit(name,x):
    if not isinstance(x,torch.Tensor): x=torch.tensor(x,dtype=torch.float64)
    rows.append(name+'|'+','.join(format(v,'.17g') for v in x.detach().flatten().tolist()))
for name,dtype in [('bf16',torch.bfloat16),('f16',torch.float16)]:
    a=torch.tensor([[-.3,.2,.7],[.5,-.6,.1]],requires_grad=True)
    b=torch.tensor([[.4,-.2],[.8,.1],[-.5,.6]],requires_grad=True)
    bias=torch.tensor([.15,-.12],requires_grad=True)
    target=torch.tensor([[.2,-.4],[.1,.3]])
    with torch.autocast('cpu',dtype=dtype):
        out=a@b
        loss=torch.nn.functional.mse_loss(out,target)
        linear=torch.nn.functional.linear(a,b.T,bias)
    emit(name+'.matmul',out);emit(name+'.mse',loss);emit(name+'.linear',linear)
    for i,g in enumerate(torch.autograd.grad(loss,[a,b])):emit(name+f'.g{i}',g)
    x=torch.arange(18,dtype=torch.float32).reshape(1,2,3,3)/16-.5
    w=torch.arange(16,dtype=torch.float32).reshape(2,2,2,2)/32-.2
    cb=torch.tensor([.12,-.08])
    with torch.autocast('cpu',dtype=dtype): conv=torch.nn.functional.conv2d(x,w,cb)
    emit(name+'.conv',conv)
    h=a.detach().to(dtype)
    layer=torch.nn.LayerNorm(3)
    with torch.autocast('cpu',dtype=dtype):
        norm=layer(h)
        ce=torch.nn.functional.cross_entropy(h,torch.tensor([2,1]))
    emit(name+'.norm',norm);emit(name+'.ce',ce)

p=torch.nn.Parameter(torch.tensor([.5,-.2])); q=torch.nn.Parameter(torch.tensor([.8]))
o=torch.optim.SGD([p,q],lr=.1,momentum=.9)
s=torch.amp.GradScaler('cpu',init_scale=8,growth_interval=2)
for i in range(8):
    o.zero_grad(set_to_none=True);s.scale(p.sum())
    p.grad=torch.tensor([.25+i*.03,-.4+i*.02])*s.get_scale()
    if i in [2,6]:p.grad[0]=float('inf')
    if i%2:s.unscale_(o)
    s.step(o);s.update()
    emit(f'scaler{i}.parameters',torch.cat([p,q]));emit(f'scaler{i}.scale',s.get_scale())
    emit(f'scaler{i}.tracker',s.state_dict()['_growth_tracker'])
    emit(f'scaler{i}.momentum',o.state[p]['momentum_buffer'])
for name,init,growth,backoff,overflow in [('growth_double_factor',3.,1.1,.5,False),('backoff_double_factor',1e30,2.,1e-50,True),('growth_huge_double_factor',1e-40,1e40,.5,False)]:
    p=torch.nn.Parameter(torch.tensor([1.]));o=torch.optim.SGD([p],lr=.1)
    s=torch.amp.GradScaler('cpu',init_scale=init,growth_factor=growth,backoff_factor=backoff,growth_interval=1)
    s.scale(p.sum());p.grad=torch.tensor([float('inf') if overflow else 0.])
    s.step(o);s.update();emit(name,s.get_scale())
Path(__file__).with_name('amp_cpu.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(f'wrote {len(rows)-1} arrays')
