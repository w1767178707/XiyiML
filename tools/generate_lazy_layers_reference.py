"""Actual PyTorch CPU Lazy layers after deterministic parameter assignment.

Dry forwards initialize native layers; running statistics are then reset to
compare our explicit materialize operation (which does not consume a batch).
"""
from pathlib import Path
import torch

torch.set_num_threads(1)
rows=[f"# PyTorch {torch.__version__}; CPU; one thread", "# Native Lazy modules, explicit weights; materialize statistics independently reset"]
def emit(name,value):
    rows.append(name+'|'+','.join(format(float(v),'.17g') for v in value.detach().reshape(-1).tolist()))
for dtype,suffix in [(torch.float64,'f64'),(torch.float32,'f32')]:
    constructors={'linear':(lambda:torch.nn.LazyLinear(4,dtype=dtype),(2,3))}
    for d in [1,2,3]:
        constructors[f'conv{d}']=(lambda d=d:getattr(torch.nn,f'LazyConv{d}d')(6,2,groups=2,dtype=dtype),(2,4)+((3,)*d))
        constructors[f'transpose{d}']=(lambda d=d:getattr(torch.nn,f'LazyConvTranspose{d}d')(6,2,stride=2,padding=1,output_padding=1,groups=2,dtype=dtype),(2,4)+((2,)*d))
        normshape={1:(2,3,4),2:(2,3,2,3),3:(2,3,2,2,2)}[d]
        constructors[f'bn{d}']=(lambda d=d:getattr(torch.nn,f'LazyBatchNorm{d}d')(eps=.003,momentum=None,dtype=dtype),normshape)
        constructors[f'in{d}']=(lambda d=d:getattr(torch.nn,f'LazyInstanceNorm{d}d')(eps=.003,momentum=.2,affine=True,track_running_stats=True,dtype=dtype),normshape)
    for case,(factory,shape) in constructors.items():
        name=case+'.'+suffix
        count=1
        for d in shape:count*=d
        x=torch.tensor([((i*17+3)%37)*.05-.7 for i in range(count)],dtype=dtype).reshape(shape).requires_grad_()
        module=factory()
        with torch.no_grad():module(x)
        if hasattr(module,'reset_running_stats'):module.reset_running_stats()
        with torch.no_grad():
            for index,p in enumerate(module.parameters()):
                values=[((i*13+5)%29)*.02-.2+index*.07 for i in range(p.numel())]
                p.copy_(torch.tensor(values,dtype=dtype).reshape(p.shape))
        emit(name+'.x',x)
        for key,value in module.state_dict().items():emit(name+'.state.'+key,value)
        y=module(x)
        emit(name+'.out',y)
        for key,value in module.named_buffers():emit(name+'.buffer.'+key,value)
        seed=torch.tensor([.2+i*.003 for i in range(y.numel())],dtype=dtype).reshape(y.shape)
        objective=(y.square()*seed).sum()
        args=[x]+list(module.parameters())
        gradients=torch.autograd.grad(objective,args,create_graph=True)
        dot=0
        for i,g in enumerate(gradients):
            emit(name+f'.g{i}',g)
            v=torch.tensor([.11+j*.015 for j in range(g.numel())],dtype=dtype).reshape(g.shape)
            dot=dot+(g*v).sum()
        for i,h in enumerate(torch.autograd.grad(dot,args,allow_unused=True)):
            emit(name+f'.h{i}',torch.zeros_like(args[i]) if h is None else h)
path=Path(__file__).resolve().parents[1]/'tests/fixtures/lazy_layers_cpu.txt'
path.write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(f'wrote {len(rows)-2} arrays to {path}')
