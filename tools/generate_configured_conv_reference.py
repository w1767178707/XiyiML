"""Native PyTorch CPU padding policies / convolution joint derivatives.

same/valid/nonzero policies use actual nn.ConvNd; explicit asymmetric pairs
are an extension, compared with the primary functional pad + conv composition.
"""
from pathlib import Path
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
rows=[f"# PyTorch {torch.__version__}; CPU; one thread", "# Native Conv1/2/3d padding policies; explicit positive pairs use pad+conv"]
def emit(name,x):
    rows.append(name+'|'+','.join(format(v,'.17g') for v in x.detach().flatten().tolist()))
def parameter(shape,shift,dtype):
    count=1
    for n in shape:count*=n
    return torch.tensor([((i*17+3)%37)*.017-.3+shift for i in range(count)],dtype=dtype).reshape(shape).requires_grad_()

for d in [1,2,3]:
    for dtype,suffix in [(torch.float64,'f64'),(torch.float32,'f32')]:
        for case in ['same_zero','same_reflect','sym_replicate','sym_circular','valid','explicit']:
            name=f'd{d}.{case}.{suffix}'
            kernel=[3 if case=='sym_replicate' else 2]*d
            dilation=[2 if case=='valid' else 1]*d
            if case=='same_zero' and d>1:dilation[0]=2
            stride=[2 if case.startswith('sym_') else 1]*d
            mode={'same_reflect':'reflect','sym_replicate':'replicate','sym_circular':'circular','explicit':'circular'}.get(case,'zeros')
            padding='same' if case.startswith('same_') else 'valid' if case=='valid' else tuple([2 if case=='sym_replicate' else 1]*d)
            x=parameter([1,4]+[4,5,4][:d],.11,dtype)
            w=parameter([4,2]+kernel,-.03,dtype)
            b=parameter([4],.01,dtype)
            if case=='explicit':
                pairs=[[1,0],[0,2],[2,1]][:d]
                pad=[p for pair in reversed(pairs) for p in pair]
                out=getattr(F,f'conv{d}d')(F.pad(x,pad,mode='circular'),w,b,stride=stride,dilation=dilation,groups=2)
            else:
                cls=getattr(torch.nn,f'Conv{d}d')
                module=cls(4,4,kernel,stride=stride,padding=padding,dilation=dilation,groups=2,bias=True,padding_mode=mode,dtype=dtype)
                # nn.Module's actual _conv_forward policy with explicit leaves.
                out=module._conv_forward(x,w,b)
            for k,v in [('x',x),('w',w),('b',b),('out',out),('shape',torch.tensor(out.shape))]:emit(name+'.'+k,v)
            objective=out.tanh().square().sum()
            grads=torch.autograd.grad(objective,[x,w,b],create_graph=True)
            dot=0
            for i,g in enumerate(grads):
                emit(name+f'.g{i}',g)
                v=torch.tensor([.1+(j%17)*.03 for j in range(g.numel())],dtype=dtype).reshape(g.shape)
                dot=dot+(g*v).sum()
            for i,h in enumerate(torch.autograd.grad(dot,[x,w,b])):emit(name+f'.h{i}',h)

for low,suffix in [(torch.bfloat16,'bf16'),(torch.float16,'f16')]:
    x=torch.tensor([i*.02-.2 for i in range(24)],dtype=torch.float32).reshape(1,2,3,4).requires_grad_()
    w=torch.tensor([i*.01-.1 for i in range(16)],dtype=torch.float32).reshape(2,2,2,2).requires_grad_()
    layer=torch.nn.Conv2d(2,2,2,padding='same',padding_mode='reflect')
    with torch.autocast('cpu',dtype=low):out=layer._conv_forward(x,w,None)
    gradients=torch.autograd.grad(out.float().square().sum(),[x,w])
    emit(f'amp.{suffix}.out',out)
    for i,g in enumerate(gradients):emit(f'amp.{suffix}.g{i}',g)

path=Path(__file__).resolve().parents[1]/'tests/fixtures/configured_conv_cpu.txt'
path.write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(f'wrote {len(rows)-2} arrays to {path}')
