"""CPU oracle for grid/affine sampling, unpooling and signed Lp pooling."""
from pathlib import Path
import math
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
rows=[f"# PyTorch {torch.__version__}; CPU float64; one thread; grid native first derivatives (no native double backward)"]
def tensor(shape,offset=0):
    return torch.tensor([math.sin(i*.17+offset)*.8 for i in range(math.prod(shape))],dtype=torch.float64).reshape(shape).requires_grad_()
def emit(name,out,inputs):
    loss=out.tanh().square().sum()
    grads=torch.autograd.grad(loss,inputs)
    for label,value in [('out',out)]+[(f'g{i}',g) for i,g in enumerate(grads)]:
        rows.append(name+'.'+label+'='+','.join(f'{v:.17g}' for v in value.detach().flatten().tolist()))
for d in [2,3]:
    shape=[1,2,3,4] if d==2 else [1,2,2,3,4]
    gridshape=[1,2,3,2] if d==2 else [1,2,2,2,3]
    for mode in ['bilinear','nearest']+(['bicubic'] if d==2 else []):
        for padding in ['zeros','border','reflection']:
            for align in [False,True]:
                x=tensor(shape,.3)
                g=torch.tensor([math.sin(i*.47+.2)*1.7 for i in range(math.prod(gridshape))],dtype=torch.float64).reshape(gridshape).requires_grad_()
                emit(f'grid{d}_{mode}_{padding}_{int(align)}',F.grid_sample(x,g,mode=mode,padding_mode=padding,align_corners=align),[x,g])
for d,size in [(2,[2,1,2,3]),(3,[2,1,2,1,3])]:
    for align in [False,True]:
        theta=tensor([2,d,d+1],.1)
        emit(f'affine{d}_{int(align)}',F.affine_grid(theta,size,align_corners=align),[theta])
for d,shape in [(1,[1,2,7]),(2,[1,2,5,7]),(3,[1,1,3,5,7])]:
    x=tensor(shape,.3)
    pool=getattr(F,f'max_pool{d}d');unpool=getattr(F,f'max_unpool{d}d')
    pooled,indices=pool(x,2,2,return_indices=True)
    value=pooled.detach().requires_grad_()
    emit(f'unpool{d}',unpool(value,indices,2,2,output_size=shape),[value])
    rows.append(f'unpool{d}.input='+','.join(f'{v:.17g}' for v in value.detach().flatten().tolist()))
    rows.append(f'unpool{d}.indices='+','.join(str(v) for v in indices.flatten().tolist()))
for d,shape in [(1,[1,2,5]),(2,[1,1,3,5]),(3,[1,1,3,3,5])]:
    for p in [1.5,2.,3.]:
        for ceil in [False,True]:
            x=(tensor(shape,.3).abs()+.2).detach().requires_grad_()
            op=getattr(F,f'lp_pool{d}d')
            emit(f'lp{d}_{p}_{int(ceil)}',op(x,p,2,2,ceil_mode=ceil),[x])
for d,shape,size in [(1,[1,2,5],[3]),(2,[1,1,3,5],[2,3]),(3,[1,1,3,3,5],[2,2,3])]:
    x=tensor(shape,.3)
    emit(f'area{d}',F.interpolate(x,size=size,mode='area'),[x])
Path(__file__).with_name('image_sampling_cpu.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(rows[0],'; arrays:',len(rows)-1)
