"""CPU oracle. Native EmbeddingBag first VJPs; compositional higher AD below.

The native embedding_bag backward in this Torch baseline does not provide double
backward. Its smooth-case HVP oracle therefore uses equivalent indexed reductions.
Random kernels have a different RNG; RReLU training is checked by mask invariants.
"""
from pathlib import Path
import math
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
rows=[f"# PyTorch {torch.__version__}; CPU float64; 1 thread; native bag VJP, equivalent indexed-reduction HVP"]
def leaf(shape,offset=0):
    return torch.tensor([math.sin(i*.21+offset)*.6 for i in range(math.prod(shape))],dtype=torch.float64).reshape(shape).requires_grad_()
def emit(name,t):
    rows.append(name+'='+','.join(f'{x:.17g}' for x in t.detach().flatten().tolist()))
def derivatives(name,y,inputs,higher=True):
    emit(name+'.output',y)
    loss=y.tanh().square().sum()
    g=torch.autograd.grad(loss,inputs,create_graph=higher)
    for i,t in enumerate(g):emit(name+f'.grad{i}',t)
    if higher:
        dot=sum((t*.2).sum() for t in g)
        for i,t in enumerate(torch.autograd.grad(dot,inputs)):emit(name+f'.hvp{i}',t)

ids=torch.tensor([1,0,2,1,4,3,0,2],dtype=torch.long)
offsets=torch.tensor([0,3,3,5,8])
for name,mode,freq,weighted in [('sum','sum',False,True),('mean','mean',False,False),('frequency','mean',True,False),('weighted_frequency','sum',True,True),('max','max',False,False)]:
    weight=leaf([6,3],.3)
    if mode=='max':
        with torch.no_grad():weight[2,0]=weight[1,0]
    psw=leaf([8],.9) if weighted else None
    inputs=[weight]+([psw] if weighted else [])
    y=F.embedding_bag(ids,weight,offsets,mode=mode,scale_grad_by_freq=freq,padding_idx=0,include_last_offset=True,per_sample_weights=psw)
    derivatives('bag.'+name,y,inputs,False)
    if not freq:
        bags=[]
        for start,end in zip(offsets[:-1],offsets[1:]):
            positions=[i for i in range(int(start),int(end)) if ids[i]!=0]
            if not positions: bags.append(weight.sum(0)*0);continue
            gathered=weight[ids[positions]]
            if weighted:gathered=gathered*psw[positions,None]
            bags.append(gathered.max(0).values if mode=='max' else gathered.mean(0) if mode=='mean' else gathered.sum(0))
        ref=torch.stack(bags)
        assert torch.allclose(ref,y)
        derivatives('bag.'+name+'.higher',ref,inputs,True)

weight=leaf([6,3],.3)
y=F.embedding_bag(ids.reshape(2,4),weight,mode='sum',max_norm=.4,norm_type=2,padding_idx=0)
derivatives('bag.renorm',y,[weight],False)
emit('bag.renorm.weight',weight)

x=leaf([2,2,3],.1);y=leaf([2,2,4],.4);w=leaf([2,3,4],.7);b=leaf([2],1.1)
derivatives('bilinear',F.bilinear(x,y,w,b),[x,y,w,b])
for size in [3,4]:
    x=leaf([2,4,2,3],.2)
    derivatives(f'lrn{size}',F.local_response_norm(x,size,alpha=.4,beta=.8,k=1.3),[x])
for name,op in [('softsign',F.softsign),('tanhshrink',F.tanhshrink),('softmin',lambda x:F.softmin(x,dim=-1))]:
    x=leaf([2,3],.2);derivatives(name,op(x),[x])
x=torch.tensor([-2.,-.2,0.,.3,1.],dtype=torch.float64,requires_grad=True)
derivatives('rrelu_eval',F.rrelu(x,lower=.1,upper=.3,training=False),[x])
Path(__file__).with_name('fixtures').joinpath('nn_bags_layers_cpu.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(rows[0],'; arrays:',len(rows)-1)
