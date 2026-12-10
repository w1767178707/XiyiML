"""Native PyTorch CPU Muon (BF16 NS) and Adafactor optimizer trajectories."""
from pathlib import Path
import torch
torch.set_num_threads(1)
rows=[f'# PyTorch {torch.__version__}; CPU; threads=1; Muon native BF16 NS; Adafactor native factored state']
def emit(name,x):
    rows.append(name+'|'+','.join(format(v,'.17g') for v in x.detach().flatten().tolist()))
for dtype,suffix in [(torch.float64,'64'),(torch.float32,'32')]:
    for shape,name,adjust,nesterov in [((2,3),'wide',None,True),((3,2),'tall','match_rms_adamw',False),((2,2),'square','spectral_unclamped',True)]:
        p=torch.nn.Parameter(torch.tensor([.1+i*.07 for i in range(shape[0]*shape[1])],dtype=dtype).reshape(shape))
        opt=torch.optim.Muon([p],lr=.02,weight_decay=.03,momentum=.8,ns_steps=5,adjust_lr_fn=adjust,nesterov=nesterov)
        for t in range(5):
            p.grad=None if t==2 else torch.tensor([((i+t)%7)*.11-.3 for i in range(p.numel())],dtype=dtype).reshape(shape)
            opt.step()
            emit(f'muon.{name}{suffix}.{t}.p',p)
            emit(f'muon.{name}{suffix}.{t}.m',opt.state[p]['momentum_buffer'])
    shapes=[(2,3),(3,),(),(2,3,2)]
    ps=[torch.nn.Parameter(torch.tensor([.1+i*.07 for i in range(torch.tensor(s).prod().item() if s else 1)],dtype=dtype).reshape(s)) for s in shapes]
    opt=torch.optim.Adafactor(ps,lr=.03,weight_decay=.02,beta2_decay=-.7,eps=(1e-5,1e-3),d=1.2,foreach=False)
    for t in range(6):
        for j,p in enumerate(ps):
            p.grad=None if t==2 and j in (0,2) else torch.tensor([((i+t+j)%7)*.11-.3 for i in range(p.numel())],dtype=dtype).reshape(p.shape)
        opt.step()
        for j,p in enumerate(ps):
            emit(f'ada{suffix}.{t}.p{j}',p)
            for key in ('row_var','col_var','variance'):
                if key in opt.state[p]: emit(f'ada{suffix}.{t}.{key}{j}',opt.state[p][key])
Path(__file__).with_name('matrix_optimizers_cpu.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(f'{len(rows)-1} reference arrays')
