"""SWA/EMA float parameters and buffers from PyTorch AveragedModel.

Integer buffer last-value copying is a deliberate Rust extension and is tested
separately without PyTorch's averaging/truncation of integer buffers.
"""
from pathlib import Path
import torch
from torch.optim.swa_utils import AveragedModel,get_ema_avg_fn
torch.set_num_threads(1)
rows=[f'# PyTorch {torch.__version__}; CPU; one thread; AveragedModel floating-state oracle']
class Toy(torch.nn.Module):
 def __init__(self,dtype):
  super().__init__();self.weight=torch.nn.Parameter(torch.zeros(2,dtype=dtype));self.register_buffer('mean',torch.zeros(1,dtype=dtype))
for dtype in [torch.float64,torch.float32]:
 for name,decay in [('swa',None),('ema',.7),('ema0',0.),('ema1',1.)]:
  for use_buffers in [False,True]:
   model=Toy(dtype);avg=AveragedModel(model,avg_fn=None if decay is None else get_ema_avg_fn(decay),use_buffers=use_buffers)
   for step in range(5):
    with torch.no_grad():
     model.weight.copy_(torch.tensor([.2+step*.3,-.4+step*.2],dtype=dtype));model.mean.fill_(.5+step*.4)
    avg.update_parameters(model)
    key=f'{str(dtype).split(".")[-1]}.{name}.{int(use_buffers)}.{step}'
    for field in ['weight','mean']:
     values=getattr(avg.module,field).detach().flatten().tolist();rows.append(key+'.'+field+'='+','.join(f'{v:.17g}' for v in values))
Path(__file__).with_name('fixtures').joinpath('model_averaging_cpu.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(rows[0],'; arrays',len(rows)-1)
