"""Independent PyTorch CPU quantization/fake-quantization/observer oracle.

Linear uses an explicit Int64 centered dot product and scales, not a backend
throughput or bitwise-output claim. Runtime Rust tests need no Python/PyTorch.
"""
from pathlib import Path
import torch
from torch.ao.quantization.observer import MinMaxObserver,PerChannelMinMaxObserver,MovingAverageMinMaxObserver,MovingAveragePerChannelMinMaxObserver
torch.set_num_threads(1)
rows=[f"# PyTorch {torch.__version__}; CPU; native quantization F32 + observer/FakeQuant; integer Linear reference"]
def emit(name,t):rows.append(name+'='+','.join(f'{x:.17g}' for x in t.detach().flatten().tolist()))
values=[-100.,-13.,-1.25,-.35,-.25,-.15,-.05,0.,.05,.15,.25,.35,1.25,13.,100.]
x=torch.tensor(values,dtype=torch.float32)
for name,scale,zp,dtype in [('i8',.1,-3,torch.qint8),('u8',.2,117,torch.quint8)]:
 q=torch.quantize_per_tensor(x,scale,zp,dtype)
 emit(name+'.int',q.int_repr());emit(name+'.dequant',q.dequantize())
x=torch.tensor(values*3,dtype=torch.float32).reshape(3,15)
q=torch.quantize_per_channel(x,torch.tensor([.1,.2,.3],dtype=torch.float64),torch.tensor([-3,1,5]),axis=0,dtype=torch.qint8)
emit('channel.int',q.int_repr());emit('channel.dequant',q.dequantize())

x=torch.tensor([[-2.5,-1.625,-1.5,-1.375,.125,.375,.625,3.]],dtype=torch.float32,requires_grad=True)
for name,per_channel in [('fake.tensor',False),('fake.channel',True)]:
 if per_channel:
  x=x.detach().repeat(2,1).requires_grad_()
  y=torch.fake_quantize_per_channel_affine(x,torch.tensor([.25,.5]),torch.tensor([-2,3],dtype=torch.int32),0,-8,7)
 else:y=torch.fake_quantize_per_tensor_affine(x,.25,-2,-8,7)
 emit(name+'.output',y)
 g=torch.autograd.grad(y.square().sum(),x,create_graph=True)[0];emit(name+'.grad',g)
 emit(name+'.hvp',torch.autograd.grad((g*.3).sum(),x)[0])

samples=[torch.tensor([[-2.,1.,4.],[.5,-.7,2.]],dtype=torch.float32),torch.tensor([[-1.,3.,1.],[2.,-.2,-4.]],dtype=torch.float32)]
for name,cls,dtype,scheme,kwargs in [
 ('affine',MinMaxObserver,torch.quint8,torch.per_tensor_affine,{}),
 ('symmetric',MinMaxObserver,torch.qint8,torch.per_tensor_symmetric,{}),
 ('channel_affine',PerChannelMinMaxObserver,torch.qint8,torch.per_channel_affine,dict(ch_axis=1)),
 ('moving',MovingAverageMinMaxObserver,torch.quint8,torch.per_tensor_affine,dict(averaging_constant=.2)),
 ('channel_moving',MovingAveragePerChannelMinMaxObserver,torch.qint8,torch.per_channel_symmetric,dict(ch_axis=1,averaging_constant=.2))]:
 observer=cls(dtype=dtype,qscheme=scheme,**kwargs)
 for s in samples:observer(s)
 scale,zp=observer.calculate_qparams();emit('observer.'+name+'.scale',scale);emit('observer.'+name+'.zp',zp)
 emit('observer.'+name+'.min',observer.min_val);emit('observer.'+name+'.max',observer.max_val)

w=torch.tensor([[127,-128,17,9],[-3,19,62,-79]],dtype=torch.int64)
wzp=torch.tensor([-3,4],dtype=torch.int64)
ws=torch.tensor([.2,.3],dtype=torch.float64)
xf=torch.tensor([(i-9)*.17 for i in range(24)],dtype=torch.float32).reshape(2,3,4)
qx=torch.quantize_per_tensor(xf,.1,9,torch.quint8).int_repr().to(torch.int64)
dot=(qx.reshape(-1,4)-9) @ (w-wzp[:,None]).T
out=dot.to(torch.float64)*.1*ws[None,:]+torch.tensor([.1,-.2],dtype=torch.float32).double()
emit('linear.static.input',xf);emit('linear.static.output',out.float().reshape(2,3,2))
Path(__file__).with_name('fixtures').joinpath('quantization_cpu.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(rows[0],'; arrays:',len(rows)-1)
