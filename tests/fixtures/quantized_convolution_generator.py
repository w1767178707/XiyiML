"""CPU integer-convolution and fake-quantization reference, with native QConv.

Floating output is checked against an independent dequantized double convolution;
the integer output additionally uses native torch.ao.nn.quantized.functional.
QAT values/STE/mixed HVPs use native fake quant and float convolution.
"""
from pathlib import Path
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
rows=[f"# PyTorch {torch.__version__}; CPU; one thread; dtype stated by case"]
def emit(n,x): rows.append(n+'='+','.join(f'{v:.17g}' for v in x.detach().reshape(-1).tolist()))
def count(s):
    n=1
    for d in s:n*=d
    return n
def values(s,mod,scale,shift=0):return torch.tensor([(i%mod-mod//2)*scale+shift for i in range(count(s))],dtype=torch.float32).reshape(s)

cases=[
 ([2,4,9],4,[3],[2],[2],[2],2),
 ([1,4,5,6],6,[2,3],[2,1],[1,2],[2,1],2),
 ([1,2,3,4,5],2,[2,2,2],[1,2,1],[1,0,1],[1,1,2],2),
]
for i,(s,co,k,stride,pad,dilation,groups) in enumerate(cases):
    x=values(s,37,.03125)
    ws=[co,s[1]//groups]+k
    scales=torch.tensor([.03125*(1+j%3) for j in range(co)],dtype=torch.float64)
    ints=torch.tensor([j%11-5 for j in range(count(ws))],dtype=torch.int8).reshape(ws)
    qw=torch._make_per_channel_quantized_tensor(ints,scales,torch.zeros(co,dtype=torch.int64),0)
    qx=torch.quantize_per_tensor(x,.03125,100,torch.quint8)
    b=torch.tensor([(j%3-1)*.125 for j in range(co)])
    conv=getattr(F,f'conv{len(k)}d')
    y=conv(qx.dequantize().double(),qw.dequantize().double(),b.double(),stride,pad,dilation,groups).float()
    emit(f'conv{i}.input',x);emit(f'conv{i}.weight_int',ints);emit(f'conv{i}.bias',b);emit(f'conv{i}.out',y)
    native=getattr(torch.ao.nn.quantized.functional,f'conv{len(k)}d')(qx,qw,b,stride,pad,dilation,groups,scale=.125,zero_point=91)
    emit(f'conv{i}.native_int',native.int_repr())
    reference=torch.quantize_per_tensor(y,.125,91,torch.quint8)
    # oneDNN's fused requantization can differ by one unit at rounding ties.
    emit(f'conv{i}.reference_int',reference.int_repr())
    delta=(reference.int_repr().to(torch.int16)-native.int_repr().to(torch.int16)).abs().max().item()
    assert delta<=1,f'backend requantization differs case{i}: {delta}'

# Per-tensor I8 weights and activations; explicit double-precision extension.
x=values([1,2,5],17,.125).double()
w=values([3,2,2],11,.0625).double()
b=torch.tensor([.125,-.25,0.],dtype=torch.float64)
xi=torch.clamp(torch.round(x/.0625)-5,-128,127)
wi=torch.clamp(torch.round(w/.03125)+3,-128,127)
y=F.conv1d((xi+5)*.0625,(wi-3)*.03125,b,padding=1)
emit('tensor.out',y)

# Native observer qparams, fake quantization and convolution STE.
for d in (1,2,3):
    s=[1,2]+[4]*d;ws=[2,1]+[2]*d
    x=values(s,19,.07).requires_grad_();w=values(ws,13,.09).requires_grad_();b=torch.tensor([.1,-.2],requires_grad=True)
    ao=torch.ao.quantization.MinMaxObserver(dtype=torch.quint8,qscheme=torch.per_tensor_affine)
    wo=torch.ao.quantization.PerChannelMinMaxObserver(dtype=torch.qint8,qscheme=torch.per_channel_symmetric,ch_axis=0)
    ao(x);wo(w);xs,xz=ao.calculate_qparams();wscl,wzp=wo.calculate_qparams()
    fx=torch.fake_quantize_per_tensor_affine(x,xs.item(),xz.item(),0,255)
    fw=torch.fake_quantize_per_channel_affine(w,wscl,wzp.to(torch.int32),0,-128,127)
    y=getattr(F,f'conv{d}d')(fx,fw,b,padding=1,groups=2)
    emit(f'qat{d}.out',y);emit(f'qat{d}.xscale',xs);emit(f'qat{d}.xzp',xz);emit(f'qat{d}.wscale',wscl)
    inputs=[x,w,b]
    gs=torch.autograd.grad(y.square().sum(),inputs,create_graph=True)
    directional=torch.zeros(())
    for j,g in enumerate(gs):
        emit(f'qat{d}.g{j}',g)
        direction=(torch.arange(g.numel()).reshape(g.shape)*.003+.13)
        directional=directional+(g*direction).sum()
    hs=torch.autograd.grad(directional,inputs)
    for j,h in enumerate(hs):emit(f'qat{d}.h{j}',h)

Path(__file__).with_name('quantized_convolution_cpu.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
print(f'{len(rows)-1} reference arrays')
