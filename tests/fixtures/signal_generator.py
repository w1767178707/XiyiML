"""Development-only PyTorch CPU signal oracle; no Python runtime dependency."""
from pathlib import Path
import math
import torch

torch.set_num_threads(1)
rows=[f"# PyTorch {torch.__version__}; CPU float64; one thread; native autograd including window mixed HVP"]


def leaf(shape,offset):
    return torch.tensor([math.sin(i*.19+offset)*.7 for i in range(math.prod(shape))],dtype=torch.float64).reshape(shape).requires_grad_()


def emit(name,out,inputs):
    def write(key,t):
        rows.append(name+"."+key+"="+",".join(f"{v:.17g}" for v in t.detach().flatten().tolist()))
    write("real",out.real)
    loss=out.real.tanh().square().sum()
    if out.is_complex():
        write("imag",out.imag)
        loss=loss+out.imag.square().sum()*.2
    grads=torch.autograd.grad(loss,inputs,create_graph=True)
    dot=sum(g.sum()*.2 for g in grads)
    third_order=name in ["stft_even","istft_even"]
    hvp=torch.autograd.grad(dot,inputs,create_graph=third_order)
    for i,(g,h) in enumerate(zip(grads,hvp)):
        write(f"grad{i}",g);write(f"hvp{i}",h)
    if third_order:
        for i,t in enumerate(torch.autograd.grad(sum(h.sum()*.3 for h in hvp),inputs)):
            write(f"third{i}",t)


for name,shape,n,hop,win,center,pad,normalized,onesided,cplx in [
    ("stft_even",[2,17],8,2,8,True,"reflect",False,True,False),
    ("stft_odd_short",[15],7,3,5,True,"constant",True,False,False),
    ("stft_no_center",[15],5,2,5,False,"reflect",False,False,False),
    ("stft_complex",[2,13],7,2,5,True,"constant",True,False,True),
]:
    r,i=leaf(shape,.3),leaf(shape,.8)
    w=(leaf([win],.7)+1.0).detach().requires_grad_()
    out=torch.stft(torch.complex(r,i) if cplx else r,n,hop_length=hop,win_length=win,window=w,center=center,pad_mode=pad,normalized=normalized,onesided=onesided,return_complex=True)
    emit(name,out,[r,i,w] if cplx else [r,w])

for name,shape,n,hop,win,center,normalized,onesided,length,cplx in [
    ("istft_even",[2,5,6],8,2,8,True,False,True,11,False),
    ("istft_full_pad",[5,4],5,2,5,False,True,False,20,False),
    ("istft_complex",[2,7,6],7,2,5,True,True,False,10,True),
]:
    r,i=leaf(shape,.3),leaf(shape,.8)
    w=(leaf([win],.7)+1.0).detach().requires_grad_()
    out=torch.istft(torch.complex(r,i),n,hop_length=hop,win_length=win,window=w,center=center,normalized=normalized,onesided=onesided,length=length,return_complex=cplx)
    emit(name,out,[r,i,w])

r,i=leaf([2,3,4],.3),leaf([2,3,4],.8)
emit("hfftn",torch.fft.hfftn(torch.complex(r,i),s=[5,7],dim=[-2,-1],norm="ortho"),[r,i])
r=leaf([2,4,5],.3)
emit("ihfftn",torch.fft.ihfftn(r,s=[7,3],dim=[-1,0],norm="forward"),[r])

for name,make in [("hann",torch.hann_window),("hamming",torch.hamming_window),("blackman",torch.blackman_window),("bartlett",torch.bartlett_window),("kaiser",torch.kaiser_window)]:
    for periodic in [False,True]:
        kwargs=dict(periodic=periodic,dtype=torch.float64)
        if name=="kaiser": kwargs["beta"]=12.0
        values=make(9,**kwargs)
        rows.append(name+f".{int(periodic)}="+",".join(f"{x:.17g}" for x in values.tolist()))
Path(__file__).with_name("signal_cpu.txt").write_text("\n".join(rows)+"\n",encoding="utf-8")
print(rows[0],"; arrays",len(rows)-1)
