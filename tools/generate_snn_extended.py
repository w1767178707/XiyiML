"""Offline CPU reference for SpikingJelly 0.0.0.0.14 and PyTorch."""
from pathlib import Path
import torch
from spikingjelly.activation_based import encoding, functional, neuron, surrogate as s, rnn

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
rows = []

def put(name, *tensors):
    def line(t):
        return ",".join(format(x,".17g") for x in t.detach().flatten().tolist())
    rows.append("\t".join([name, *map(line,tensors)]))

x = torch.tensor([0., .1, .25, .5, .75, .875, 1.])
for code in ("linear","log"):
    enc=encoding.LatencyEncoder(7,code)
    enc.single_step_encode(x)
    put("latency_"+code,x,enc.spike)
enc=encoding.WeightedPhaseEncoder(3)
enc.single_step_encode(x[:-1])
put("phase",x[:-1],enc.spike)
for i,fn in enumerate([
        s.Sigmoid(2.), s.ATan(2.), s.PiecewiseQuadratic(2.), s.PiecewiseExp(2.),
        s.SoftSign(2.), s.NonzeroSignLogAbs(2.), s.Erf(2.), s.PiecewiseLeakyReLU(.8,.05),
        s.SquarewaveFourierSeries(4,8.), s.S2NN(2.,.9), s.QPseudoSpike(2.),
        s.LeakyKReLU(leak=.1,k=1.3), s.FakeNumericalGradient(.7), s.LogTailedReLU(.1)]):
    x=torch.tensor([-2.,-.75,-.22,0.,.31,.625,1.3,2.4],requires_grad=True)
    y=fn(x)
    # This release's NonzeroSignLogAbs autograd wrapper forwards a tuple.
    grad=fn.backward(torch.ones_like(x),x,2.) if i==5 else torch.autograd.grad(y.sum(),x)[0]
    put(f"slope{i}",x,y,grad)

for mode in ("klif","liaf"):
    for decay in (0,1):
        for scale in (0,1):
            opts=dict(tau=2.5,decay_input=bool(decay),v_reset=0.1,v_threshold=0.9,
                      step_mode="m",store_v_seq=True,surrogate_function=s.ATan(2.))
            if mode=="klif":
                cell=neuron.KLIFNode(scale_reset=bool(scale),**opts).double()
                with torch.no_grad():
                    cell.k.fill_(1.25)
            else:
                class CpuLiaf(neuron.LIAFNode):
                    single_step_cupy_fp32_inference = False
                cell=CpuLiaf(torch.tanh,bool(scale),**opts).double()
            x=torch.tensor([[1.2,-.4],[1.5,.65],[-.1,1.3],[2.,.4],[.5,1.25]],requires_grad=True)
            cell.v=torch.full_like(x[0],opts["v_reset"])
            out=cell(x)
            args=[x,*cell.parameters()]
            loss=(out*torch.arange(1,11).view_as(out)).sum()+cell.v_seq.square().sum()*.125
            put(f"{mode}{decay}{scale}",x,out,cell.v_seq,*torch.autograd.grad(loss,args))
for i,cell_cls in enumerate([rnn.SpikingVanillaRNNCell,rnn.SpikingGRUCell,rnn.SpikingLSTMCell]):
    cell=cell_cls(3,2).double()
    with torch.no_grad():
        for j,p in enumerate(cell.parameters()):
            p.copy_((((torch.arange(p.numel())*7+j*3)%17)-8).view_as(p)/13.)
    x=(((torch.arange(30)*11)%19-8)/9.).view(5,2,3).requires_grad_()
    h=torch.tensor([[.1,.2],[.4,.3]],requires_grad=True)
    prev=[h]
    if i==2:
        c=torch.tensor([[.75,.8],[.1,.0]],requires_grad=True)
        prev.append(c)
        h=(h,c)
    seq=[]
    for frame in x:
        h=cell(frame,h)
        seq.append(h[0] if i==2 else h)
    out=torch.stack(seq)
    loss=(out*torch.arange(1,21).view_as(out)).sum()
    states=list(h) if i==2 else [h]
    if i==2:loss=loss+.25*h[1].sum()
    params=[*cell.parameters()]
    derivatives=torch.autograd.grad(loss,[x,*prev,*params])
    put(f"rnn{i}",x,*prev,*params,out,*states,*derivatives)
for kernel,args in [('linear',()),('polynomial',(2,)),('sigmoid',(.8,)),('gaussian',(1.4,))]:
    x=torch.tensor([[.4,.5,.3,.8],[.6,.4,.2,.4],[.7,.5,.2,.3]],requires_grad=True)
    targets=torch.tensor([[1.,0.],[1.,0.],[0.,1.]])
    # Independent double-precision label product avoids the reference's f32 labels.
    pred=functional.kernel_dot_product(x,x,kernel,*args)
    if kernel=='linear':
        length=x.norm(dim=1,keepdim=True)
        pred=pred/(length@length.T+1e-8)
    loss=(pred-(targets@targets.T).clamp_max(1)).square().mean()
    put(kernel,x,targets,loss,torch.autograd.grad(loss,x)[0])
path=Path(__file__).resolve().parents[1]/"tests/fixtures/snn_extended.tsv"
path.write_text("\n".join(rows)+"\n",encoding="utf8")
print(len(rows),"cases")
