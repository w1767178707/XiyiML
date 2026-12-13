"""CPU float64 reference equations for SpikingJelly ILC, noisy CUBA and IF readout."""
from pathlib import Path
import torch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
output = []


def emit(key, value, params):
    values = [value, *torch.autograd.grad(value.square().sum(), params, retain_graph=True)]
    output.append(key + "\t" + "\t".join(
        ",".join(map(str, v.flatten().tolist())) for v in values))


class Fire(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x >= 0).double()

    @staticmethod
    def backward(ctx, grad):
        s = torch.sigmoid(4 * ctx.saved_tensors[0])
        return grad * 4 * s * (1 - s)


x = torch.tensor([(i*7%15-4)/10 for i in range(40)]).view(5,2,4).requires_grad_()
w = torch.tensor([.4,-.25,.6,.3,-.7,.45,.2,.8]).view(4,1,2).requires_grad_()
b = torch.tensor([.11,-.22,.13,-.04],requires_grad=True)
noise = torch.tensor([(i*13%17-8)/7 for i in range(80)]).view(2,5,8)
for name in ['if','lif','cuba','noisy_if','noisy_lif','noisy_cuba','plain_cuba']:
    v = c = torch.zeros_like(x[0])
    recurrent = 0.
    seq = []
    for t in range(5):
        z = x[t] + recurrent
        noisy = '_' in name
        if noisy:
            z = z + .25*noise[:,t,:4]
        c = .5*c+z if name.endswith('cuba') else z
        v = (.75*v if not name.endswith('_if') and name!='if' else v)+c
        s = Fire.apply(v-1)
        v = (1-s)*v
        if noisy:
            s = s + .25*noise[:,t,4:]
        if name != 'plain_cuba':
            recurrent = torch.nn.functional.conv1d(s.reshape(2,2,2),w,b,groups=2).view(2,4)
        seq.append(s)
    emit(name,torch.stack(seq),[x] if name=='plain_cuba' else [x,w,b])
sigma = torch.full((4,),.25,requires_grad=True)
y = (x + sigma*noise[:,:,:4].transpose(0,1)).cumsum(0)
hi, lo = y.max(0).values, y.min(0).values
for name,result in zip(['sequence','max','abs','mean','last'],[y,hi,torch.where(hi.abs()>lo.abs(),hi,lo),y.mean(0),y[-1]]):
    emit(name,result,[x,sigma])
(Path(__file__).resolve().parents[1]/"tests/fixtures/snn_interaction.tsv").write_text("\n".join(output)+"\n", encoding="utf8")
