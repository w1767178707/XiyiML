"""Independent timing-based reference cases, SpikingJelly 2.1.0 CPU."""
from pathlib import Path
import torch
from spikingjelly.timing_based import functional as F
from spikingjelly.timing_based.encoding import GaussianTuning

torch.set_num_threads(1)
rows = []


def check(key, inputs, outputs):
    loss = 0
    for i, x in enumerate(outputs):
        if x.is_floating_point():
            coeff = torch.arange(1, x.numel()+1, dtype=x.dtype).reshape_as(x)
            loss = loss + (x.masked_fill(~torch.isfinite(x), 0)*coeff*(i+1)).sum()
    loss.backward()
    tensors = [*outputs, *(v.grad for v in inputs)]
    rows.append("\t".join([key, *(",".join(map(str, t.detach().flatten().tolist())) for t in tensors)]))
    print(key, [t.numel() for t in tensors])


for dtype in (torch.float32, torch.float64):
    torch.set_default_dtype(dtype)
    suffix = "32" if dtype == torch.float32 else "64"
    x = torch.tensor([[[0., .23], [1.2, -30.]], [[.63, 1.], [-.3, .15]]], requires_grad=True)
    encode = GaussianTuning(2, 5, torch.tensor([0., -1.]), torch.tensor([1., 2.]))
    check("encode"+suffix, [x], encode(x, 4.))
    for mode in ("temp", "srm", "cubic"):
        if mode == "cubic" and dtype == torch.float64:
            continue
        times = torch.tensor([.54, .1, .54, 3., -1., 1.7, 0., .55, 1.62, 7., 1.], requires_grad=True)
        ids = torch.tensor([1, 2, 0, 2, 1, 2, 0, 1, 1, 0, 1])
        offsets = torch.tensor([0, 5, 5, 10, 11])
        weight = torch.tensor([[1.51, -.49, .72], [.55, 1.63, -.17], [-1., .35, -.67]], requires_grad=True)
        args = (times, ids, offsets, weight)
        if mode == "temp":
            y = F.tempotron(*args, 5., 2.3, .38, 1.1)
        elif mode == "cubic":
            y = F.cubic_srm(*args, 5., 1.7, 1.1)
        else:
            y = F.srm(*args, 5., 1.1, 32)
        check(mode+suffix, [times, weight], y)
torch.set_default_dtype(torch.float32)
t = torch.tensor([0., .3, .6, 1., .7, 1.3], requires_grad=True)
i = torch.tensor([0, 1, 4, 11, 5, 7])
o = torch.tensor([0, 4, 6])
w = torch.tensor([1.25,.58,1.7,.2,-.3,1.3,1.15,.1]).reshape(2,1,2,2).requires_grad_()
for stride in (1, 2):
    t.grad = w.grad = None
    check(f"conv{stride}", [t, w], F.cubic_conv2d(t,i,o,w,(3,4),4.,2.,1.,stride,1))
path = Path(__file__).resolve().parents[1]/"tests/fixtures/snn_timing.tsv"
path.write_text("\n".join(rows)+"\n",encoding="utf8")
