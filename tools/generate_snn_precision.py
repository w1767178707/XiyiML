"""CPU torch.float8 encoding, rowwise projection and STE gradients."""
from pathlib import Path
import torch

torch.set_num_threads(1)
rows = []
for dtype, limit, max_code in ((torch.float8_e4m3fn, 448., 126),
                               (torch.float8_e5m2, 57344., 123)):
    positive = torch.arange(max_code+1, dtype=torch.uint8).view(dtype).float()
    mid = (positive[:-1] + positive[1:]) / 2
    v = torch.cat((positive, mid, mid.nextafter(positive[1:]), mid.nextafter(positive[:-1])))
    v = torch.cat((v, -v))
    rows.append("\t".join([str(dtype), ",".join(map(str, v.tolist())),
                            bytes(v.to(dtype).view(torch.uint8).tolist()).hex()]))

    x = torch.tensor([[.1, -.9, .45, 2.], [0., 0., 0., 0.],
                      [4., -.25, 1.64, 4.5]], requires_grad=True)
    w = torch.tensor([[1.2, -.17, 2.1, 4.], [-.2, -.934, .48, .1]], requires_grad=True)
    b = torch.tensor([.75,-.25], requires_grad=True)

    def quant(t):
        peak = t.detach().abs().amax(dim=-1, keepdim=True)
        scale = torch.where(peak == 0, 1., peak/limit)
        v = (t.detach()/scale).clamp(-limit,limit).to(dtype)
        return (t-t.detach())+v.float()*scale, v.view(torch.uint8)

    qx, xb = quant(x)
    qw, wb = quant(w)
    out = torch.nn.functional.linear(qx,qw,b)
    (out * torch.arange(1,7).reshape(3,2)).sum().backward()
    rows.append("\t".join(",".join(map(str,t.detach().flatten().tolist())) for t in
                           (x,w,b,xb,wb,out,x.grad,w.grad,b.grad)))
(Path(__file__).resolve().parents[1]/"tests/fixtures/snn_precision.tsv").write_text(
    "\n".join(rows)+"\n", encoding="utf-8")
