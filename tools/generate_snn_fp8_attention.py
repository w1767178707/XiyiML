"""Torch CPU float8 storage + F32 SDPA, straight-through fake quantization."""
from pathlib import Path
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
rows = []
for name, fmt in [("e4", torch.float8_e4m3fn), ("e5", torch.float8_e5m2)]:
    def put(k, t):
        values = t.detach().flatten().tolist()
        rows.append(name + "." + k + "\t" + ",".join(format(v, ".9g") for v in values))

    def quantize(x):
        scale = x.detach().abs().amax(-1, keepdim=True) / torch.finfo(fmt).max
        scaled = (x.detach() / scale).to(fmt).float() * scale
        return scaled + (x - x.detach())

    q = torch.linspace(-1.125, 0.875, 48).reshape(2, 2, 3, 4).requires_grad_()
    k = torch.linspace(0.6, -2, 32).reshape(2, 1, 4, 4).requires_grad_()
    v = torch.sin(torch.arange(32.)).reshape(2, 1, 4, 4).requires_grad_()
    mask = torch.tensor([[True, False, True, False], [False]*4, [False, True, True, True]])
    x = F.scaled_dot_product_attention(*map(quantize, (q,k,v)), attn_mask=mask,
                                       scale=0.75, enable_gqa=True)
    x.square().sum().backward()
    put("out", x)
    for key, t in zip("qkv", [q, k, v]):
        put(key, t)
        put("d"+key, t.grad)
(Path(__file__).resolve().parents[1]/"tests/fixtures/snn_fp8_attention.tsv").write_text(
    "\n".join(rows)+"\n", encoding="utf8")
