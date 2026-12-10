"""Regenerate attention_layouts_cpu.txt with CPU torch.nn.MultiheadAttention."""
from pathlib import Path
import torch

lines = []
torch.set_num_threads(1)


def values(shape, offset):
    return ((torch.arange(shape.numel(), dtype=torch.float64) % 23 - 10) * 0.037 + offset).reshape(shape)


for dtype in [torch.float32, torch.float64]:
    for unbatched in [False, True]:
        layer = torch.nn.MultiheadAttention(4, 2, batch_first=False, dtype=dtype)
        with torch.no_grad():
            for i, block in enumerate(layer.in_proj_weight.chunk(3)):
                block.copy_(values(block.shape, i * 0.11))
            layer.in_proj_bias.zero_()
            layer.out_proj.weight.copy_(values(layer.out_proj.weight.shape, 0.33))
            layer.out_proj.bias.zero_()
        batch = 1 if unbatched else 2
        def operand(time, offset):
            shape = torch.Size([time, 4] if unbatched else [time, batch, 4])
            return values(shape, offset).to(dtype).requires_grad_()
        q, k, v = operand(3, 0.1), operand(4, 0.2), operand(4, 0.3)
        shape = torch.Size([batch * 2, 3, 4])
        mask = values(shape, -0.2).to(dtype).requires_grad_()
        shape = torch.Size([4] if unbatched else [batch, 4])
        pad = values(shape, 0.4).to(dtype).requires_grad_()
        out, weights = layer(q, k, v, attn_mask=mask, key_padding_mask=pad, average_attn_weights=False)
        grads = torch.autograd.grad(out.square().sum() + weights.square().sum(), (q, k, v, mask, pad))
        for name, tensor in zip(("out", "weights", "dq", "dk", "dv", "dm", "dp"), (out, weights, *grads)):
            tag = ("f32" if dtype == torch.float32 else "f64") + ("_unbatched" if unbatched else "_batched")
            lines.append(tag + "." + name + "=" + ",".join(format(x, ".17g") for x in tensor.flatten().tolist()))

Path(__file__).with_name("attention_layouts_cpu.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
