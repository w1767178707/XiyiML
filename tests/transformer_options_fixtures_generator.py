"""PyTorch CPU oracle for learned/zero attention positions and bias-free Transformers."""
import math
from pathlib import Path
import sys

import torch
from torch import nn

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
arrays = {}


def values(shape, offset):
    return torch.sin(torch.arange(math.prod(shape)) * 0.37 + offset * 0.13).reshape(shape) * 0.6


def parameters(layer, grad=False):
    # Translate PyTorch's fused projections to XiyiML's module names.
    for key, param in layer.named_parameters():
        key = key.replace("multihead_attn.", "cross_attn.")
        value = param.grad if grad else param
        if "in_proj_" in key:
            for letter, part in zip("qkv", value.chunk(3)):
                yield key.replace("in_proj_", letter + "_proj."), part
        else:
            yield key.replace("_proj_weight", "_proj.weight"), value


@torch.no_grad()
def initialize(layer):
    for key, param in parameters(layer):
        param.copy_(values(param.shape, sum(key.encode()) % 101))


def record(name, model, out, inputs):
    arrays[name + ".out"] = out
    for label, tensor in inputs.items():
        arrays[name + "." + label] = tensor.grad
    for key, grad in parameters(model, grad=True):
        arrays[name + "." + key] = grad


for name, learned, zero in (("both", True, True), ("bias", True, False), ("zero", False, True)):
    model = nn.MultiheadAttention(4, 2, kdim=3, vdim=2, batch_first=True,
                                  add_bias_kv=learned, add_zero_attn=zero, bias=name != "bias")
    initialize(model)
    q = values((2, 2, 4), 1).requires_grad_()
    k = values((2, 3, 3), 2).requires_grad_()
    v = values((2, 3, 2), 3).requires_grad_()
    mask = values((2, 3), 4).requires_grad_()
    pad = torch.tensor([[0., -math.inf, 0.], [-math.inf, -math.inf, -math.inf]])
    out, weights = model(q, k, v, attn_mask=mask, key_padding_mask=pad,
                         average_attn_weights=False)
    (out.square().sum() + 0.25 * weights.square().sum()).backward()
    arrays[name + ".weights"] = weights
    record(name, model, out, dict(q=q, k=k, v=v, mask=mask))

model = nn.Transformer(4, 2, 1, 1, dim_feedforward=5, dropout=0., activation=nn.functional.silu,
                       batch_first=True, bias=False)
initialize(model)
source = values((2, 3, 4), 5).requires_grad_()
target = values((2, 2, 4), 6).requires_grad_()
out = model(source, target)
out.square().sum().backward()
record("transformer", model, out, dict(source=source, target=target))

# PyTorch varlen_attn dispatches to GPU only. Evaluate its score rule with
# the CPU SDPA backend per sequence, independently of XiyiML's offsets code.
for name, left, right in (("causal", -1, 0), ("window", 1, 1), ("full", -1, -1)):
    q = values((9, 4, 3), 7).requires_grad_()
    k = values((9, 2, 3), 8).requires_grad_()
    v = values((9, 2, 2), 9).requires_grad_()
    outputs, sums = [], []
    for qi, ki, vi in zip(q.split([2, 3, 3, 1]), k.split([4, 2, 2, 1]), v.split([4, 2, 2, 1])):
        center = torch.arange(len(qi))[:, None] + len(ki) - len(qi)
        delta = torch.arange(len(ki))[None, :] - center
        mask = ((left < 0) | (delta >= -left)) & ((right < 0) | (delta <= right))
        qi, ki, vi = (x.transpose(0, 1) for x in (qi, ki, vi))
        outputs.append(nn.functional.scaled_dot_product_attention(
            qi, ki, vi, attn_mask=mask, enable_gqa=True, scale=0.75).transpose(0, 1))
        scores = qi @ ki.repeat_interleave(2, dim=0).transpose(-2, -1) * 0.75
        sums.append(scores.masked_fill(~mask, -math.inf).logsumexp(-1))
    out, lse = torch.cat(outputs), torch.cat(sums, dim=1)
    arrays[name + ".out"] = out
    arrays[name + ".lse"] = lse
    out.square().sum().backward()
    for label, tensor in (("q", q), ("k", k), ("v", v)):
        arrays[name + "." + label] = tensor.grad

path = Path(__file__).parent / "fixtures" / "transformer_options.txt"
if "--check" in sys.argv:
    saved = dict(line.split("=") for line in path.read_text().splitlines() if not line.startswith("#"))
    assert arrays.keys() == saved.keys()
    for key, tensor in arrays.items():
        torch.testing.assert_close(tensor.flatten(), torch.tensor(list(map(float, saved[key].split(",")))),
                                   atol=1e-10, rtol=1e-10, msg=key)
else:
    lines = [f"# PyTorch {torch.__version__} CPU F64"]
    for key, tensor in arrays.items():
        lines.append(key + "=" + ",".join(f"{x:.17g}" for x in tensor.detach().flatten().tolist()))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"{len(arrays)} PyTorch CPU arrays for attention and Transformer")
