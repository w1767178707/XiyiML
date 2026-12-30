"""Regenerate dropout_cuda.tsv on a CUDA host with PyTorch.

Use native torch dropout at p=1/2. Find the XiyiML seed that produces
the same short binary mask. No output or gradient enters the seed search.
"""
import itertools
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


SEED = 807
MASK = (1 << 64) - 1


def mask_seed(mask):
    bits = mask.bool().flatten().tolist()
    for seed in range(1_000_000):
        s = seed
        for keep in bits:
            s = (s + 0x9E3779B97F4A7C15) & MASK
            z = ((s ^ (s >> 30)) * 0xBF58476D1CE4E5B9) & MASK
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
            if (z < 1 << 63) != keep:
                break
        else:
            return seed
    raise RuntimeError("No matching stream")


def signal(shape, index):
    i = torch.arange(math.prod(shape), device="cuda")
    return (((7 * i + 13 * index) % 31 - 15).float() / 32).reshape(shape)


def emit(name, mask, y, variables, unpack=list):
    def serialize(xs):
        return ",".join(f"{x:.9g}" for x in torch.cat([t.flatten() for t in xs]).tolist())

    target = signal(y.shape, 78)
    vjp = torch.autograd.grad(y, variables, target, retain_graph=True)
    grads = torch.autograd.grad(F.mse_loss(y, target), variables, create_graph=True)
    dot = sum((g * signal(g.shape, i + 21)).sum() for i, g in enumerate(unpack(grads)))
    hvp = torch.autograd.grad(dot, variables)
    masks = mask if isinstance(mask, list) else [mask]
    seeds = ",".join(str(mask_seed(m)) for m in masks)
    return "\t".join([name, seeds, serialize([y]), serialize(unpack(vjp)), serialize(unpack(hvp))])


def attention(name="MHA", bias=False, zero=False, causal=False):
    x = signal((1, 2, 4), 0).requires_grad_()
    layer = nn.MultiheadAttention(
        4, 2, dropout=0.5, add_bias_kv=bias, add_zero_attn=zero, batch_first=True, device="cuda"
    )
    variables = [x, *layer.parameters()]

    def unpack(values):
        qkv = zip(values[1].chunk(3), values[2].chunk(3))
        return [values[0], *itertools.chain.from_iterable(qkv), *values[3:]]

    with torch.no_grad():
        for i, p in enumerate(unpack(variables)):
            p.copy_(signal(p.shape, i))
    attn_mask = torch.ones((2, 2), dtype=torch.bool, device="cuda").triu(1) if causal else None
    torch.manual_seed(SEED)
    y, probs = layer(x, x, x, attn_mask=attn_mask, need_weights=True, average_attn_weights=False)
    torch.manual_seed(SEED)
    mask = F.dropout(torch.ones_like(probs))
    assert not (probs.bool() & ~mask.bool()).any()
    return emit(name, mask, y, variables, unpack)


def sdpa():
    q, k, v = [
        signal(shape, i).requires_grad_()
        for i, shape in enumerate([(1, 2, 2, 2), (1, 1, 3, 2), (1, 1, 3, 2)])
    ]
    with sdpa_kernel(SDPBackend.MATH):
        def run(a, b, c):
            torch.manual_seed(SEED)
            return F.scaled_dot_product_attention(a, b, c, dropout_p=0.5, enable_gqa=True)

        mask = run(torch.zeros_like(q), torch.zeros_like(k), torch.eye(3, device="cuda")[None, None])
        return emit("SDPA", mask, run(q, k, v), [q, k, v])


def recurrent(kind):
    x = signal((2, 3, 2), 0).requires_grad_()
    layer = kind(2, 2, num_layers=2, batch_first=True, dropout=0.5, device="cuda")
    ordered = [x]
    for level in range(2):
        for key in ("weight_ih", "bias_ih", "weight_hh", "bias_hh"):
            p = getattr(layer, f"{key}_l{level}")
            with torch.no_grad():
                p.copy_(signal(p.shape, len(ordered)))
            ordered.append(p)
    torch.manual_seed(SEED)
    mask = F.dropout(torch.ones((3, 2, 2), device="cuda")).transpose(0, 1)
    torch.manual_seed(SEED)
    return emit(kind.__name__, mask, layer(x)[0], ordered)


def transformer(decoder=False):
    cls = nn.TransformerDecoderLayer if decoder else nn.TransformerEncoderLayer
    layer = cls(4, 2, dim_feedforward=4, dropout=0.5, batch_first=True, device="cuda")
    inputs = [signal((1, 2, 4), i).requires_grad_() for i in range(2 if decoder else 1)]
    layers = [layer.self_attn, layer.norm1]
    if decoder:
        layers.extend([layer.multihead_attn, layer.norm2])
    layers.extend([layer.linear1, layer.linear2, layer.norm3 if decoder else layer.norm2])
    variables = [*inputs, *(p for m in layers for p in m.parameters())]

    def unpack(values):
        # Native MHA stores Q/K/V as two stacked matrices.
        ordered = list(values[:len(inputs)])
        parts = iter(values[len(inputs):])
        for module in layers:
            if isinstance(module, nn.MultiheadAttention):
                ordered.extend(itertools.chain.from_iterable(zip(next(parts).chunk(3), next(parts).chunk(3))))
            ordered.extend([next(parts), next(parts)])
        return ordered

    with torch.no_grad():
        for i, p in enumerate(unpack(variables)):
            p.copy_(signal(p.shape, i))
    # Probability, residual, feed-forward and residual masks all have eight
    # elements in this fixture. The decoder adds one cross-attention pair.
    torch.manual_seed(SEED)
    masks = [F.dropout(torch.ones_like(inputs[0])) for _ in range(6 if decoder else 4)]
    torch.manual_seed(SEED)
    with sdpa_kernel(SDPBackend.MATH):
        return emit(cls.__name__, masks, layer(*inputs), variables, unpack)


def standalone(cls, shape, channelwise):
    x = signal(shape, 0).requires_grad_()
    torch.manual_seed(SEED)
    y = cls(0.5)(x)
    # Read the actual keep bits from the local derivative. The affine
    # shift in alpha dropout means output != 0 cannot identify a keep.
    mask, = torch.autograd.grad(y.sum(), x, retain_graph=True)
    if channelwise:
        mask = mask.flatten(2)[:, :, 0]
    return emit(cls.__name__, mask, y, [x])


if __name__ == "__main__":
    assert torch.cuda.is_available()
    # Native CUDA RNN ops support the second reverse pass.
    torch.backends.cudnn.enabled = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = [
        attention(),
        attention("MHABias", bias=True),
        attention("MHAZero", zero=True),
        attention("MHABoth", bias=True, zero=True, causal=True),
        sdpa(),
        *(recurrent(kind) for kind in (nn.RNN, nn.GRU, nn.LSTM)),
        transformer(),
        transformer(decoder=True),
        standalone(nn.Dropout, (2, 3, 2), False),
        standalone(nn.AlphaDropout, (2, 3, 2), False),
        standalone(nn.FeatureAlphaDropout, (2, 3, 2), True),
        standalone(nn.Dropout1d, (2, 3, 4), True),
        standalone(nn.Dropout2d, (2, 3, 2, 2), True),
        standalone(nn.Dropout3d, (2, 3, 2, 2, 2), True),
    ]
    header = f"# torch {torch.__version__} CUDA | model, seed, output, VJP, MSE HVP"
    Path(__file__).with_suffix(".tsv").write_text("\n".join([header, *rows, ""]), encoding="utf8")
