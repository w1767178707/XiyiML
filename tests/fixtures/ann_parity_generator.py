"""PyTorch 2.16 CPU references for complex/TBC convolutions, pooling and MXFP8.

The upstream quantize_tensor kernel requires SM100. Its own CPU oracle in
common_quantized requires expecttest. No accelerator or network is used here.
"""
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
from torch.testing._internal.common_quantized import to_mxfp, mxfp8_32x32_swizzle_f

torch.set_num_threads(1)
out = [f"# PyTorch {torch.__version__} on CPU"]


def emit(name, *ts):
    for t in ts:
        if t.is_complex():
            t = torch.view_as_real(t.resolve_conj())
        out.append(name + " " + " ".join(str(v) for v in t.detach().flatten().tolist()))


def values(shape, offset=0, complex_input=True):
    size = torch.Size(shape).numel()
    i = torch.arange(size, dtype=torch.float64) + offset
    v = ((i * 7) % 19 - 9) / 8
    if complex_input:
        v = torch.complex(v, ((i * 3) % 13 - 6) / 4)
    return v.reshape(shape).requires_grad_()


for d in [1, 2, 3]:
    for trans in [False, True]:
        x = values([1, 2] + [3] * d)
        w = values([2, 1] + [2] * d, 2)
        b = values([2], 4)
        name = "conv" + ("_transpose" if trans else "") + str(d) + "d"
        y = getattr(F, name)(x, w, b, groups=2)
        emit(name, y, *torch.autograd.grad(y.abs().square().sum(), (x, w, b)))

x, w, b = [values(shape, i * 2, False) for i, shape in enumerate(([4, 2, 3], [3, 3, 2], [2]))]
y = torch.conv_tbc(x, w, b, 1)
emit("conv_tbc", y, *torch.autograd.grad(y.square().sum(), (x, w, b)))
for name in ["avg", "max"]:
    x = values([2, 4, 5], 0, False)
    y = getattr(F, f"adaptive_{name}_pool2d")(x, (None, 3))
    emit(name, y, *torch.autograd.grad(y.square().sum(), x))

for layer in (torch.nn.LogSigmoid(), torch.nn.Mish(), torch.nn.Softplus(beta=1.2),
              torch.nn.GLU(dim=-1), torch.nn.LogSoftmax(dim=-1),
              torch.nn.Upsample(size=5, mode="linear", align_corners=False)):
    x = values([2, 4, 6], 0, False)
    y = layer(x)
    emit(type(layer).__name__, y, *torch.autograd.grad(y.square().sum(), x))
x = values([2, 4, 6], 0, False)
y = F.local_response_norm(x, 3)
emit("lrn", y, *torch.autograd.grad(y.square().sum(), x))
for loss in (F.l1_loss, F.mse_loss, F.margin_ranking_loss):
    x, target = values([9], 0, False), values([9], 3, False)
    if loss == F.margin_ranking_loss:
        y = loss(x, target, torch.sign(x.detach()), margin=.2, reduction="none")
    else:
        y = loss(x, target, reduction="none")
    emit(loss.__name__, y, *torch.autograd.grad(y.square().sum(), (x, target)))

# Match the CPU SplitMix64 draws before applying the PyTorch relaxation.
def uniforms(seed, count):
    mask = (1 << 64) - 1
    for _ in range(count):
        seed = (seed + 0x9e3779b97f4a7c15) & mask
        z = ((seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9) & mask
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & mask
        yield ((z ^ (z >> 31)) >> 11) / 2**53


u = torch.tensor(list(uniforms(17, 12)), dtype=torch.float64).reshape(3, 4)
noise = -torch.log(-torch.log(u))
for hard in [False, True]:
    x = values([3, 4], 0, False)
    soft = F.softmax((x + noise) / .7, dim=-1)
    y = F.one_hot(soft.argmax(-1), 4).double() - soft.detach() + soft if hard else soft
    emit("gumbel_hard" if hard else "gumbel_soft", y, *torch.autograd.grad(y.square().sum(), x))

x = ((torch.arange(32 * 32).reshape(32, 32) * 13) % 1021 - 500).float() / 7
x[:, 0] *= 17
for name, data in [("plain", x), ("reverse", x.t().contiguous())]:
    scales, q = to_mxfp(data)
    emit(name, q.view(torch.uint8), scales.view(torch.uint8))
    scales, q = to_mxfp(data, swizzle_type=F.SwizzleType.SWIZZLE_32_4_4)
    emit(name + "_packed", scales.view(torch.uint8))
q, scales = mxfp8_32x32_swizzle_f(x)
emit("square", q.view(torch.uint8), scales.view(torch.uint8))
# Score modification and head-broadcast block mask. Rows 2 and 3 are fully masked.
q = values([1, 2, 6, 4], 0, False)
k = values([1, 1, 5, 4], 2, False)
v = values([1, 1, 5, 4], 4, False)
gain = torch.tensor([0.7], dtype=torch.float64, requires_grad=True)

def keep(b, h, i, j):
    return (i != 2) & (i != 3) & (j <= i) & (j >= i - 2)

def modify(score, b, h, i, j):
    return torch.tanh(score * gain[0]) + (h + i - j).to(score.dtype) / 8

mask = create_block_mask(keep, None, None, 6, 5, device="cpu", BLOCK_SIZE=2)
# PyTorch CPU FlexAttention implements forward only. Check it against the
# differentiable dense PyTorch expression before recording gradients.
with torch.no_grad():
    native = flex_attention(q.detach(), k.detach(), v.detach(), score_mod=modify, block_mask=mask, enable_gqa=True)
i, j = torch.arange(6)[:, None], torch.arange(5)
h = torch.arange(2)[:, None, None]
score = modify((q @ k.transpose(-1,-2)) * .5, 0, h, i, j)
valid = keep(0, h, i, j)
safe = torch.where(valid.any(-1, keepdim=True), score.masked_fill(~valid, -torch.inf), 0.)
output = torch.softmax(safe, -1).masked_fill(~valid, 0.) @ v
torch.testing.assert_close(native, output, atol=1e-6, rtol=1e-6)
emit("flex", output, *torch.autograd.grad(output.square().sum(), (q, k, v, gain)))
Path(__file__).with_name("ann_parity_cpu.txt").write_text("\n".join(out) + "\n", encoding="utf8")
