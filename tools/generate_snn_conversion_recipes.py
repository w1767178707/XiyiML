"""Generate offline CPU vectors with SpikingJelly 2.1.0 and PyTorch."""
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from spikingjelly.activation_based import functional
from spikingjelly.activation_based.ann2snn.recipes.sta_transformer import (
    _STAThresholdObserver, _STASpikeEncoder,
)
from spikingjelly.activation_based.ann2snn.recipes.spikezip_qann import (
    SpikeZIPViTSelfAttention, SpikeZIPLinear,
)
from spikingjelly.activation_based.ann2snn.recipes.qwen2 import (
    Qwen2SNNModel, Qwen2SNNCalibration, Qwen2SNNConfig,
)

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.set_grad_enabled(False)
rows = []


def save(name, x):
    data = x.flatten().tolist()
    rows.append(name + "\t" + ",".join(format(v, ".17g") for v in data))


def linear(width, seed):
    result = nn.Linear(4, width)
    result.weight.copy_(((torch.arange(4 * width) * 23 + seed) % 31 - 15).reshape(width, 4) / 32)
    result.bias.copy_(((torch.arange(width) * 7 + seed) % 23 - 11) / 32)
    return result


class VIT(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_heads = 2
        self.head_dim = 2
        self.qkv = linear(12, 1)
        self.proj = linear(4, 4)
        for name in ("quan_q", "quan_k", "quan_v", "attn_quan", "after_attn_quan", "quan_proj"):
            setattr(self, name, SimpleNamespace(s=torch.tensor(0.125), sym=True,
                                                pos_max=7, neg_min=-8, level=16))


model = VIT().eval()
frames = ((torch.arange(13 * 3 * 4) * 37 % 89 - 44) / 64).reshape(13, 1, 3, 4)
save("input", frames)
for name, v in model.named_parameters():
    save(name, v)
for flag in [True, False]:
    model.is_softmax = flag
    op = SpikeZIPViTSelfAttention(model, level=16).eval()
    save("vit" + str(int(flag)), torch.stack([op(x) for x in frames]))

linear_td = SpikeZIPLinear(model.proj, level=16, bias_steps=5)
save("affine", torch.stack([linear_td(x) for x in frames]))
for mode in ("max", "mse"):
    observer = _STAThresholdObserver(13, -1, mode, 0.25, 1.e-6)
    for x in [frames[0], frames[1:3].sum(0)]:
        observer(model.proj(x))
    scale = observer.compute_threshold()
    save("scale_" + mode, scale)
    neuron = _STASpikeEncoder(scale)
    save("sta_" + mode, torch.stack([neuron(x) for x in torch.diff(
        model.proj(frames.cumsum(0)), dim=0, prepend=torch.zeros_like(frames[:1])
    )]))

class Rotary(nn.Module):
    def forward(self, x, ids):
        f = ids.unsqueeze(-1) * torch.tensor([1., 0.01, 1., 0.01])
        return f.cos(), f.sin()


torch.set_default_dtype(torch.float32)
source = nn.Module()
source.config = SimpleNamespace(model_type="qwen2", num_hidden_layers=1,
                                num_attention_heads=2, num_key_value_heads=1)
source.model = body = nn.Module()
body.embed_tokens = nn.Embedding(9, 8)
body.rotary_emb = Rotary()
body.norm = nn.RMSNorm(8, eps=1e-6)
layer = nn.Module()
body.layers = nn.ModuleList([layer])
layer.input_layernorm = nn.RMSNorm(8, eps=1e-6)
layer.post_attention_layernorm = nn.RMSNorm(8, eps=1e-6)
layer.self_attn = a = nn.Module()
a.head_dim, a.num_key_value_groups, a.scaling, a.config = 4, 2, 0.5, source.config
a.q_proj, a.k_proj, a.v_proj = nn.Linear(8, 8), nn.Linear(8, 4), nn.Linear(8, 4)
a.o_proj = nn.Linear(8, 8, bias=False)
layer.mlp = ff = nn.Module()
ff.gate_proj, ff.up_proj = nn.Linear(8, 12, bias=False), nn.Linear(8, 12, bias=False)
ff.down_proj = nn.Linear(12, 8, bias=False)
source.lm_head = nn.Linear(8, 9, bias=False)
for i, (name, p) in enumerate(source.named_parameters()):
    p.copy_(((torch.arange(p.numel()) * 13 + 17 * i) % 57 - 28).reshape_as(p) / 64)
    if "norm" in name:
        p.add_(1.)
    save("qwen." + name, p)
scales = {name: torch.full((width,), 0.21)
          for name, width in [("query", 8), ("key", 4), ("value", 4), ("mlp", 12)]}
qc = Qwen2SNNCalibration(input_scale=torch.full((8,), 0.21), layer_scales=(scales,),
                          time_steps=6, calibration_levels=4, calibration_quantile=1.,
                          calibration_reservoir_size=4096, calibration_seed=1, valid_token_count=7)
net = Qwen2SNNModel(source.eval(), qc, Qwen2SNNConfig(time_steps=6, calibration_levels=4)).eval()
tokens = torch.tensor([[1, 2, 4, 0], [5, 3, 1, 6]])
mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])
for mode in ["exact_td", "signed_if", "qcfs_sg"]:
    functional.reset_net(net)
    save("qwen." + mode, net(tokens, attention_mask=mask, encoding_mode=mode).logits)

path = Path(__file__).resolve().parents[1] / "tests/fixtures/snn_conversion_recipes.tsv"
path.write_text("\n".join(rows) + "\n", encoding="utf8")
