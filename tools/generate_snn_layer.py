"""Regenerate offline CPU fixtures with SpikingJelly 0.0.0.0.14 and PyTorch."""
from pathlib import Path

import torch
from spikingjelly.activation_based import layer, neuron, surrogate
from torch.nn import functional as F

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(9)
rows = []


def emit(name, value):
    data = ",".join(f"{v:.17g}" for v in value.detach().flatten().tolist())
    rows.append(f"{name}\t{data}")


def check(name, x, y, params, curvature=False):
    emit(name + ".x", x)
    emit(name + ".y", y)
    leaves = [x] + list(params)
    seed = torch.arange(1, y.numel() + 1).reshape(y.shape) / y.numel()
    grad = torch.autograd.grad((seed * y).sum(), leaves, create_graph=curvature)
    for i, g in enumerate(grad):
        emit(f"{name}.g{i}", g)
    if curvature:
        hvp = torch.autograd.grad(sum(g.sum() for g in grad), leaves, allow_unused=True)
        for i, h in enumerate(hvp):
            if h is not None:
                emit(f"{name}.h{i}", h)


x = torch.tensor([[0.25, 1.], [0., 0.25], [1., 0.8], [2., -0.1]]).requires_grad_()
for learn in (False, True):
    syn = layer.SynapseFilter(tau=2.5, learnable=learn, step_mode="m")
    check("plastic" if learn else "fixed", x, syn(x), syn.parameters(), True)

x = torch.randn(3, 1, 2, 1, 2, requires_grad=True)
norm = layer.NeuNorm(2, 1, 2, k=0.75, step_mode="m")
emit("norm.w", norm.w)
check("norm", x, norm(x), [norm.w], True)
bn = layer.ThresholdDependentBatchNorm2d(0.5, 1.5, 2, eps=1e-5, momentum=0.2)
# The pinned layer inherits an abstract dimension check from torch.nn.BatchNorm.
y = F.batch_norm(x.flatten(0, 1), bn.running_mean, bn.running_var, bn.weight, bn.bias,
                 training=True, momentum=bn.momentum, eps=bn.eps)
check("bn", x, y.view_as(x), bn.parameters())
emit("bn.mean", bn.running_mean)
emit("bn.var", bn.running_var)
att = layer.TemporalWiseAttention(3, 1, 4)
for i, p in enumerate(att.sharedMLP.parameters()):
    emit(f"att.w{i}", p)
check("att", x, att.forward(x), att.sharedMLP.parameters())

# The pinned release calls an undefined self.relu in this layer.
# Evaluate its three pooling, gating and spatial convolution stages independently.
x = torch.randn(3, 2, 2, 2, 2, requires_grad=True)
params = []


def pool(input, n):
    a, b = (torch.randn(n, n, requires_grad=True) for _ in range(2))
    params.extend([a, b])
    flat = input.flatten(2)

    def mlp(v):
        return F.linear(F.linear(v, a).relu(), b)

    score = mlp(flat.mean(-1)) + mlp(flat.max(-1).values)
    return input * score.sigmoid()[:, :, None, None, None]


z = pool(x.transpose(0, 1), 3)
z = pool(z.transpose(1, 2), 2).transpose(1, 2)
w = torch.randn(1, 2, 3, 3, requires_grad=True)
params.append(w)
grid = z.flatten(1, 2)
pooled = torch.stack([grid.mean(1), grid.max(1).values], 1)
out = (z * F.conv2d(pooled, w, padding=1).sigmoid().unsqueeze(1)).relu()
for i, p in enumerate(params):
    emit(f"md.w{i}", p)
check("md", x, out.transpose(0, 1), params)

x = torch.tensor([[[0.5, 0.7]], [[1.2, 0.2]], [[0.8, 1.]], [[0.1, 2.]]]).requires_grad_()
cell = neuron.ParametricLIFNode(init_tau=2.5, v_threshold=0.6,
                              surrogate_function=surrogate.Sigmoid(alpha=4.))
rc = layer.LinearRecurrentContainer(cell, 2, 2, True, step_mode="m")
with torch.no_grad():
    rc.rc.weight.copy_(torch.tensor([[1., 0.2, -0.15, 0.21], [0.15, 1., 0.8, -0.5]]))
    rc.rc.bias.copy_(torch.tensor([0.08, -0.02]))
emit("rc.weight", rc.rc.weight)
emit("rc.bias", rc.rc.bias)
emit("rc.w", cell.w)
check("rc", x, rc(x), [cell.w, rc.rc.weight, rc.rc.bias], True)
(x_path := Path(__file__).resolve().parents[1] / "tests/fixtures/snn_layer.tsv").write_text(
    "\n".join(rows) + "\n", encoding="utf8"
)
print(x_path)


