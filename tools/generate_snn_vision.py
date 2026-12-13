"""SpikingJelly 2.1.0 CPU forward and VJP checks for vision networks."""
from pathlib import Path
from types import SimpleNamespace
import torch
from spikingjelly.activation_based import functional, layer
from spikingjelly.activation_based.model import (
    masnn, maxformer, ms_resnet, qkformer, snas_net, spike_dhs, spike_driven_transformer,
)

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.manual_seed(37)
rows = []


def pattern(n, seed):
    i = (torch.arange(n) * 7919 + seed * 617) % 1048576
    return ((i.square() % 1048576).double() - 524288.) / 524288.


def run(name, net, dims, attention=False, training=True):
    net.train(training)
    with torch.no_grad():
        for key, p in net.named_parameters():
            center = (0.63 if name == 'masnn' else 0.21) if key.endswith(".bias") else (1.05 if p.ndim == 1 else 0.)
            if name.startswith('dhs'):
                if '_s.' in key:
                    center += 0.07
                if '_b.' in key:
                    center -= 0.11
            p.copy_(pattern(p.numel(), p.numel()).reshape_as(p) * 0.25 + center)

    x = pattern(torch.Size(dims).numel(), 7).reshape(dims).requires_grad_()
    y = net(x if len(dims) == 4 and not attention else x.transpose(0, 1).contiguous())
    if attention:
        y = y.transpose(0, 1)
    (pattern(y.numel(), 13) * y.flatten()).sum().backward()
    # Multi-dimensional attention uses pointwise 3D weights in the reference
    # and equivalent linear projections in Rust. Compare flattened moments.
    def fingerprint(tensor):
        g = tensor.flatten()
        assert g.isfinite().all()
        return [g.numel(), g.sum().item(), g.square().sum().item(), g.dot(pattern(g.numel(), 9)).item()]

    def values(seq):
        return ",".join(map(str, seq))

    gradients = [values(fingerprint(p.grad)) for p in net.parameters()]
    rows.append("\t".join([name, values(y.detach().flatten().tolist()),
                             values(x.grad.flatten().tolist()), *gradients]))
    print(name, y.shape, y.sum().item(), x.grad.norm().item(), len(gradients))


spatial = (2, 3, 2, 9, 7)
for kind in ('token', 'channel'):
    run(kind, layer.QKAttention(4, 2, kind, v_threshold=0.31), (2, 3, 4, 7), True)
run('driven', layer.SpikeDrivenSelfAttention(4, 2, v_threshold=0.31), (2, 3, 4, 3, 4), True)
run('driven_eval', layer.SpikeDrivenSelfAttention(4, 2, v_threshold=0.31), (2, 3, 4, 3, 4), True, False)
res = dict(T=3, in_channels=2, num_classes=3, base_channels=2, layers=(1, 1, 1),
           stage_channels=(3, 4, 5), stem_stride=1, stem_kernel_size=3)
run('ms', ms_resnet.MSResNet(**res), spatial)
run('maxres', ms_resnet.MaxResNet(**res), spatial)
run('attms', masnn.AttMSResNet(**res, reduction_c=1, dropout=0.), spatial)
run('masnn', masnn.MASNN(T=3, in_channels=2, num_classes=3, channels=(2, 3), pools=(1, 2),
                         input_size=(8, 6), fc_hidden=7, reduction_t=1, reduction_c=1), (2, 3, 2, 8, 6))
vision = dict(T=3, in_channels=2, num_classes=3, embed_dims=8, depths=(1, 1, 1), mlp_ratio=2.0)
run('qk', qkformer.QKFormer(**vision, num_heads=(1, 2, 2)), spatial)
run('max', maxformer.MaxFormer(**vision), spatial)
run('cifar', maxformer.MaxFormer(**vision, cifar=True), spatial)
for ratio in (1, 2):
    model = spike_driven_transformer.SpikeDrivenTransformer(T=3, in_channels=2, num_classes=3, embed_dims=8,
                                                            num_heads=2, depths=1, mlp_ratio=ratio, pooling_stat='0110')
    run(f'sdt{ratio}', model, spatial)


class SnasSequence(torch.nn.Module):
    def __init__(self, cell):
        super().__init__()
        self.cell = cell

    def forward(self, x):
        return torch.stack([self.cell(step) for step in x])


matrix = torch.tensor([[0, 2, 3, 1], [1, 0, 2, 4], [4, 3, 0, 2], [3, 0, 1, 0]])
args = SimpleNamespace(threshold=0.37, tau=2., timestep=3, second_avgpooling=2,
                       dataset='cifar100', celltype='backward')
for kind, cell in [('forward', snas_net.Neuronal_Cell),
                   ('feedback', snas_net.Neuronal_Cell_backward)]:
    run(kind, SnasSequence(cell(args, 2, 2, matrix)), (2, 3, 2, 4, 4), True)

# Keep SNASNet.forward, per-step BNs, spike/reset, and voting. Shrink layer widths.
nn = torch.nn
snas = snas_net.SNASNet(args, matrix)
snas.stem = nn.Sequential(nn.Conv2d(2, 2, 3, padding=1, bias=False), nn.BatchNorm2d(2))
snas.cell1 = snas_net.Neuronal_Cell_backward(args, 2, 2, matrix)
snas.cell2 = snas_net.Neuronal_Cell_backward(args, 4, 4, matrix)
snas.downconv1[0] = nn.BatchNorm2d(2)
snas.downconv1[2] = nn.Conv2d(2, 4, 3, padding=1, bias=False)
snas.downconv1[3] = nn.BatchNorm2d(4)
snas.last_act[0] = nn.BatchNorm2d(4)
snas.classifier[0] = nn.Identity()
snas.classifier[1] = nn.Linear(16, 7, bias=False)
snas.classifier[3] = nn.Linear(7, 15)
run('snas', snas, (2, 2, 8, 8))


class Dhs(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        functional.set_step_mode(self.model, 'm')
        for module in self.model.modules():
            if hasattr(module, 'dgs_init_stage'):
                module.dgs_init_stage()

    def forward(self, x):
        if isinstance(self.model, spike_dhs.SearchSpikingConv2d_cell):
            return self.model(x[:, :, :2], x[:, :, 2:])
        if isinstance(self.model, spike_dhs.SpikeDHS):
            return torch.cat(self.model(x), dim=1)
        return self.model(x)


run('dhs_stem', Dhs(spike_dhs.SearchSpikingConv2d_stem(2, 3)), (2, 3, 2, 4, 4), True)
run('dhs_cell', Dhs(spike_dhs.SearchSpikingConv2d_cell([(2, 3, ''), (1, 3, '')])),
    (2, 3, 3, 4, 4), True)
args = SimpleNamespace(fea_step=3, fea_num_layers=8, fea_block_multiplier=3, fea_filter_multiplier=1)
dhs = spike_dhs.SpikeDHS(init_channels=2, args=args)
dhs._time_step = 2
dhs.classifier = spike_dhs.SpikingLinear(12, 3, spiking=False)
dhs.feature.auxiliary_head.conv1 = spike_dhs.SpikingConv2d(12, 3, 1, padding=0)
dhs.feature.auxiliary_head.conv2 = spike_dhs.SpikingConv2d(3, 5, 2, padding=0)
dhs.feature.auxiliary_head.classifier = spike_dhs.SpikingLinear(5, 3, spiking=False)
run('dhs', Dhs(dhs), (2, 2, 32, 32))
path = Path(__file__).resolve().parents[1] / 'tests/fixtures/snn_vision.tsv'
path.write_text('\n'.join(rows) + '\n', encoding='utf8')
