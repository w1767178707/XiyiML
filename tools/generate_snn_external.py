"""Rebuild the external ANN residual conversion fixture and check export rejection."""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from snn_bridge import export_ann


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(2, 2, 3, padding=1, groups=2, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(),
        )
        self.pool = nn.AvgPool2d(2, 1, 1, count_include_pad=False)
        self.final = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 3))

    def forward(self, x):
        fused = torch.relu(self.branch(x) + x)
        return self.final(self.pool(torch.cat((fused, x), dim=1)))


torch.manual_seed(17)
model = Residual()
model.branch[1].running_mean.copy_(torch.tensor([0.625, -0.3]))
model.branch[1].running_var.copy_(torch.tensor([1.25, 0.25]))
x = torch.linspace(-1, 1, 48).reshape(2, 2, 3, 4)
with TemporaryDirectory() as directory:
    path = Path(directory) / "fx.safetensors"
    for invalid in (model, nn.Sequential(nn.Sigmoid()).eval(), nn.Sequential(nn.ReLU(inplace=True)).eval()):
        try:
            export_ann(invalid, path)
        except ValueError:
            assert not path.exists()
        else:
            raise AssertionError("unsupported operator or training mode was silently accepted")
    model.eval()
    export_ann(model, path)
    rows = [path.read_bytes().hex()]
    for t in (x, model(x)):
        rows.append("\t".join(str(v) for v in t.detach().flatten().tolist()))
    target = Path(__file__).resolve().parents[1] / "tests/fixtures/snn_external.tsv"
    target.write_text("\n".join(rows) + "\n", encoding="utf8")
