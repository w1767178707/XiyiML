"""Regenerate small PyTorch eval references for symbolic external ANN graphs."""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn import functional as F
from snn_bridge import export_ann


class Pyramid(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(2, 4, 3, padding="same", padding_mode="reflect"),
            nn.BatchNorm2d(4),
            nn.ReLU(),
        )
        self.pool = nn.MaxPool2d(2)
        self.fold = nn.Sequential(
            nn.ChannelShuffle(2), nn.PixelShuffle(2), nn.PixelUnshuffle(2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(8, 2)

    def forward(self, x):
        skip = self.stem(x)
        pooled = self.pool(skip)
        y = F.interpolate(pooled, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        y = self.fold(torch.cat((skip - y, y * skip), dim=1))
        return self.head(y.reshape(y.shape[0], -1))


class Sign(nn.Module):
    def forward(self, x):
        return torch.cond(
            x.mean() > 0,
            lambda t: torch.relu(t + 0.125),
            lambda t: torch.relu(t * 0.5 - 0.25),
            (x,),
        )


class Size(nn.Module):
    def forward(self, x):
        y = torch.cond(x.size(-1) >= 4, lambda t: t * 2, lambda t: t - 0.125, (x,))
        return torch.relu(y)


class Nested(nn.Module):
    def forward(self, x):
        feature = x - 0.25

        def low(t):
            return torch.cond(t.sum() == 0, lambda u: u + 0.25, lambda u: u * 0.5, (t,))

        return torch.relu(torch.cond(feature.mean() <= 0, low, lambda t: t + 0.5, (feature,)))


class PythonIf(nn.Module):
    def forward(self, x):
        return x.relu() if x.sum() > 0 else x + 1


class BadPredicate(nn.Module):
    def forward(self, x):
        return torch.cond(x.sum(dim=1) > 0, lambda t: t * 2, lambda t: t + 1, (x,))


def values(shape, bias=0.0, dtype=torch.float32):
    return torch.linspace(-1, 1, int(torch.tensor(shape).prod()), dtype=dtype).reshape(shape) + bias


def row(t):
    return ",".join(map(str, t.shape)), " ".join(map(str, t.flatten().tolist()))


@torch.no_grad()
def main():
    torch.manual_seed(21)
    torch.set_num_threads(1)
    signal = nn.Sequential(
        nn.Conv1d(2, 2, 3, padding=1, groups=2),
        nn.BatchNorm1d(2, affine=False), nn.ReLU(), nn.AdaptiveMaxPool1d(2),
    ).double()
    volume = nn.Sequential(
        nn.Conv3d(1, 2, 1), nn.BatchNorm3d(2), nn.ReLU(), nn.AdaptiveAvgPool3d((1, 1, 2)),
    )
    pyramid = Pyramid()
    pyramid.stem[1].running_mean.copy_(torch.tensor([-0.3, 0.1, 0.125, -0.25]))
    pyramid.stem[1].running_var.copy_(torch.tensor([1.5, 0.75, 1.25, 0.875]))
    resize = nn.Sequential(nn.ReLU(), nn.Upsample(scale_factor=2, mode="nearest"))
    cases = (
        ("pyramid", pyramid, [values((1, 2, 3, 4)), values((2, 2, 5, 3))]),
        ("sign", Sign(), [values((2, 5), 0.25), values((2, 5), -0.25)]),
        ("size", Size(), [values((2, 3)), values((2, 5))]),
        ("nested", Nested(), [torch.tensor([[1., 0.5, 0.5, 0.]]), torch.tensor([[1., 0., 0., 0.]]),
                              torch.tensor([[0.5, 0., 0., 0.]])]),
        ("signal", signal, [values((2, 2, 5), dtype=torch.float64)]),
        ("volume", volume, [values((1, 1, 2, 2, 3))]),
        ("resize", resize, [values((1, 1, 2, 3))]),
    )
    rows = []
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.safetensors"
        for invalid in (PythonIf(), BadPredicate(), nn.Upsample(scale_factor=1.5)):
            try:
                export_ann(nn.Sequential(invalid).eval(), path)
            except ValueError:
                assert not path.exists()
            else:
                raise AssertionError("invalid graph accepted")
        for name, model, inputs in cases:
            model.eval()
            export_ann(model, path)
            rows.append("\t".join(("model", name, path.read_bytes().hex())))
            for x in inputs:
                rows.append("\t".join(("case", *row(x), *row(model(x)))))
    target = Path(__file__).resolve().parents[1] / "tests/fixtures/snn_external_dynamic.tsv"
    target.write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
