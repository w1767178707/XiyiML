"""Native PyTorch eval-fold weights, outputs and input derivatives on CPU."""
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils import fuse_conv_bn_eval, fuse_linear_bn_eval

torch.set_num_threads(1)
rows = [f"# torch {torch.__version__}, native CPU"]


def write(key, tensor):
    rows.append(key + "|" + ",".join(format(v, ".17g") for v in tensor.detach().flatten().tolist()))


def values(shape, shift, dtype):
    i = torch.arange(torch.Size(shape).numel())
    return (((i * 31 + shift) % 107 - 47).to(dtype) / 32).reshape(shape)


for tag, dtype in (("f32", torch.float32), ("f64", torch.float64)):
    for kind in ("linear", "conv"):
        for bias, affine, singleton in [(True, True, False), (True, False, False),
                                       (False, False, False), (False, True, False)] + (
            [(True, True, True), (False, True, True)] if kind == "linear" else []
        ):
            case = f"{kind}.{tag}.{int(bias)}{int(affine)}{int(singleton)}"
            n = 1 if singleton else 4
            if kind == "linear":
                layer = nn.Linear(3, 4, bias=bias, dtype=dtype)
                bn = nn.BatchNorm1d(n, eps=0.03125, affine=affine, dtype=dtype)
                xs = [2, 1, 3] if singleton else [2, 3]
            else:
                layer = nn.Conv2d(4, 4, (2,3), stride=(2,1), padding=(1,2), dilation=(2,1),
                                  groups=2, bias=bias, dtype=dtype)
                bn = nn.BatchNorm2d(n, eps=0.03125, affine=affine, dtype=dtype)
                xs = [2,4,4,5]
            with torch.no_grad():
                layer.weight.copy_(values(layer.weight.shape, 4, dtype))
                if bias:
                    layer.bias.copy_(values([4], 8, dtype))
                bn.running_mean.copy_(values([n], 9, dtype))
                bn.running_var.copy_(values([n], 3, dtype).square() + 0.125)
                if affine:
                    bn.weight.copy_(values([n], 58, dtype))
                    bn.bias.copy_(values([n], 32, dtype))
            bn.eval()
            layer.eval()
            if kind == "linear" and not affine:
                # Native 2.14 Linear fold assumes tensors for gamma and beta.
                # Use equivalent identity affine for folding and the actual
                # affine=False module in the separate unfused forward below.
                equivalent = nn.BatchNorm1d(n, eps=bn.eps, dtype=dtype).eval()
                equivalent.running_mean.copy_(bn.running_mean)
                equivalent.running_var.copy_(bn.running_var)
                folded = fuse_linear_bn_eval(layer, equivalent)
            else:
                folded = (fuse_linear_bn_eval if kind == "linear" else fuse_conv_bn_eval)(layer, bn)
            x = values(xs, 36, dtype).requires_grad_()
            y = folded(x)
            plain = bn(layer(x))
            torch.testing.assert_close(y, plain)
            loss = (y.square() + 0.25 * y).sum()
            g, = torch.autograd.grad(loss, x, create_graph=True)
            v = values(x.shape, 29, dtype)
            h, = torch.autograd.grad((g*v).sum(), x)
            write(case + ".w", folded.weight)
            # A singleton BN may generate a broadcast [1] bias in torch.
            write(case + ".b", folded.bias.expand(4))
            write(case + ".out", y)
            write(case + ".g", g)
            write(case + ".h", h)

path = Path(__file__).resolve().parents[1] / "tests/fixtures/eval_fusion_cpu.txt"
path.write_text("\n".join(rows) + "\n", encoding="utf-8")
