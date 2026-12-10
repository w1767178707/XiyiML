"""Development-only CPU FFT oracle; Rust tests read the committed text fixture."""
from pathlib import Path
import math
import torch

torch.set_num_threads(1)
rows = [f"# PyTorch {torch.__version__}; CPU float64; one thread; complex components are independent real leaves"]


def leaf(shape, offset):
    return torch.tensor([math.sin(i * 0.19 + offset) * 0.7 for i in range(math.prod(shape))],
                        dtype=torch.float64).reshape(shape).requires_grad_()


def write(name, tensor):
    rows.append(name + "=" + ",".join(f"{x:.17g}" for x in tensor.detach().flatten().tolist()))


def emit(name, shape, op, complex_input=True):
    real, imag = leaf(shape, 0.3), leaf(shape, 0.8)
    inputs = [real, imag] if complex_input else [real]
    output = op(torch.complex(real, imag) if complex_input else real)
    write(name + ".real", output.real)
    if output.is_complex():
        write(name + ".imag", output.imag)
        loss = output.real.tanh().square().sum() + output.imag.square().sum() * 0.3
    else:
        loss = output.tanh().square().sum()
    gradients = torch.autograd.grad(loss, inputs, create_graph=True)
    dot = sum((g * (x * 0.0 + 0.2)).sum() for x, g in zip(inputs, gradients))
    hvp = torch.autograd.grad(dot, inputs)
    for i, (g, h) in enumerate(zip(gradients, hvp)):
        write(name + f".grad{i}", g)
        write(name + f".hvp{i}", h)


emit("forward", [2, 5], lambda z: torch.fft.fft(z, n=7))
emit("inverse", [2, 3, 5], lambda z: torch.fft.ifft(z, dim=-2, norm="ortho"))
emit("multidim", [2, 3, 5], lambda z: torch.fft.fftn(z, s=[7, 3], dim=[-1, 0], norm="forward"))
emit("rfftn", [2, 3, 5], lambda x: torch.fft.rfftn(x, s=[4, 7], dim=[-2, -1], norm="ortho"), False)
emit("irfftn", [2, 3, 4], lambda z: torch.fft.irfftn(z, s=[5, 7], dim=[-2, -1]))
emit("irfft_even", [2, 6], lambda z: torch.fft.irfft(z, n=8))
emit("irfft_odd_pad", [2, 2], lambda z: torch.fft.irfft(z, n=7, norm="forward"))
emit("hfft", [2, 4], lambda z: torch.fft.hfft(z, n=7, norm="ortho"))
emit("ihfft", [2, 7], lambda x: torch.fft.ihfft(x, norm="forward"), False)
Path(__file__).with_name("fft_cpu.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
print(rows[0], "; arrays:", len(rows)-1)
