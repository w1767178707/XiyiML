"""Generate reference fixtures; PyTorch is a development oracle, not a runtime dependency."""
from pathlib import Path
import torch

torch.set_num_threads(1)
cases = {
    "transpose": lambda x: x.transpose(0, 1),
    "reshape": lambda x: x.reshape(3, 2),
    "narrow": lambda x: x[:, 1:3],
    "expand": lambda x: x.unsqueeze(0).expand(4, 2, 3),
    "softmax": lambda x: x.softmax(-1),
    "log_softmax": lambda x: x.log_softmax(-1),
    "logsumexp": lambda x: x.logsumexp(-1),
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "relu": torch.relu,
    "gelu": lambda x: torch.nn.functional.gelu(x),
    "gelu_tanh": lambda x: torch.nn.functional.gelu(x, approximate="tanh"),
    "silu": torch.nn.functional.silu,
    "softplus": torch.nn.functional.softplus,
    "var": lambda x: x.var(-1, correction=1),
    "std": lambda x: x.std(-1, correction=1),
    "cumsum": lambda x: x.cumsum(-1),
    "norm": lambda x: torch.linalg.vector_norm(x, ord=2, dim=-1),
    "topk": lambda x: x.topk(2, dim=-1).values,
    "gather": lambda x: x.gather(1, torch.tensor([[2, 0], [1, 1]])),
    "masked_fill": lambda x: x.masked_fill(x > 0, 0.125),
    "einsum": lambda x: torch.einsum("ij,jk->ik", x, torch.tensor([[0.2, 0.7], [-0.4, 0.5], [0.8, -0.6]], dtype=x.dtype)),
}

output = [f"# torch={torch.__version__}; device=cpu; threads=1; objective=mean(output**2)"]
for dtype, label in [(torch.float64, "f64"), (torch.float32, "f32")]:
    for name, fn in cases.items():
        x = torch.tensor([[-1.2, -0.4, 0.3], [0.8, 1.1, 2.0]], dtype=dtype, requires_grad=True)
        y = fn(x)
        y.square().mean().backward()
        shape = ",".join(map(str, y.shape))
        values = ",".join(format(v, ".17g") for v in y.detach().reshape(-1).tolist())
        gradient = ",".join(format(v, ".17g") for v in x.grad.reshape(-1).tolist())
        output.append("\t".join([name, label, shape, values, gradient]))
destination = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "torch_cpu.tsv"
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text("\n".join(output) + "\n", encoding="utf-8")
print(f"Generated {len(output)-1} CPU tensor fixtures using PyTorch {torch.__version__}")
