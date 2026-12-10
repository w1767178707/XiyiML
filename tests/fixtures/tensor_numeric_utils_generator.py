"""Development-only PyTorch CPU oracle for NaN and triangular utilities."""
from pathlib import Path
import torch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
records = [f"# PyTorch {torch.__version__}; CPU; float64 unless named otherwise"]


def save(name, value):
    records.append(name + "|" + ",".join(format(float(v), ".17g") for v in value.detach().reshape(-1)))


def check(name, output, x):
    save(name + ".out", output)
    loss = output.square().sum()
    gradient = torch.autograd.grad(loss, x, create_graph=True)[0]
    save(name + ".grad", gradient)
    direction = (torch.arange(x.numel()) * 0.03 + 0.2).reshape(x.shape)
    hvp = torch.autograd.grad((gradient * direction).sum(), x, allow_unused=True)[0]
    save(name + ".hvp", torch.zeros_like(x) if hvp is None else hvp)


x = torch.tensor([[float("nan"), float("inf"), -2.], [float("-inf"), 0., 3.]], requires_grad=True)
check("replace", x.nan_to_num(nan=1.5, posinf=4., neginf=-5.), x)

for dtype in [torch.float16, torch.bfloat16, torch.float32, torch.float64]:
    x = torch.tensor([float("nan"), float("inf"), float("-inf"), -0., 2.], dtype=dtype)
    save(str(dtype) + ".limits", x.nan_to_num())

x = torch.tensor([float("nan"), float("nan"), 2.], requires_grad=True)
for name, output in [("nansum.seed", x.nansum()), ("replace.seed", x.nan_to_num())]:
    seed = torch.full_like(output, float("nan"))
    save(name, torch.autograd.grad(output, x, seed)[0])

values = [float("nan"), 1., 2., 3., float("nan"), -2., 4., 2., float("nan"), -1., 0., 5.]
for mean in [False, True]:
    for case, (dims, keepdim) in enumerate([((0, -1), False), ((1,), True), ((), False)]):
        x = torch.tensor(values).reshape(2, 3, 2).requires_grad_()
        op = x.nanmean if mean else x.nansum
        check(f"{'mean' if mean else 'sum'}.{case}", op(dim=dims, keepdim=keepdim), x)
    x = torch.tensor(values).reshape(2, 3, 2).transpose(0, 2).requires_grad_()
    check(f"{'mean' if mean else 'sum'}.strided", (x.nanmean if mean else x.nansum)(dim=(0, 1), keepdim=True), x)

x = torch.tensor([[float("nan"), float("nan")], [2., float("nan")]], requires_grad=True)
y = x.nanmean(1)
save("mean.all_nan.out", y)
save("mean.all_nan.grad", torch.autograd.grad(y.sum(), x)[0])
for dtype in [torch.float16, torch.bfloat16]:
    x = torch.ones(70000, dtype=dtype, requires_grad=True)
    y = x.nanmean()
    save(str(dtype) + ".large_mean", y)
    save(str(dtype) + ".large_grad", torch.autograd.grad(y, x)[0][:3])

for upper in [False, True]:
    for offset in [-3, -1, 0, 2, 4]:
        x = ((torch.arange(24) % 7) * .17 - .4).reshape(2, 3, 4).transpose(0, 2).requires_grad_()
        check(f"{'upper' if upper else 'lower'}.{offset}", (x.triu if upper else x.tril)(offset), x)
        save(f"{'upper' if upper else 'lower'}.indices.{offset}", (torch.triu_indices if upper else torch.tril_indices)(3, 4, offset))

save("one_hot.inferred", torch.nn.functional.one_hot(torch.tensor([[2, 0, 1], [1, 3, 0]])))
save("one_hot.explicit", torch.nn.functional.one_hot(torch.tensor([[2, 0, 1], [1, 3, 0]]).T, 5))
Path(__file__).with_name("tensor_numeric_utils_cpu.txt").write_text("\n".join(records) + "\n", encoding="utf-8")
print(f"wrote {len(records) - 1} arrays")
