"""Development-only PyTorch CPU oracle; Rust tests consume the committed text."""
from pathlib import Path
import torch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
records = [f"# PyTorch {torch.__version__}; CPU float64; threads=1"]

def save(name, value):
    records.append(name + "|" + ",".join(format(float(v), ".17g") for v in value.detach().reshape(-1)))

def tensor(shape, shift=0):
    n = 1
    for d in shape:
        n *= d
    return ((torch.arange(n) % 7) * .17 - .4 + shift).reshape(shape).requires_grad_()

def check(name, output, inputs):
    save(name + ".out", output)
    gradients = torch.autograd.grad(output.square().sum(), inputs, create_graph=True)
    directional = 0
    for i, gradient in enumerate(gradients):
        save(name + f".g{i}", gradient)
        direction = (torch.arange(gradient.numel()) * .03 + .2).reshape(gradient.shape)
        directional = directional + (gradient * direction).sum()
    products = torch.autograd.grad(directional, inputs, allow_unused=True)
    for i, (p, x) in enumerate(zip(products, inputs)):
        save(name + f".h{i}", torch.zeros_like(x) if p is None else p)

cases = [
    ("...ij,...jk->...ik", [(2,1,2,3), (3,3,2)]),
    ("...ii->...", [(2,3,3)]),
    ("ji", [(2,3)]),
    ("...ij,...ij->", [(2,2,2), (2,2)]),
    ("ij,jk", [(2,3), (3,2)]),
    ("iji->j", [(2,3,2)]),
]
for i, (equation, shapes) in enumerate(cases):
    xs = [tensor(shape, .11 * j) for j, shape in enumerate(shapes)]
    check(f"einsum{i}", torch.einsum(equation, *xs), xs)

index = torch.tensor([[0,0,1,2], [1,1,0,0]])
for reduction in ["sum", "prod", "mean", "amax", "amin"]:
    for include in [False, True]:
        base = torch.tensor([[2.,3.,7.], [5.,0.,1.]], requires_grad=True)
        src = torch.tensor([[2.,2.,0.,-1.], [3.,4.,0.,1.]], requires_grad=True)
        check(f"scatter.{reduction}.{int(include)}", base.scatter_reduce(1,index,src,reduction,include_self=include), [base,src])

x = tensor((3,4,2)); values = tensor((2,3,1), .5)
i = torch.tensor([[0],[-1]]); j = torch.tensor([[1,2,1]])
check("put", x.index_put((i,j), values.expand(2,3,2), accumulate=True), [x,values])

Path(__file__).with_name("tensor_extensions_cpu.txt").write_text("\n".join(records) + "\n", encoding="utf-8")
print(f"wrote {len(records)-1} arrays")
