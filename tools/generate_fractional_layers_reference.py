"""CPU fractional pooling/shuffle oracle; fixed samples isolate RNG algorithms.

Forward/indices/VJP use native fractional kernels. HVP uses an independent
gather expression at the native-selected indices (fixed-selection extension).
Interval and NaN/tie semantics: PyTorch aten/native/FractionalMaxPool{2,3}d.cpp.
"""
from pathlib import Path
import math
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
rows = [f"# PyTorch {torch.__version__}; CPU; num_threads=1", "# native forward/VJP; fixed-selection gather HVP; explicit random_samples"]

def record(name, tensor):
    values = tensor.detach().reshape(-1).to(torch.float64).tolist()
    rows.append(name + "|" + ",".join(format(x, ".17g") for x in values))

def run(name, dim, dtype, shape, kernel, output, transposed=False):
    count = math.prod(shape)
    x = (torch.sin(torch.arange(count, dtype=torch.float64)*.713) + torch.arange(count, dtype=torch.float64)*.0007).reshape(shape).to(dtype)
    if transposed:
        x = x.transpose(-1, -2)
    x = x.detach().requires_grad_()
    n, c = x.shape[:2]
    samples = torch.tensor([.11 + .073*(i % 12) for i in range((n+1)*c*dim)], dtype=dtype).reshape(n+1,c,dim)
    y, indices = getattr(F, f"fractional_max_pool{dim}d")(x, kernel, output_size=output, return_indices=True, _random_samples=samples)
    seed = (.2 + torch.arange(y.numel(), dtype=torch.float64)*.013).reshape(y.shape).to(dtype)
    native_gradient = torch.autograd.grad(y, x, seed)[0]
    record(name+".input",x); record(name+".samples",samples)
    record(name+".output",y); record(name+".indices",indices)
    record(name+".seed",seed); record(name+".grad",native_gradient)
    if dtype in (torch.float32,torch.float64):
        z = x.reshape(n,c,-1).gather(-1,indices.reshape(n,c,-1)).reshape(y.shape)
        objective = ((z.sin()+.2*z.pow(3))*seed).sum()
        gradient = torch.autograd.grad(objective,x,create_graph=True)[0]
        direction = (.1+torch.cos(torch.arange(x.numel(),dtype=torch.float64)*.31)*.2).reshape(x.shape).to(dtype)
        hvp = torch.autograd.grad((gradient*direction).sum(),x)[0]
        record(name+".direction",direction); record(name+".hvp",hvp)

for dtype,label in [(torch.float64,"f64"),(torch.float32,"f32")]:
    run(f"2d.{label}",2,dtype,[2,2,7,8],[2,3],[4,4])
    run(f"2d_nc.{label}",2,dtype,[1,2,7,8],[3,2],[4,3],True)
    run(f"3d.{label}",3,dtype,[1,2,6,7,8],[2,2,3],[3,3,3])
for dtype,label in [(torch.float16,"f16"),(torch.bfloat16,"bf16")]:
    run(f"2d.{label}",2,dtype,[1,2,9,10],[2,2],[5,5])
    run(f"3d.{label}",3,dtype,[1,1,7,8,9],[2,2,2],[3,4,4])

for dim in [2,3]:
    shape = [1,1]+[6]*dim
    x = torch.full(shape,-torch.inf,dtype=torch.float64)
    y,ix = getattr(F,f"fractional_max_pool{dim}d")(x,2,output_size=[2]*dim,return_indices=True,_random_samples=torch.full([1,1,dim],.37,dtype=torch.float64))
    record(f"ties{dim}.indices",ix)
    x.fill_(1.)
    x.flatten()[0]=torch.nan; x.flatten()[1]=torch.nan
    y,ix = getattr(F,f"fractional_max_pool{dim}d")(x,2,output_size=[2]*dim,return_indices=True,_random_samples=torch.full([1,1,dim],.37,dtype=torch.float64))
    record(f"nan{dim}.output",y); record(f"nan{dim}.indices",ix)

path=Path(__file__).resolve().parents[1]/'tests/fixtures/fractional_layers_cpu.txt'
path.write_text("\n".join(rows)+"\n",encoding="utf-8")
print(f"wrote {len(rows)-2} arrays to {path}")
