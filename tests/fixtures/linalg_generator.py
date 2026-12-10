"""Generate development-only CPU references; Rust tests read the committed TSV."""
from pathlib import Path
import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
rows = [f"# torch={torch.__version__}; dtype=f64; device=cpu; threads=1"]

def put(name, tensor):
    values = ",".join(format(x, ".17g") for x in tensor.detach().reshape(-1).tolist())
    shape = ",".join(map(str, tensor.shape))
    rows.append("\t".join((name, shape, values)))

a = torch.tensor([[3.0, -0.4, 0.7], [0.2, 2.1, -0.3], [-0.6, 0.4, 1.8]], requires_grad=True)
b = torch.tensor([[0.3, -0.7], [1.2, 0.5], [-0.4, 0.8]], requires_grad=True)
x = torch.linalg.solve(a, b)
put("solve", x)
ga, gb = torch.autograd.grad(x.square().mean(), (a, b))
put("solve_da", ga); put("solve_db", gb)

a = torch.tensor([[[3., 1.], [1., 2.]], [[2., -0.2], [0.5, 4.]]], requires_grad=True)
y = torch.linalg.inv(a)
put("inv_batch", y)
put("inv_batch_da", torch.autograd.grad(y.square().mean(), a)[0])
y = torch.linalg.det(a)
put("det_batch", y)
put("det_batch_da", torch.autograd.grad(y.square().sum(), a)[0])
sign, log = torch.linalg.slogdet(a)
put("slogdet_sign", sign); put("slogdet_log", log)
put("slogdet_da", torch.autograd.grad(log.square().sum(), a)[0])

spd = torch.tensor([[4., 0.8, -0.4], [0.8, 3., 0.5], [-0.4, 0.5, 2.]], requires_grad=True)
weights = torch.tensor([[0.2, -0.4, 0.7], [-0.1, 0.6, 0.3], [0.8, -0.5, 1.2]])
for upper in (False, True):
    chol = torch.linalg.cholesky(spd, upper=upper)
    suffix = "upper" if upper else "lower"
    put("chol_" + suffix, chol)
    put("chol_" + suffix + "_da", torch.autograd.grad((chol * weights).square().sum(), spd)[0])

rect = torch.tensor([[0.2, 0.7, -0.3], [1.1, -0.4, 0.8], [0.5, 0.9, 1.3], [-0.6, 0.1, 0.4]], requires_grad=True)
q, r = torch.linalg.qr(rect)
sign = torch.diagonal(r).sign().detach()
q, r = q * sign.unsqueeze(0), r * sign.unsqueeze(1)
put("qr_q", q); put("qr_r", r)
qw = torch.linspace(-0.7, 0.9, q.numel()).reshape(q.shape)
rw = torch.linspace(0.2, 1.0, r.numel()).reshape(r.shape)
put("qr_q_da", torch.autograd.grad((q * qw).square().sum(), rect, retain_graph=True)[0])
put("qr_r_da", torch.autograd.grad((r * rw).square().sum(), rect)[0])

w, v = torch.linalg.eigh(spd)
largest = v.abs().argmax(dim=0)
sign = v[largest, torch.arange(v.shape[1])].sign().detach()
v = v * sign.unsqueeze(0)
put("eigh_w", w); put("eigh_v", v)
put("eigh_w_da", torch.autograd.grad((w * torch.tensor([0.2, 0.7, 1.3])).square().sum(), spd, retain_graph=True)[0])
put("eigh_v_da", torch.autograd.grad((v * weights).square().sum(), spd)[0])

destination = Path(__file__).with_name("linalg_cpu.tsv")
destination.write_text("\n".join(rows) + "\n", encoding="utf-8")
print(f"Generated {len(rows)-1} linalg fixtures using PyTorch {torch.__version__}")
