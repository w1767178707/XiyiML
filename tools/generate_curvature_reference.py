"""Regenerate CPU functional.hvp/vhp and torch.func.hessian reference values."""
from pathlib import Path
import torch


def objective(x, y):
    return (x * y).sin().sum() + y.pow(3).sum() * 0.125


def main():
    rows = [f"# PyTorch {torch.__version__}, CPU"]

    def emit(name, tensor):
        rows.append(name + "=" + ",".join(format(v, ".17g") for v in tensor.detach().flatten().tolist()))

    for name, dtype in [("f32", torch.float32), ("f64", torch.float64)]:
        x = torch.tensor([[-0.8, 0.7], [0.2, -0.4]], dtype=dtype).T.requires_grad_()
        y = torch.tensor([0.3, -0.9], dtype=dtype, requires_grad=True)
        vx = torch.tensor([[0.2, 0.7], [-0.4, 0.5]], dtype=dtype, requires_grad=True)
        vy = torch.tensor([-0.1, 0.8], dtype=dtype, requires_grad=True)
        for op in [torch.autograd.functional.hvp, torch.autograd.functional.vhp]:
            val, prod = op(objective, (x, y), (vx, vy), create_graph=True)
            emit(f"{name}.{op.__name__}.value", val)
            for i,t in enumerate(prod):
                emit(f"{name}.{op.__name__}.{i}", t)
            outer = torch.autograd.grad(prod[0].sum() + prod[1].sum(), (x,y,vx,vy))
            for i,t in enumerate(outer):
                emit(f"{name}.{op.__name__}.outer{i}", t)
        blocks = torch.func.hessian(objective, argnums=(0,1))(x,y)
        for i,t in enumerate((x,y)):
            emit(f"{name}.diag{i}",blocks[i][i].reshape(t.numel(),t.numel()).diagonal())
    path = Path(__file__).resolve().parents[1] / "tests/fixtures/curvature_cpu.txt"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
