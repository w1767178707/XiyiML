"""Generate CPU float64 full-batch references for sharded affine and batch normalization."""
import argparse
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def gloo_rank(rank, folder):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    folder = Path(folder)
    dist.init_process_group("gloo", rank=rank, world_size=2,
                            init_method=(folder / "store").as_uri(), timeout=timedelta(seconds=30))
    try:
        layer = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        with torch.no_grad():
            layer.weight.fill_(2. + rank)
        model = DistributedDataParallel(layer)
        x = torch.tensor([[3.], [5.]] if rank == 0 else [[-2.]], dtype=torch.float64)
        model(x).sum().backward()
        grad = layer.weight.grad.item()
        torch.optim.SGD(model.parameters(), lr=0.25).step()
        (folder / str(rank)).write_text(f"gloo_dw {grad:.17g}\ngloo_weight {layer.weight.item():.17g}\n",
                                        encoding="utf8")
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gloo", action="store_true",
                        help="also regenerate the two-process native PyTorch CPU DDP reference")
    args = parser.parse_args()
    dtype = torch.float64
    values = {}
    x = torch.tensor([[1.0, -2.0], [0.5, 3.0], [-1.0, 0.25], [2.5, 1.0], [4.0, -1.0]],
                     dtype=dtype, requires_grad=True)
    layer = torch.nn.Linear(2, 2, dtype=dtype)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[2.0, -0.5], [-1.0, 3.0]], dtype=dtype))
        layer.bias.copy_(torch.tensor([0.25, -0.75], dtype=dtype))
    seed = torch.arange(1, 11, dtype=dtype).reshape_as(x) / 8
    y = layer(x)
    y.backward(seed)
    values.update(linear_y=y, linear_dx=x.grad, linear_dw=layer.weight.grad, linear_db=layer.bias.grad)
    x = torch.tensor([[1., 2.], [3., -1.], [7., 4.]], dtype=dtype, requires_grad=True)
    layer = torch.nn.BatchNorm1d(2, eps=1e-5, momentum=0.25, dtype=dtype)
    seed = torch.tensor([[1., -2.], [0.25, 3.], [-0.75, 1.]], dtype=dtype)
    y = layer(x)
    y.backward(seed)
    values.update(bn_y=y, bn_dx=x.grad, bn_dw=layer.weight.grad, bn_db=layer.bias.grad,
                  bn_mean=layer.running_mean, bn_var=layer.running_var,
                  bn_eval=layer.eval()(x.detach()))
    out = Path(__file__).resolve().parents[1] / "tests/fixtures/parallel_cpu.txt"
    out.write_text("".join(f"{key} " + " ".join(format(v, ".17g") for v in t.detach().reshape(-1).tolist()) + "\n"
                           for key, t in values.items()), encoding="utf8")
    if args.gloo:
        if not torch.distributed.is_gloo_available():
            parser.error("--gloo requires a PyTorch build with the Gloo backend")
        with TemporaryDirectory() as folder:
            torch.multiprocessing.spawn(gloo_rank, args=(folder,), nprocs=2, join=True)
            results = [(Path(folder) / str(rank)).read_text(encoding="utf8") for rank in range(2)]
            if results[0] != results[1]:
                raise ValueError("DDP ranks produced different gradients or parameters")
            out.with_name("parallel_gloo.txt").write_text(results[0], encoding="utf8")


if __name__ == "__main__":
    main()
