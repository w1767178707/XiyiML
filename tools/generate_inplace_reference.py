"""Regenerate the in-place activation forward and backward fixtures with PyTorch CPU."""
from pathlib import Path

import torch
import torch.nn.functional as F


def numbers(tensor):
    return ",".join(format(x, ".17g") for x in tensor.detach().tolist())


def main():
    values = [-80., -2., -1., -.25, -0., 0., .25, 1., 2., float("nan")]
    seed = [2., -1., .5, -2., 1., 2., -1., .5, 1., 1.]
    cases = {
        "relu": F.relu_,
        "threshold": lambda x: F.threshold_(x, .25, 2.),
        "hardtanh": lambda x: F.hardtanh_(x, -1., 1.),
        "elu": lambda x: F.elu_(x, .5),
        "leaky_relu": lambda x: F.leaky_relu_(x, .125),
        "rrelu_eval": lambda x: F.rrelu_(x, .125, .375, False),
        "rrelu_train": lambda x: F.rrelu_(x, .25, .25, True),
    }
    path = Path(__file__).resolve().parents[1] / "tests/fixtures/inplace_activations_cpu.txt"
    with path.open("w", encoding="utf-8", newline="\n") as out:
        out.write(f"# PyTorch {torch.__version__} CPU | dtype | operator | output | weighted VJP\n")
        for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
            for name, op in cases.items():
                if dtype == torch.float16 and name == "rrelu_train":
                    continue
                leaf = torch.tensor(values, dtype=dtype, device="cpu", requires_grad=True)
                x = leaf.clone()
                ptr = x.data_ptr()
                assert op(x) is x and x.data_ptr() == ptr
                x.backward(torch.tensor(seed, dtype=dtype))
                out.write(f"{dtype}|{name}|{numbers(x)}|{numbers(leaf.grad)}\n")


if __name__ == "__main__":
    main()
