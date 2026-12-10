"""Run trained Rust -> PyTorch and trained PyTorch -> Rust SafeTensors inference."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import safetensors
import torch
from safetensors.torch import load_file, save_model


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("binary", type=Path, help="built deploy_weights example")
    exe = args.parse_args().binary.resolve()
    torch.set_num_threads(1)
    x = torch.tensor([[1., -.5, 2.], [-1., 1.5, .25]])
    target = torch.tensor([[1., 0.], [-1., 1.]])
    model = torch.nn.Linear(3, 2)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[.5, -.25, .125], [-1., .5, .25]]))
        model.bias.copy_(torch.tensor([.25, -.125]))
    opt = torch.optim.SGD(model.parameters(), lr=.0625)

    def update():
        opt.zero_grad()
        torch.nn.functional.mse_loss(model(x), target).backward()
        opt.step()

    with tempfile.TemporaryDirectory() as temp:
        exported = Path(temp) / "rust-weights"
        def rust(action, path):
            out = subprocess.check_output([str(exe), action, str(path)], text=True)
            return torch.tensor(json.loads(out)).reshape(2, 2)
        actual = rust("export", exported)
        for _ in range(3):
            update()
        weights = load_file(str(exported))
        assert set(weights) == set(model.state_dict())
        for name, reference in model.state_dict().items():
            torch.testing.assert_close(weights[name], reference, atol=0, rtol=0)
        fresh = torch.nn.Linear(3, 2)
        fresh.load_state_dict(weights, strict=True)
        torch.testing.assert_close(actual, fresh(x), rtol=1e-6, atol=1e-7)
        update()
        trained = Path(temp) / "python.safetensors"
        save_model(model, str(trained))
        reloaded = rust("predict", trained)
        torch.testing.assert_close(reloaded, model(x), rtol=1e-6, atol=1e-7)
        print(json.dumps({"torch": torch.__version__, "safetensors": safetensors.__version__,
                          "state_keys": sorted(weights), "three_step_weights_exact": True,
                          "rust_to_torch_max_abs": (actual - fresh(x)).abs().max().item(),
                          "torch_to_rust_max_abs": (reloaded - model(x)).abs().max().item()}))


if __name__ == "__main__":
    main()
