"""Exercise both directions of graph exchange and reject malformed programs."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from xiyi_graph import export_graph, load_graph


class Branches(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(3, 4)
        self.reduction = torch.nn.Linear(4, 2, bias=False)

    def forward(self, x, y):
        active = torch.relu(self.projection(x) + self.projection(y))
        scores = active @ active.transpose(0, 1)
        scaled = self.reduction(active * active) * 0.25
        return scores.softmax(dim=1), scaled, active.reshape(-1, 2, 2).permute(0, 2, 1)


def classifier():
    norm = nn.BatchNorm2d(4, eps=0.001)
    norm.running_mean.copy_(torch.tensor([0.5, 0.1, -0.5, 0.3]))
    norm.running_var.copy_(torch.tensor([0.6, 1., 1.2, 0.7]))
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([-0.4, 0.9, 1., 0.75]))
        norm.bias.copy_(torch.tensor([0.1, -0.2, 0.2, 0.]))
    return nn.Sequential(
        nn.Conv2d(2, 4, 3, groups=2, dilation=(2, 1), padding=(2, 1), bias=False),
        norm, nn.ReLU(), nn.MaxPool2d(2), nn.AvgPool2d(3, 2, 1, count_include_pad=False),
        nn.Flatten(), nn.Linear(16, 3),
    )


def invalid_cases():
    for bad in ("unknown 0", "linear 0 absent 3 2 1", "add 1 2", "reshape 0 -1 -1",
                "max_pool2d 0 2 2 0 1 1 1", "avg_pool2d 0 2 2 1 1 1 1 3"):
        yield bad, {}
    conv = {"a.weight": torch.ones(4, 1, 3, 3)}
    for groups in (0, 1, 3):
        yield f"conv2d 0 a 2 4 0 {groups} 3 3 1 1 1 1 1 1", conv
    valid = "conv2d 0 a 2 4 0 2 3 3 1 1 1 1 1 1"
    yield valid, {"a.weight": torch.full((4, 1, 3, 3), float("inf"))}
    yield valid + "\nrelu 2\nmax_pool2d 3 2 2 2 2 0 0\n" + valid.replace("0 a", "4 a"), conv
    yield valid + "\n" + valid[:-1] + "2", conv
    yield valid.replace("0 2 3", "1 2 3"), {**conv, "a.bias": torch.ones(4, dtype=torch.float64)}
    bn = {"b." + name: torch.ones(4) for name in ("weight", "bias", "running_mean", "running_var")}
    for eps in ("nan", "0", "-0.01", "1e-80", "1e80"):
        yield f"batch_norm2d 0 b 4 {eps}", bn
    yield "batch_norm2d 0 b 4 0.001", {**bn, "b.running_var": -torch.ones(4)}
    yield "batch_norm2d 0 b 4 0.001", {**bn, "b.running_mean": torch.ones(4, dtype=torch.float64)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="built graph_exchange example")
    parser.add_argument("--gpu-binary", type=Path, help="optional graph_exchange_gpu executable")
    args = parser.parse_args()
    exe = args.binary.resolve()
    torch.manual_seed(10)
    torch.set_num_threads(1)
    errors = {}
    with tempfile.TemporaryDirectory() as temp:
        gpu_cases = []

        def rust(action, batch):
            return json.loads(subprocess.check_output([exe, action, path, str(batch)], text=True))

        def compare(key, expected, actual):
            refs = expected if isinstance(expected, tuple) else (expected,)
            shapes, values = actual
            for ref, shape, result in zip(refs, shapes, values, strict=True):
                got = torch.tensor(result).reshape(shape)
                torch.testing.assert_close(got, ref, rtol=2e-5, atol=1e-6)
                errors[key] = max(errors.get(key, 0.), (got - ref).abs().max().item())

        for source in ("torch", "rust"):
            for kind, model in (("dense", Branches), ("cnn", classifier)):
                suffix = "-cnn" if kind == "cnn" else ""
                key = source + "_" + kind
                path = Path(temp) / f"{key}.safetensors"
                if source == "torch":
                    net = model().eval()
                    export_graph(net, path)
                else:
                    original = rust("export" + suffix, 1)
                    net = load_graph(path)
                    assert original == rust("predict" + suffix, 1)
                subprocess.run([exe, "validate", path], check=True)
                if kind == "cnn":
                    for bad_input in (torch.ones(2, 8, 8), torch.ones(1, 3, 8, 8),
                                      torch.ones(1, 2, 8, 8, dtype=torch.float64)):
                        try:
                            load_graph(path)(bad_input)
                        except (RuntimeError, ValueError):
                            pass
                        else:
                            raise AssertionError("accepted invalid CNN input")
                for batch in (1, 3, 7):
                    if kind == "cnn":
                        x = torch.arange(128 * batch).reshape(batch, 2, 8, 8).float()
                        inputs = ((x % 47) / 16 - 1,)
                    else:
                        x = torch.arange(3 * batch).reshape(batch, 3).float()
                        inputs = (x / 4 - 1, 1 - x / 8)
                    expected = net(*inputs)
                    torch.testing.assert_close(load_graph(path)(*inputs), expected)
                    compare(key + "_cpu", expected, rust("predict" + suffix, batch))
                    if args.gpu_binary:
                        data = Path(temp) / f"{key}_{batch}.safetensors"
                        save_file({str(i): x for i, x in enumerate(inputs)}, str(data))
                        gpu_cases.append((path, data, key + "_gpu", expected))

        if gpu_cases:
            pairs = [p for model, data, _, _ in gpu_cases for p in (model, data)]
            output = subprocess.check_output([args.gpu_binary.resolve(), *pairs], text=True)
            for (_, _, key, expected), line in zip(gpu_cases, output.splitlines(), strict=True):
                compare(key, expected, json.loads(line))

        for unsupported in (nn.BatchNorm2d(2), nn.BatchNorm2d(2, track_running_stats=False).eval(),
                            nn.Conv2d(1, 2, 3, padding_mode="reflect"), nn.MaxPool2d(2, ceil_mode=True),
                            nn.AvgPool2d(2, divisor_override=3)):
            old = path.read_bytes()
            try:
                export_graph(unsupported, path)
            except ValueError:
                assert path.read_bytes() == old
            else:
                raise AssertionError(f"unexpected export: {unsupported}")
        invalid = list(invalid_cases())
        for bad, tensors in invalid:
            save_file(tensors, str(path), metadata={"xiyiml.graph": f"xiyi-v1 2\n{bad}\noutputs 2"})
            try:
                load_graph(path)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Python accepted {bad}")
            rejected = subprocess.run([exe, "validate", path], capture_output=True)
            assert rejected.returncode == 1 and b"Error:" in rejected.stderr, (bad, rejected)
    print(json.dumps({"max_abs": errors, "batches": [1, 3, 7], "invalid_rejected": len(invalid)}))


if __name__ == "__main__":
    main()
