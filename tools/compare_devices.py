"""Same-device FP32 latency and numerical checks against PyTorch and SpikingJelly."""

import argparse
import copy
import importlib.metadata
import json
import math
import platform
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from decimal import Decimal

import numpy as np
import torch
import torch.nn.functional as F
from spikingjelly.activation_based import neuron, surrogate


class GatedResidual(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Linear(128, 128)
        self.gate = torch.nn.Linear(128, 128)
        self.head = torch.nn.Linear(128, 10)

    def forward(self, x):
        return self.head(x + self.value(x) * self.gate(x).sigmoid())


class AttentionClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(64, 192)
        self.head = torch.nn.Linear(64, 10)

    def forward(self, x):
        q, k, v = self.projection(x).chunk(3, dim=-1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.head((x + y).mean(dim=1))


class GruClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.GRU(64, 64, batch_first=True)
        self.head = torch.nn.Linear(64, 10)

    def forward(self, x):
        encoded, _ = self.encoder(x)
        return self.head(encoded.mean(dim=1))

    def xiyi_parameters(self):
        # Both use r,z,n gates and apply reset after the hidden affine map.
        e = self.encoder
        yield from (e.weight_ih_l0, e.bias_ih_l0, e.weight_hh_l0, e.bias_hh_l0)
        yield from self.head.parameters()


class MultiheadClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.MultiheadAttention(64, 4, batch_first=True)
        self.head = torch.nn.Linear(64, 10)

    def forward(self, x):
        encoded, _ = self.encoder(x, x, x, need_weights=False)
        return self.head(encoded.mean(dim=1))

    def xiyi_parameters(self):
        # XiyiML exports separate Q, K and V affine maps. Fill PyTorch's packed views.
        e = self.encoder
        for weight, bias in zip(e.in_proj_weight.chunk(3), e.in_proj_bias.chunk(3)):
            yield weight
            yield bias
        yield from e.out_proj.parameters()
        yield from self.head.parameters()


class SharedProjection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(32, 32)
        self.head = torch.nn.Linear(16, 10)

    def forward(self, x):
        a = self.projection(x)
        b = self.projection(F.silu(a))
        return self.head(torch.bmm(a, b.transpose(1, 2)).mean(dim=1))


class LifRate(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = neuron.LIFNode(tau=2., decay_input=True, v_threshold=1., v_reset=0.,
                                   surrogate_function=surrogate.Sigmoid(alpha=4.),
                                   step_mode="m", backend="torch")

    def forward(self, x):
        self.cell.reset()
        return self.cell(x.transpose(0, 1)).mean(dim=0)


def paired_run(args, device, directory):
    command = [str(args.binary.resolve()), str(directory), str(args.threads),
               str(args.warmup), str(args.samples)]
    if device == "cuda":
        command.append(torch.cuda.get_device_name())
    completed = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
    rust = {key: float(ms) for key, ms in (line.split() for line in completed.stdout.splitlines())}
    reference = {}
    errors = {}

    def load(name, *shape, on=device):
        array = np.fromfile(directory / f"{name}.f32", dtype="<f4").reshape(shape)
        return torch.from_numpy(array).to(on)

    def check(name, actual, exact=False):
        expected = load(name.removesuffix("_cupy"), *actual.shape, on=actual.device)
        if not (torch.isfinite(expected).all() and torch.isfinite(actual).all()):
            raise ValueError(f"non-finite values in {name}")
        error = (expected - actual).abs().max().item()
        errors[name] = error
        tolerance = 0 if exact else 2e-5
        torch.testing.assert_close(expected, actual, atol=tolerance, rtol=tolerance,
                                   msg=lambda msg: f"{device} {name}: {msg}")

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    def measure(name, run):
        sync()
        timings = []
        for i in range(args.warmup + args.samples):
            value = None
            start = time.perf_counter_ns()
            value = run()
            sync()
            elapsed = (time.perf_counter_ns() - start) * 1e-6
            if i >= args.warmup:
                timings.append(elapsed)
        reference[name] = statistics.median(timings)
        return value

    @torch.enable_grad()
    def train(name, model, x, labels, *, host=False):
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)

        def step():
            opt.zero_grad(set_to_none=True)
            batch, classes = (x.to(device), labels.to(device)) if host else (x, labels)
            loss = F.cross_entropy(model(batch), classes)
            loss.backward()
            opt.step()
            return loss.item() if host else loss

        last = measure(name, step)
        with torch.no_grad():
            model.eval()
            if host:
                check(name.removesuffix("_sgd") + "_loss", torch.tensor(last, dtype=torch.float32))
                check(name, model(x.to(device)).cpu())
            else:
                check(name, model(x))

    for batch, width, hidden, classes in [(32, 256, 128, 10), (256, 512, 512, 128),
                                          (512, 1024, 1024, 256)]:
        key = f"mlp{batch}"
        model = torch.nn.Sequential(torch.nn.Linear(width, hidden), torch.nn.ReLU(),
                                    torch.nn.Linear(hidden, classes)).to(device)
        x = load(key + "_x", batch, width)
        labels = torch.arange(batch, device=device) % classes
        with torch.no_grad():
            for i, layer in enumerate([model[0], model[2]]):
                layer.weight.copy_(load(f"{key}_w{i}", *layer.weight.shape))
                layer.bias.copy_(load(f"{key}_b{i}", *layer.bias.shape))
            model.eval()
            check(key + "_infer", measure(key + "_infer", lambda: model(x)))
            host_model = copy.deepcopy(model) if batch == 256 and device == "cuda" else None
        train(key + "_sgd", model, x, labels)
        if host_model is not None:
            host_x = x.cpu()
            with torch.no_grad():
                check("host256_infer", measure("host256_infer", lambda: host_model(host_x.to(device)).cpu()))
            train("host256_sgd", host_model, host_x, labels.cpu(), host=True)

    with torch.no_grad():
        cnn = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(16, 32, 3, padding=1), torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d((1, 1)), torch.nn.Flatten(), torch.nn.Linear(32, 10))
        lifnet = torch.nn.Sequential(torch.nn.Linear(128, 256), LifRate(), torch.nn.Linear(256, 10))
        for key, model, shape in [("cnn", cnn, (16, 3, 32, 32)),
                                  ("lifnet", lifnet, (64, 16, 128)),
                                  ("custom", GatedResidual(), (128, 128)),
                                  ("attnet", AttentionClassifier(), (16, 32, 64)),
                                  ("tied", SharedProjection(), (16, 16, 32)),
                                  ("grunet", GruClassifier(), (32, 32, 64)),
                                  ("heads", MultiheadClassifier(), (16, 32, 64))]:
            model.to(device).eval()
            x = load(key + "_x", *shape)
            parameters = getattr(model, "xiyi_parameters", model.parameters)
            for i, parameter in enumerate(parameters()):
                parameter.copy_(load(f"{key}_p{i}", *parameter.shape))
            check(key + "_infer", measure(key + "_infer", lambda: model(x)))

            labels = torch.arange(shape[0], device=device) % 10
            train(key + "_sgd", model, x, labels)
            if key == "lifnet" and device == "cuda" and args.cupy:
                for i, parameter in enumerate(model.parameters()):
                    parameter.copy_(load(f"{key}_p{i}", *parameter.shape))
                model[1].cell.backend = "cupy"
                train("lifnet_sgd_cupy", model, x, labels)
                rust["lifnet_sgd_cupy"] = rust["lifnet_sgd"]

        for steps, causal in [(128, False), (512, False), (1024, False), (1024, True)]:
            key = f"sdpa{steps}_" + ("causal" if causal else "full")
            q, k, v = (load(f"{key}_{s}", 1, 4, steps, 64) for s in "qkv")
            check(key, measure(key, lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal)))

    config = dict(v_threshold=1., v_reset=0., surrogate_function=surrogate.Sigmoid(alpha=4.),
                  detach_reset=False, step_mode="m", backend="torch")
    for key in ("if", "lif"):
        cell = (neuron.IFNode(**config) if key == "if" else
                neuron.LIFNode(tau=2., decay_input=True, **config)).to(device)
        x = load("current", 32, 64, 256)
        seed = load("seed", *x.shape)

        def forward():
            cell.reset()
            return cell(x)

        cell.eval()
        with torch.no_grad():
            check(key + "_infer", measure(key + "_infer", forward), exact=True)
            check(key + "_v", cell.v)
        cell.train()
        x.requires_grad_()

        def bptt():
            x.grad = None
            forward().backward(seed)

        measure(key + "_bptt", bptt)
        check(key + "_bptt", x.grad)
        if device == "cuda" and args.cupy:
            cell.reset()
            cell.backend = "cupy"
            name = key + "_bptt_cupy"
            measure(name, bptt)
            check(name, x.grad)
            rust[name] = rust[key + "_bptt"]
    with torch.no_grad():
        for key, left, right in [
            ("gemm_infer", (512, 1024), (1024, 1024)),
            ("bmm_infer", (4, 256, 512), (4, 512, 256)),
        ]:
            a, b = load(key + "_a", *left), load(key + "_b", *right)
            check(key, measure(key, lambda: a @ b))

    for causal in (False, True):
        key = "sdpa1024_" + ("masked" if causal else "train")
        q, k, v, dy = (load(f"{key}_{s}", 1, 4, 1024, 64) for s in ("q", "k", "v", "dy"))
        for tensor in (q, k, v):
            tensor.requires_grad_()

        def attention_train():
            q.grad = k.grad = v.grad = None
            y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
            y.backward(dy)
            return y

        result = measure(key, attention_train)
        check(key, torch.cat((result.detach(), q.grad, k.grad, v.grad)))
    if rust.keys() != reference.keys():
        raise ValueError("benchmark keys differ; rebuild the device_bench example")
    return {"xiyi_ms": rust, "reference_ms": reference, "max_abs": errors}


def performance(rows):
    """Evaluate each reference separately. A tie is not a win."""
    groups = {"PyTorch": [], "SpikingJelly": []}
    for name, row in rows.items():
        if not all(math.isfinite(row[key]) and row[key] > 0 for key in ("xiyi_ms", "reference_ms")):
            raise ValueError(f"invalid latency for {name}")
        groups["SpikingJelly" if name.startswith(("if_", "lif_", "lifnet_")) else "PyTorch"].append(name)
    result = {}
    for framework, names in groups.items():
        wins = sum(rows[n]["xiyi_ms"] < rows[n]["reference_ms"] for n in names)
        slow = [n for n in names if Decimal(str(rows[n]["xiyi_ms"])) * 5 >
                Decimal(str(rows[n]["reference_ms"])) * 6]
        result[framework] = dict(total=len(names), wins=wins, over_limit=slow,
                                 passed=bool(names) and wins * 5 >= len(names) * 4 and not slow)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="release device_bench executable")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=21)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--device", choices=["cpu", "cuda", "both"], default="both")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--enforce", action="store_true",
                        help="exit 2 after saving results if any device/reference pair wins "
                             "under 80%% of this suite or exceeds 1.2x latency on any task")
    parser.add_argument("--cupy", action="store_true",
                        help="also measure the SpikingJelly CuPy CUDA training kernels")
    args = parser.parse_args()
    if min(args.warmup, args.samples, args.rounds, args.threads) < 1 or args.samples % 2 == 0:
        parser.error("use positive counts and an odd sample count")
    if args.device != "cpu" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; select --device cpu for the CPU suite")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    meta = {"threads": args.threads, "warmup": args.warmup, "samples": args.samples,
            "rounds": args.rounds, "torch": torch.__version__,
            "spikingjelly": importlib.metadata.version("spikingjelly"),
            "backend": "torch", "cpu": platform.processor(), "precision": "FP32"}
    if args.device != "cpu":
        meta.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                    xiyi_gpu_backend="Vulkan", reference_gpu_backend="CUDA")
        if args.cupy:
            import cupy
            meta["cupy"] = cupy.__version__
            # SpikingJelly 0.0.0.0.14 uses this legacy alias in its CuPy dtype checks.
            if meta["spikingjelly"] == "0.0.0.0.14" and not hasattr(np, "int"):
                np.int = int
    print(meta, flush=True)
    report = {"config": meta}
    for device in (["cpu", "cuda"] if args.device == "both" else [args.device]):
        runs = []
        for _ in range(args.rounds):
            with tempfile.TemporaryDirectory() as directory:
                runs.append(paired_run(args, device, Path(directory)))
        rows = {}
        label = "gpu" if device == "cuda" else "cpu"
        print(f"{label:5} workload           Xiyi/ms   reference/ms   ref/Xiyi   max_abs")
        for name in runs[0]["xiyi_ms"]:
            x, ref = (statistics.median(r[k][name] for r in runs)
                      for k in ("xiyi_ms", "reference_ms"))
            err = max(r["max_abs"][name] for r in runs)
            rows[name] = dict(xiyi_ms=x, reference_ms=ref, ratio=ref/x, max_abs=err)
            print(f"{label:5} {name:17} {x:9.5f} {ref:13.5f} {ref/x:10.2f} {err:10.3g}")
        stats = performance(rows)
        for framework, group in stats.items():
            print(f"{label} vs {framework}   {group['wins']}/{group['total']} faster   "
                  f"{len(group['over_limit'])} over 1.2x")
        report[label] = dict(summary=rows, runs=runs, performance=stats)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    if args.enforce and not all(group["passed"] for key in ("cpu", "gpu") if key in report
                                for group in report[key]["performance"].values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
