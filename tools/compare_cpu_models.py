"""Compare the release Rust model workloads to local eager PyTorch on CPU.

Run with python tools/compare_cpu_models.py; requires torch and safetensors.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DTYPES = {"f32": torch.float32, "f64": torch.float64}
SUITES = {"mlp": ("mlp",), "cnn": ("cnn",), "dense": ("mlp", "cnn"), "sequence": ("gru",), "attention": ("attention",),
          "all": ("mlp", "cnn", "gru", "attention")}


class GruOutput(nn.GRU):
    def forward(self, x):
        return super().forward(x)[0]


class SelfAttention(nn.MultiheadAttention):
    def forward(self, x):
        return super().forward(x, x, x, need_weights=False)[0]


def named_parameters(name, model, gradients=False):
    if name == "attention":
        attn, head = model
        def source(p):
            return p.grad if gradients else p
        weights = source(attn.in_proj_weight).chunk(3)
        biases = source(attn.in_proj_bias).chunk(3)
        pairs = []
        for i, projection in enumerate(("q_proj", "k_proj", "v_proj")):
            pairs.extend([(f"0.{projection}.weight", weights[i]), (f"0.{projection}.bias", biases[i])])
        return pairs + [("0.out_proj.weight", source(attn.out_proj.weight)),
                        ("0.out_proj.bias", source(attn.out_proj.bias)),
                        ("1.weight", source(head.weight)), ("1.bias", source(head.bias))]
    if gradients:
        return [(k,p.grad) for k,p in named_parameters(name, model)]
    if name != "gru":
        return list(model.named_parameters())
    # XiyiML stores each input/hidden affine's weight immediately before its bias.
    gru, head = model
    return [
        ("0.layers.0.0.input.weight", gru.weight_ih_l0),
        ("0.layers.0.0.input.bias", gru.bias_ih_l0),
        ("0.layers.0.0.hidden.weight", gru.weight_hh_l0),
        ("0.layers.0.0.hidden.bias", gru.bias_hh_l0),
        ("1.weight", head.weight), ("1.bias", head.bias),
    ]


def values(shape, seed, scale, dtype):
    data = []
    for _ in range(math.prod(shape)):
        seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
        data.append(((seed >> 8) / 8388608.0 - 1.0) * scale)
    return torch.tensor(data, dtype=dtype).reshape(shape)


SGD_VARIANTS = ("sgd", "momentum", "nesterov")
OPTIMIZERS = {"sgd": torch.optim.SGD, "momentum": torch.optim.SGD, "nesterov": torch.optim.SGD,
              "adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "adamax": torch.optim.Adamax,
              "radam": torch.optim.RAdam, "nadam": torch.optim.NAdam}

@contextmanager
def optimizer_scalar_dtype(name, dtype):
    # NAdam creates its persistent scalar momentum product using the default dtype.
    # Keep the F64 comparison entirely in F64, including lazy first-step state.
    original = torch.get_default_dtype()
    try:
        if name == "nadam":
            torch.set_default_dtype(dtype)
        yield
    finally:
        if name == "nadam":
            torch.set_default_dtype(original)


def sequence_length(name, override):
    defaults = {"gru": 12, "attention": 16}
    return (override or defaults[name]) if name in defaults else 0


def workload(name, dtype, batch, config):
    steps = sequence_length(name, config.sequence_length)
    if name == "mlp":
        model = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 32))
        xs, ys = (batch, 128), (batch, 32)
    elif name == "cnn":
        model = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                              nn.Flatten(), nn.Linear(512, 16))
        xs, ys = (batch, 1, 16, 16), (batch, 16)
    elif name == "gru":
        model = nn.Sequential(GruOutput(16, 24, batch_first=True), nn.Linear(24, 8))
        xs, ys = (batch, steps, 16), (batch, steps, 8)
    else:
        model = nn.Sequential(SelfAttention(32, 4, batch_first=True), nn.Linear(32, 8))
        xs, ys = (batch, steps, 32), (batch, steps, 8)
    model.to(dtype=dtype)
    with torch.no_grad():
        for i, (_, parameter) in enumerate(named_parameters(name, model)):
            parameter.copy_(values(parameter.shape, 500 + i, 0.0625, dtype))
    kwargs = {"eps": config.optimizer_epsilon} if config.optimizer not in SGD_VARIANTS else {}
    if config.optimizer in ("momentum", "nesterov"):
        kwargs.update(momentum=0.9, weight_decay=0.01, nesterov=config.optimizer == "nesterov")
    return (model, values(xs, 80, 1.0, dtype), values(ys, 81, 1.0, dtype),
            OPTIMIZERS[config.optimizer](model.parameters(), lr=1 / 128, foreach=False, **kwargs))


def verify(path, name, dtype, batch, config):
    model, x, y, optimizer = workload(name, dtype, batch, config)
    model.eval()
    with torch.no_grad():
        expected = {"inference": model(x)}
    model.train()
    objective = nn.functional.mse_loss(model(x), y)
    objective.backward()
    expected["loss"] = objective.detach()
    for key, gradient in named_parameters(name, model, gradients=True):
        expected["grad." + key] = gradient
    optimizer.step()
    expected.update(("updated." + key, p.detach().clone()) for key, p in named_parameters(name, model))
    model.eval()
    with torch.no_grad():
        expected["updated_inference"] = model(x)
    if config.optimizer != "sgd":
        model.train()
        for _ in range(1, 8):
            torch_step((model, x, y, optimizer), True)
        expected.update(("step8." + key, p.detach()) for key, p in named_parameters(name, model))
        model.eval()
        with torch.no_grad():
            expected["step8.inference"] = model(x)
    actual = load_file(path)
    if expected.keys() != actual.keys():
        raise ValueError(f"verification schema mismatch for {path.name}")
    worst = 0.0
    for key, value in expected.items():
        atol, rtol = (2e-6, 3e-5) if dtype == torch.float32 else (2e-12, 2e-11)
        torch.testing.assert_close(actual[key], value, atol=atol, rtol=rtol,
                                   msg=lambda m: f"{path.name}/{key}: {m}")
        worst = max(worst, (actual[key] - value).abs().max().item())
    return {"tensors": len(expected), "max_abs_error": worst, "atol": atol, "rtol": rtol}


def torch_step(task, training):
    model, x, y, optimizer = task
    if training:
        optimizer.zero_grad(set_to_none=True)
        nn.functional.mse_loss(model(x), y).backward()
        optimizer.step()
    else:
        with torch.no_grad():
            model(x)


def measure(name, dtype, training, batch, config):
    def setup():
        task = workload(name, dtype, batch, config)
        task[0].train(training)
        return task

    warm = setup()
    for _ in range(config.warmup):
        torch_step(warm, training)
    del warm
    measured = setup()
    times = []
    for _ in range(config.samples):
        start = time.perf_counter_ns()
        for _ in range(config.iterations):
            torch_step(measured, training)
        times.append((time.perf_counter_ns() - start) / (1e6 * config.iterations))
    return times


def release_binary(native):
    env = os.environ.copy()
    command = ["cargo", "build", "--release", "--example", "cpu_model_bench", "--message-format=json"]
    if native:
        # Use an isolated target so the portable artifact remains available.
        command += ["--target-dir", str(ROOT / "target" / "bench-native")]
        key = "CARGO_ENCODED_RUSTFLAGS" if "CARGO_ENCODED_RUSTFLAGS" in env else "RUSTFLAGS"
        separator = "\x1f" if key == "CARGO_ENCODED_RUSTFLAGS" else " "
        env[key] = separator.join(filter(None, (env.get(key), "-Ctarget-cpu=native")))
    result = subprocess.run(
        command, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True, encoding="utf-8",
    )
    binary = None
    for line in result.stdout.splitlines():
        entry = json.loads(line)
        if entry["reason"] == "compiler-message":
            print(entry["message"]["rendered"])
        if entry["reason"] == "compiler-artifact" and entry["target"]["name"] == "cpu_model_bench":
            binary = entry["executable"]
    result.check_returncode()
    if not binary:
        raise RuntimeError("Cargo did not report a benchmark executable")
    return binary


def measure_rust(exe, args, reference_dir, keys):
    command = [exe, *map(str, (args.threads, args.warmup, args.samples, args.iterations))]
    if reference_dir is not None:
        command.append(reference_dir)
    if args.batch_size is not None:
        command += ["--batch-size", str(args.batch_size)]
    if args.suite != "dense":
        command += ["--suite", args.suite]
    if args.dtype:
        command += ["--dtype", args.dtype]
    if args.mode != "both":
        command += ["--mode", args.mode]
    command += ["--linear-precision", args.linear_precision]
    command += ["--optimizer", args.optimizer]
    if args.optimizer not in SGD_VARIANTS:
        command += ["--optimizer-epsilon", str(args.optimizer_epsilon)]
    if args.sequence_length is not None:
        command += ["--sequence-length", str(args.sequence_length)]
    output = subprocess.check_output(command, text=True, encoding="utf-8", cwd=ROOT)
    rows = [json.loads(line) for line in output.splitlines()]
    results = {(r["model"], r["dtype"], r["mode"]): r for r in rows}
    if len(rows) != len(keys) or results.keys() != set(keys):
        raise ValueError("missing, unexpected or duplicate Rust benchmark case")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--rounds", type=int, default=1,
                        help="repeat both suites with fresh warmups, alternating the engine measured first")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--batch-size", type=int, help="override batch size (defaults: MLP 64, CNN and GRU 8)")
    parser.add_argument("--suite", choices=SUITES, default="dense")
    parser.add_argument("--mode", choices=("infer", "train", "both"), default="both",
                        help="time a single mode while retaining the usual numerical checks")
    parser.add_argument("--sequence-length", type=int, help="override time steps for GRU and attention")
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default="sgd")
    parser.add_argument("--optimizer-epsilon", type=float, default=1e-8,
                        help="epsilon used by both adaptive optimizers")
    parser.add_argument("--dtype", choices=DTYPES, help="restrict to one tensor dtype")
    parser.add_argument("--linear-precision", choices=("f64","f32"), default="f64",
                        help="Rust accumulation policy for F32 Linear; PyTorch uses highest F32 matmul precision")
    build = parser.add_mutually_exclusive_group()
    build.add_argument("--native", action="store_true",
                        help="build Rust for this CPU and use a separate target directory")
    build.add_argument("--binary", type=Path, help="use an existing release cpu_model_bench executable")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "cpu-model-bench.json")
    args = parser.parse_args()
    if not math.isfinite(args.optimizer_epsilon) or args.optimizer_epsilon <= 0:
        parser.error("optimizer epsilon must be positive and finite")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("batch size must be positive")
    if args.sequence_length is not None and (args.sequence_length < 1 or args.suite in ("mlp", "cnn", "dense")):
        parser.error("--sequence-length requires a positive length and a sequence workload")
    if not 1 <= args.threads <= 256 or args.warmup < 0 or min(args.samples, args.iterations, args.rounds) < 1:
        parser.error("threads must be 1..256, warmup nonnegative, rounds, samples and iterations positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    exe = str(args.binary.resolve()) if args.binary else release_binary(args.native)
    report = {
        "platform": platform.platform(), "cpu": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER"),
        "logical_cpus": os.cpu_count(), "torch": torch.__version__,
        "rustc": subprocess.check_output(["rustc", "-V"], cwd=ROOT, text=True).strip(),
        "rustflags_environment": {k: os.environ.get(k) for k in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS")},
        "torch_mkldnn": torch.backends.mkldnn.enabled, "torch_interop_threads": torch.get_num_interop_threads(),
        "configuration": {k: v for k, v in vars(args).items() if k not in ("output", "binary")},
        "binary_sha256": hashlib.sha256(Path(exe).read_bytes()).hexdigest(),
        "verification": {}, "cases": [],
    }
    dtypes = {args.dtype: DTYPES[args.dtype]} if args.dtype else DTYPES
    modes = ("infer", "train") if args.mode == "both" else (args.mode,)
    keys = [(name, dtype, mode) for dtype in dtypes for name in SUITES[args.suite] for mode in modes]
    batch_sizes = {name: args.batch_size or (64 if name == "mlp" else 8) for name in SUITES[args.suite]}
    cases = {}
    report["aggregation"] = "median_of_round_medians"
    with tempfile.TemporaryDirectory() as folder:
        for i in range(args.rounds):
            order = ["rust", "torch"] if i % 2 == 0 else ["torch", "rust"]
            for engine in order:
                if engine == "rust":
                    rust = measure_rust(exe, args, folder if i == 0 else None, keys)
                else:
                    torch_times = {}
                    for name, dtype, mode in keys:
                        with optimizer_scalar_dtype(args.optimizer, DTYPES[dtype]):
                            torch_times[name, dtype, mode] = measure(
                                name, DTYPES[dtype], mode == "train", batch_sizes[name], args)
            for key in keys:
                name, dtype, mode = key
                row = rust[key]
                rust_ms = row.pop("sample_ms")
                torch_ms = torch_times[key]
                if (row["threads"] != args.threads or row["batch"] != batch_sizes[name]
                        or row["sequence_length"] != sequence_length(name, args.sequence_length)
                        or row["optimizer"] != args.optimizer
                        or (args.optimizer not in SGD_VARIANTS and row["optimizer_epsilon"] != args.optimizer_epsilon)
                        or row["linear_precision"] != args.linear_precision):
                    raise ValueError("Rust and PyTorch workload settings differ")
                if (len(rust_ms) != args.samples or len(torch_ms) != args.samples
                        or not all(math.isfinite(t) and t > 0 for t in rust_ms + torch_ms)):
                    raise ValueError("invalid timing samples")
                if i == 0:
                    cases[key] = dict(row, rounds=[], rust_ms=[], torch_ms=[])
                case = cases[key]
                if any(case[k] != v for k, v in row.items()):
                    raise ValueError("Rust benchmark identity changed between rounds")
                rm, tm = statistics.median(rust_ms), statistics.median(torch_ms)
                case["rounds"].append({"round": i + 1, "order": order, "rust_ms": rust_ms,
                                       "torch_ms": torch_ms, "rust_median_ms": rm, "torch_median_ms": tm})
                case["rust_ms"].extend(rust_ms)
                case["torch_ms"].extend(torch_ms)
            if i == 0:
                for name, batch in batch_sizes.items():
                    for dtype, value in dtypes.items():
                        key = f"{name}-{dtype}"
                        with optimizer_scalar_dtype(args.optimizer, value):
                            report["verification"][key] = verify(
                                Path(folder) / (key + ".safetensors"), name, value, batch, args)
    for (name, dtype, mode), case in cases.items():
        rm = statistics.median(r["rust_median_ms"] for r in case["rounds"])
        tm = statistics.median(r["torch_median_ms"] for r in case["rounds"])
        case.update(rust_median_ms=rm, torch_median_ms=tm, rust_over_torch=rm / tm)
        report["cases"].append(case)
        print(f"{name:3} {mode:5} {dtype}  Rust {rm:8.3f} ms  PyTorch {tm:8.3f} ms  {rm / tm:6.2f}x")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
