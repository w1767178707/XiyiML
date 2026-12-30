"""Compare XiyiML (CPU/Vulkan), SpikingJelly 2.1.0 and optional PyTorch eager.

Build snn_compare in release mode. Input and upstream gradients are exact
binary fractions. The reference keeps device tensors resident too.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
from importlib.metadata import version
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from spikingjelly.activation_based import functional, layer as sj_layer, neuron, surrogate as sg
from spikingjelly.activation_based.functional.neuron import neuron_implementation


class TorchSpike(torch.autograd.Function):
    """Hard threshold with a sigmoid(alpha=4) derivative for the eager baseline."""
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        s = (4*x).sigmoid()
        return grad * (4*s*(1-s))


class TorchCell(torch.nn.Module):
    """Time-major PyTorch baseline with explicit recurrent state and no SJ calls."""
    def __init__(self, kind, trace=False):
        super().__init__()
        self.kind = kind
        self.trace = trace
        if kind == "plif":
            self.w = torch.nn.Parameter(torch.zeros(()))
        self.reset()

    def reset(self):
        self.v, self.v_seq = 0., None

    def forward(self, x):
        spikes, states = [], []
        rate = self.w.sigmoid() if self.kind == "plif" else .5
        v = self.v
        for current in x.unbind():
            if self.kind.startswith("if"):
                h = v + current
            elif self.kind == "lif_soft":
                h = v * .5 + current
            else:
                h = v + (current-v)*rate
            y = TorchSpike.apply(h-1)
            if self.kind == "lif_soft":
                v = h - y.detach()
            elif self.kind == "if_soft":
                v = h - y
            else:
                v = h*(1-y)
            spikes.append(y)
            if self.trace:
                states.append(v)
        self.v = v
        if self.trace:
            self.v_seq = torch.stack(states)
        return torch.stack(spikes)


def surrogate(index):
    if index == 5:
        from spikingjelly.activation_based.model.spike_dhs import DSpike
        return DSpike(alpha=2.)
    return [
        sg.DeterministicPass(), sg.SuperSpike(2.5), sg.Rect(2.), sg.Sigmoid(4.),
        sg.ATan(3.), None, sg.PiecewiseQuadratic(2.), sg.PiecewiseExp(3.5),
        sg.SoftSign(4.), sg.NonzeroSignLogAbs(2.5), sg.Erf(4.),
        sg.PiecewiseLeakyReLU(0.5, -0.125), sg.SquarewaveFourierSeries(4, 4.),
        sg.S2NN(3., 0.75), sg.QPseudoSpike(2.5), sg.LeakyKReLU(-0.25, 0.125),
        sg.FakeNumericalGradient(10.), sg.LogTailedReLU(0.125),
    ][index]


def make_cell(kind, plain, trace=False):
    if plain:
        if kind.startswith("surr"):
            raise ValueError("the eager baseline only implements sigmoid surrogate gradients")
        return TorchCell(kind, trace)
    primitive = surrogate(int(kind[4:])) if kind.startswith("surr") else sg.Sigmoid(4.)
    kw = dict(v_threshold=1., v_reset=None if kind.endswith("soft") else 0.,
              surrogate_function=primitive, detach_reset=kind == "lif_soft", step_mode="m", store_v_seq=trace)
    if kind.startswith("lif"):
        return neuron.LIFNode(tau=2., decay_input=kind == "lif", **kw)
    if kind == "plif":
        return neuron.ParametricLIFNode(init_tau=2., **kw)
    return neuron.IFNode(**kw)


def make_case(name, device, plain=False):
    training = name.endswith("_bptt")
    dtype = {"f16": torch.float16, "f64": torch.float64}.get(name.rsplit("_", 2)[1], torch.float32)
    layer = torch.nn if plain else sj_layer

    def tensor(values, grad=False):
        return torch.as_tensor(values, dtype=dtype, device=device).requires_grad_(grad)

    if name.startswith(("sgd_", "network_")):
        _, kind, dims, _, _ = name.split("_")
        t, b, w, h, o = map(int, dims.split("x"))
        i = np.arange(t*b*w)
        x = tensor((((i*7 + i//13*31 + 5) % 43)/32).reshape(t, b, w))
        y = tensor((((np.arange(t*b*o)*11 + 1) % 13)/16 - .375).reshape(t, b, o))
        first, last = layer.Linear(w, h, bias=False), layer.Linear(h, o, bias=False)
        m = make_cell(kind, plain)
        model = torch.nn.Sequential(first, m, last).to(device)
        with torch.no_grad():
            i, j = np.arange(h*w), np.arange(o*h)
            first.weight.copy_(tensor((((i*31 + i//7*11) % 29)/64 - .21875 + 1.5/w).reshape(h, w)))
            last.weight.copy_(tensor((((j*13 + j//23*3) % 17)/128 - .0625).reshape(o, h)))
        if not training:
            model.eval()

            def forward():
                m.reset()
                return dict(out=model(x))
            return forward
        optimizer = torch.optim.SGD(model.parameters(), lr=1/128)
        parameters = {f"param{i}": p for i, p in enumerate(model.parameters())}

        def train():
            optimizer.zero_grad(set_to_none=True)
            m.reset()
            loss = torch.nn.functional.mse_loss(model(x), y)
            loss.backward()
            optimizer.step()
            return dict(loss=loss, **parameters)
        return train

    if name.startswith("temporal_"):
        x = tensor((((np.arange(16*32*128)*17+3) % 71)/16-2).reshape(16, 32, 128), True)
        yi = (np.arange(128)[None, :] - np.arange(32)[:, None]) % 128
        target = tensor((yi == 0)*0.75 + (yi == 1)*0.25, True)

        def loss():
            x.grad = target.grad = None
            val = (torch.nn.functional.cross_entropy(x.flatten(0, 1), target.repeat(len(x), 1))
                   if plain else functional.temporal_efficient_training_cross_entropy(x, target))
            val.backward()
            return dict(y=val, dx=x.grad, dt=target.grad)
        return loss

    if name.startswith("chunks_"):
        m = make_cell("lif", plain).to(device, dtype=dtype)
        i = np.arange(4*16*256)
        inputs = [tensor((((i*13+1) % 93)/32-.5).reshape(16, 4, 256), True) for _ in range(4)]
        seed = tensor(((i % 8)/8).reshape(16, 4, 256))

        def stream():
            m.reset()
            outputs = []
            for x in inputs:
                x.grad = None
                outputs.append(m(x.transpose(0, 1)).transpose(0, 1))
            torch.autograd.backward(outputs, [seed]*4)
            return dict(y=outputs, dx=[x.grad for x in inputs])
        return stream

    if name.startswith(("conv_", "linear_")):
        kind, gap, _, _ = name.split("_")
        if kind == "conv":
            model, shape, out = layer.Conv2d(8, 16, 3, bias=False), (8, 8, 16, 16), (8, 16, 14, 14)
        else:
            model, shape, out = layer.Linear(512, 128, bias=False), (64, 512), (64, 128)
        model.to(device).train(training)
        weight = (np.arange(model.weight.numel()) % 17)/128-.0625
        with torch.no_grad():
            model.weight.copy_(tensor(weight.reshape(model.weight.shape)))
        i = np.arange(np.prod(shape))
        x = tensor((((i*23 + i//17*41 + 13) % 1024) < (1024//int(gap))).reshape(shape), training)
        seed = tensor(((np.arange(np.prod(out)) % 7)/32-.09375).reshape(out))

        def project():
            if not training:
                return dict(y=model(x))
            x.grad = model.weight.grad = None
            y = model(x)
            y.backward(seed)
            return dict(y=y, dx=x.grad, dw=model.weight.grad)
        return project

    trace = name.startswith("trace_")
    kind, dims, _, _ = name.removeprefix("trace_").rsplit("_", 3)
    size = tuple(map(int, dims.split("x")))
    i = np.arange(np.prod(size))
    x = tensor((((i*37+i//19*17+11) % 177)/64-.5).reshape(size), training)
    seed = tensor((((i*13+7) % 23)/32-.34375).reshape(size))
    m = make_cell(kind, plain, trace).to(device, dtype=dtype).train(training)

    if trace:
        init = tensor(((np.arange(np.prod(size[1:])) % 11)/16-.25).reshape(size[1:]), True)
        dv = tensor((((i*3+7) % 19)/32-.25).reshape(size))

        def trajectory():
            m.reset()
            m.v = init
            init.grad = x.grad = None
            if kind == "plif":
                m.w.grad = None
            y = m(x)
            torch.autograd.backward([y, m.v_seq], [seed, dv])
            result = dict(y=y, v=m.v_seq, dx=x.grad, di=init.grad)
            if kind == "plif":
                result["dw"] = m.w.grad
            return result
        return trajectory

    def simulate():
        m.reset()
        if training:
            x.grad = None
            if kind == "plif":
                m.w.grad = None
        y = m(x)
        result = dict(y=y, v=m.v)
        if training:
            y.backward(seed)
            result["dx"] = x.grad
            if kind == "plif":
                result["dw"] = m.w.grad
        return result
    return simulate


def benchmark(name, device, samples, plain=False):
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    run = make_case(name, device, plain)
    times = []
    with torch.set_grad_enabled(name.endswith("_bptt")):
        sync()
        for i in range(samples+3):
            t0 = time.perf_counter_ns()
            result = run()
            sync()
            delta = time.perf_counter_ns()-t0
            if i >= 3:
                times.append(delta)
    data = {}
    for role, values in result.items():
        if isinstance(values, list):
            values = torch.stack(values)
        dtype = torch.float64 if "_f64_" in name else torch.float32
        data[role] = values.detach().to(dtype).cpu().numpy().reshape(-1)
    return times, data


def compare(name, paths, expected):
    roles = {path.name.split(".")[-2] for path in paths.glob(f"{name}.*.bin")}
    if roles != set(expected):
        raise ValueError(f"output fields differ: {roles} vs {set(expected)}")
    results = {}
    ok = True
    for role, ref in expected.items():
        actual = np.fromfile(paths / f"{name}.{role}.bin", dtype="<f8" if "_f64_" in name else "<f4")
        if actual.size != ref.size:
            raise ValueError(f"{role} size mismatch")
        delta = np.abs(ref-actual)
        exact = role == "y" and not name.startswith(("temporal", "linear", "conv"))
        tol = 0 if exact else (0.01 if "_f16_" in name else 2e-10 if "_f64_" in name else 2e-4)
        finite = np.isfinite(ref) & np.isfinite(actual)
        bad = int(np.count_nonzero(~finite | (delta > tol*(1+np.abs(ref)))))
        results[role] = dict(max_abs=float(delta.max()), failed=bad, size=int(ref.size))
        if ref.size == 1:
            results[role].update(xiyi=float(actual[0]), expected=float(ref[0]))
        ok &= not bad
    return ok, results


def observe_backend(name, device):
    """Confirm the actual operator outside the timed region, including fallbacks."""
    if device.type == "cpu" or name.startswith(("temporal_", "linear_", "conv_")):
        return []
    with torch.set_grad_enabled(name.endswith("_bptt")):
        run = make_case(name, device)
        with torch.autograd.profiler.profile() as trace:
            run()
        torch.cuda.synchronize(device)
    return sorted({op.key for op in trace.key_averages()
                   if op.key.startswith("sj_") and "::native_" in op.key})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "gpu"], required=True)
    parser.add_argument("--samples", type=int, default=11)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--f64", action="store_true", help="also test double-precision cells and voltage traces")
    parser.add_argument("--torch-rounding", action="store_true",
                        help="use frame-wise eager FP16 rounding for Vulkan PLIF")
    parser.add_argument("--torch-baseline", action="store_true",
                        help="also compare to PyTorch eager, excluding SJ-specific surrogate functions")
    parser.add_argument("--trace-backend", action="store_true",
                        help="inspect actual SpikingJelly CUDA dispatch after all timings")
    parser.add_argument("--reference-first", type=Path, metavar="PREVIOUS_CSV",
                        help="time the reference first using the names of a prior run on this device")
    args = parser.parse_args()
    if args.torch_rounding and args.device != "gpu":
        parser.error("--torch-rounding requires --device gpu")
    if min(args.samples, args.threads) <= 0:
        parser.error("samples and threads must be positive")
    device = torch.device("cuda" if args.device == "gpu" else "cpu")
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(exist_ok=True, parents=True)
    meta = dict(spikingjelly=version("spikingjelly"), torch=torch.__version__,
                python=platform.python_version(), numpy=np.__version__, system=platform.platform(),
                binary_sha256=hashlib.sha256(args.exe.read_bytes()).hexdigest(),
                device=str(device), threads=args.threads, samples=args.samples,
                gpu=torch.cuda.get_device_name() if device.type == "cuda" else None)
    meta["selected"] = {kind: neuron_implementation(kind, device) for kind in ("if", "lif", "plif")}
    meta.update(f64=args.f64, torch_baseline=args.torch_baseline, torch_rounding=args.torch_rounding)
    meta["first"] = "spikingjelly" if args.reference_first else "xiyiml"
    print(meta, flush=True)
    rows, details, reused = [], {}, {}
    def reference(name, plain):
        key = (name.replace("_compact_", "_packed_").replace("_event_", "_packed_"), plain)
        if key not in reused:
            try:
                reused[key] = benchmark(key[0], device, args.samples, plain)
            except (ImportError, AttributeError, ValueError, RuntimeError, NotImplementedError, TypeError) as error:
                reused[key] = str(error).splitlines()[0][:260]
        return reused[key]

    def variants(name):
        return [False, True] if args.torch_baseline and not name.startswith("surr") else [False]

    if args.reference_first:
        with args.reference_first.open(encoding="utf8", newline="") as previous:
            names = [row["name"] for row in csv.DictReader(previous)]
        for name in names:
            for plain in variants(name):
                reference(name, plain)
    with tempfile.TemporaryDirectory() as scratch:
        env = os.environ.copy()
        if device.type == "cuda":
            env["XIYI_COMPARE_GPU"] = meta["gpu"]
        cmd = [str(args.exe), args.device, scratch, str(args.samples), str(args.threads)]
        if args.f64:
            cmd.append("f64")
        if args.torch_rounding:
            cmd.append("torch-rounding")
        process = subprocess.run(cmd, text=True, capture_output=True, env=env)
        if process.returncode:
            raise RuntimeError(process.stderr + process.stdout[-250:])
        if device.type == "cuda":
            meta["vulkan"] = Path(scratch, "adapter.txt").read_text(encoding="utf8")
        if args.reference_first and names != [line.split(",")[0] for line in process.stdout.splitlines()]:
            raise ValueError("reference manifest differs from cases on the current device")
        for line in process.stdout.splitlines():
            name, *times = line.split(",")
            times = list(map(int, times))
            assert len(times) == args.samples
            row = dict(name=name, xiyi_us=statistics.median(times)/1000,
                       jelly_us="", speedup="", status="unavailable", max_abs="", reason="")
            if args.torch_baseline:
                row.update(torch_us="", torch_speedup="", torch_status="skipped", torch_max_abs="", torch_reason="")
            info = dict(xiyi_ns=times)
            for plain in variants(name):
                prefix, refname = ("torch_", "torch") if plain else ("", "jelly")
                ref = reference(name, plain)
                row[prefix+"status"] = "unavailable"
                if isinstance(ref, str):
                    row[prefix+"reason"] = ref
                    continue
                ref_times, values = ref
                try:
                    ok, errors = compare(name, Path(scratch), values)
                except ValueError as error:
                    row[prefix+"reason"] = str(error)
                    continue
                info[refname+"_ns"] = ref_times
                info[prefix+"errors"] = errors
                row[refname+"_us"] = statistics.median(ref_times)/1000
                row[prefix+"speedup"] = statistics.median(ref_times)/statistics.median(times)
                row[prefix+"status"] = "pass" if ok else "mismatch"
                row[prefix+"max_abs"] = max(v["max_abs"] for v in errors.values())
            if row["status"] != "pass" or row.get("torch_status", "skipped") not in ("pass", "skipped"):
                print(row, flush=True)
            rows.append(row)
            details[name] = info
    for row in rows:
        name = row["name"]
        row["reference"] = "torch_cpu" if args.device == "cpu" else "cuda_untraced"
        if args.trace_backend and args.device == "gpu" and row["status"] != "unavailable":
            ops = observe_backend(name, device)
            details[name]["native_ops"] = ops
            row["reference"] = "sj_cuda" if ops else "torch_cuda"
    with (args.out / f"{args.device}.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    (args.out / f"{args.device}.json").write_text(
        json.dumps(dict(metadata=meta, measurements=details), indent=2, default=str), encoding="utf8")
    print(len(rows), "cases,", sum(row["status"] == "pass" for row in rows), "passed")
    torch_rows = [row for row in rows if row.get("torch_status", "skipped") != "skipped"]
    if torch_rows:
        print(len(torch_rows), "eager cases,", sum(row["torch_status"] == "pass" for row in torch_rows), "passed")
    if (any(row["status"] != "pass" for row in rows)
            or any(row["torch_status"] != "pass" for row in torch_rows)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
