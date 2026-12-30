"""Exercise both directions of graph exchange and reject malformed programs."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F
from xiyi_graph import export_graph, load_graph


class Triangles(nn.Module):
    def forward(self, x):
        y = F.pad(x, (1, 2, 0, 1), mode="constant", value=-0.25)
        return torch.triu(y, diagonal=1) + y.tril()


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


class FunctionalClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 4, 3, padding=(2, 1), dilation=(2, 1), groups=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(4, 3)
        self.register_buffer("skip", torch.eye(3))

    def forward(self, x):
        x = F.conv2d(x, self.conv.weight, self.conv.bias, padding=(2, 1), dilation=(2, 1), groups=2)
        x = F.max_pool2d(F.relu(x), 2)
        x = F.avg_pool2d(x, 3, stride=2, padding=1, count_include_pad=False)
        features = self.dropout(self.pool(x)).flatten(1)
        other = F.dropout(F.adaptive_avg_pool2d(x, (1, 1)), training=self.training).flatten(1)
        branch = F.linear(input=other, weight=self.head.weight, bias=self.head.bias)
        return self.head(features) + F.linear(branch, self.skip)


class DynamicWeight(nn.Module):
    def forward(self, x, weight):
        return F.linear(x, weight)


class ExportedOps(nn.Module):
    def forward(self, x, y):
        data = torch.cat((x, y), dim=-1)
        u = torch.sigmoid(F.gelu(data)) + torch.tanh(F.silu(data))
        return u.softmax(-1), u.mean(dim=-1), u.sum(dim=1, keepdim=True)


def reject_unsupported_programs(path):
    class BufferMutation(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(1))

        def forward(self, x):
            self.count.add_(1.)
            return x.relu()

    class DictionaryOutput(nn.Module):
        def forward(self, x):
            return {"result": x.relu()}

    sample = torch.ones(3, 3)
    export = torch.export.export
    mutation = export(BufferMutation(), (sample,))
    cases = (
        mutation, mutation.run_decompositions(),
        export(nn.ReLU(inplace=True), (sample.clone(),)),
        export(nn.ReLU(), (sample,), dynamic_shapes=({0: torch.export.Dim("batch", min=2, max=8)},)),
        export(nn.ReLU(), (), {"input": sample}),
        export(DictionaryOutput(), (sample,)),
        export(nn.GELU(approximate="tanh"), (sample,)),
        export(nn.Dropout().train(), (sample,)),
        export(nn.MaxPool2d(2, ceil_mode=True), (torch.ones(1, 2, 5, 5),)),
        export(DynamicWeight(), (sample, torch.eye(3))),
    )
    previous = path.read_bytes()
    for program in cases:
        try:
            export_graph(program, path)
        except ValueError:
            assert path.read_bytes() == previous
        else:
            raise AssertionError(f"unexpected ExportedProgram conversion: {program.graph}")
    return len(cases)


def check_fx(path):
    net = FunctionalClassifier().eval()
    for dtype in (torch.float64, torch.float32):
        net.to(dtype)
        traced = torch.fx.symbolic_trace(net)
        export_graph(traced if dtype == torch.float32 else net, path)
        loaded = load_graph(path)
        # One copy of the head is shared between nn.Linear and F.linear.
        assert len(list(loaded.buffers())) == 5
        for shape in [(1, 2, 8, 8), (3, 2, 11, 14), (7, 2, 12, 9)]:
            x = torch.randn(shape, dtype=dtype)
            torch.testing.assert_close(loaded(x), net(x))
    return net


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
    for bad in ("pad 0 constant 0 1", "pad 0 constant 0 -4097 3", "pad 0 reflect 1 1 1",
                "pad 0 unsupported 0 1 1", "pad 0 constant 0 4096 4096 500 0", "triu 0 2147483648",
                "tril 0 0 1", "resize 0 nearest 1 4 4", "resize 0 bilinear 0 2", "resize 0 linear 0 0",
                "resize 0 trilinear 0 500 500 500"):
        yield bad, {}
    norm = {"n.weight": torch.ones(2, 3)}
    yield "layer_norm 0 n 1 1e-5", {**norm, "n.bias": torch.zeros(6)}
    yield "layer_norm 0 n 0 1e-80", norm
    yield "group_norm 0 n 1 1e-5", {**norm, "n.bias": torch.zeros(2, 3)}
    yield "group_norm 0 n 3 1e-5", {"n.weight": torch.ones(4), "n.bias": torch.zeros(4)}
    yield "rms_norm 0 n 1 1e-5", norm
    yield "rms_norm 0 n 0 1e-5", {"n.weight": torch.ones(())}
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

        path = Path(temp) / "fx.safetensors"
        net = check_fx(path)
        subprocess.run([exe, "validate", path], check=True)
        for batch in (1, 3, 7):
            x = torch.arange(128 * batch).reshape(batch, 2, 8, 8).float()
            x = (x % 47) / 16 - 1
            expected = net(x)
            compare("torch_fx_cpu", expected, rust("predict-cnn", batch))
            if args.gpu_binary:
                data = Path(temp) / f"fx_{batch}.safetensors"
                save_file({"0": x}, str(data))
                gpu_cases.append((path, data, "torch_fx_gpu", expected))

        # torch.export guards are not serialized. Exercise each archive only
        # with the exact shape and dtype used for its original capture.
        x = torch.arange(9).reshape(3, 3).float()
        dense = (x / 4 - 1, 1 - x / 8)
        images = ((torch.arange(384).reshape(3, 2, 8, 8).float() % 47) / 16 - 1,)
        for net in (Triangles(), nn.Sequential(nn.ReflectionPad2d(1), nn.ReplicationPad2d(2),
                                                nn.CircularPad2d(1), nn.ZeroPad2d(1))):
            path = Path(temp) / "fx_pad.safetensors"
            export_graph(net.eval(), path)
            torch.testing.assert_close(load_graph(path)(*images), net(*images))
        for kind, net, inputs in (("dense", Branches(), dense), ("ops", ExportedOps(), dense),
                                  ("triangles", Triangles(), images),
                                  ("resize", nn.Upsample((16, 16), mode="bilinear", align_corners=False), images),
                                  ("norm", nn.Sequential(nn.GroupNorm(1, 2), nn.LayerNorm([8, 8], bias=False), nn.RMSNorm(8)), images),
                                  ("cnn", classifier(), images), ("functional", FunctionalClassifier(), images)):
            path = Path(temp) / f"ep_{kind}.safetensors"
            program = torch.export.export(net.eval(), inputs)
            expected = program.module()(*inputs)
            export_graph(program, path)
            loaded = load_graph(path)
            torch.testing.assert_close(loaded(*inputs), expected)
            if kind == "dense":
                assert len(list(loaded.buffers())) == 3
            action = "predict-cnn" if len(inputs) == 1 else "predict"
            compare(f"torch_export_{kind}_cpu", expected, rust(action, 3))
            if args.gpu_binary:
                data = Path(temp) / f"ep_{kind}_inputs.safetensors"
                save_file({str(i): x for i, x in enumerate(inputs)}, str(data))
                gpu_cases.append((path, data, f"torch_export_{kind}_gpu", expected))
        if gpu_cases:
            pairs = [p for model, data, _, _ in gpu_cases for p in (model, data)]
            output = subprocess.check_output([args.gpu_binary.resolve(), *pairs], text=True)
            for (_, _, key, expected), line in zip(gpu_cases, output.splitlines(), strict=True):
                compare(key, expected, json.loads(line))

        path = Path(temp) / "ep_double.safetensors"
        inputs = tuple(x.double() for x in dense)
        program = torch.export.export(Branches().double().eval(), inputs)
        export_graph(program, path)
        torch.testing.assert_close(load_graph(path)(*inputs), program.module()(*inputs))
        subprocess.run([exe, "validate", path], check=True)
        unsupported_programs = reject_unsupported_programs(path)
        for unsupported in (nn.BatchNorm2d(2), nn.BatchNorm2d(2, track_running_stats=False).eval(),
                            nn.Conv2d(1, 2, 3, padding_mode="reflect"), nn.MaxPool2d(2, ceil_mode=True),
                            nn.AvgPool2d(2, divisor_override=3), nn.Dropout(), nn.AdaptiveAvgPool2d(2),
                            DynamicWeight(), FunctionalClassifier().train()):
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
    print(json.dumps({"max_abs": errors, "batches": [1, 3, 7], "invalid_rejected": len(invalid),
                      "exported_programs_rejected": unsupported_programs}))


if __name__ == "__main__":
    main()
