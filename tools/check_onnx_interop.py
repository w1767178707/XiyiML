"""Round-trip standard ONNX graphs, run ORT and optionally validate Rust archives."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
import onnxruntime as ort
import torch
from safetensors.torch import save_file
from torch import nn
from check_graph_interop import Branches, FunctionalClassifier, classifier
from xiyi_graph import export_graph, load_graph
from xiyi_onnx import OnnxProgram, export_onnx, import_onnx


def run_ort(path, *args):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    values = {i.name: np.asarray(t) for i, t in zip(session.get_inputs(), args, strict=True)}
    out = tuple(torch.from_numpy(v) for v in session.run(None, values))
    return out[0] if len(out) == 1 else out


def model(nodes, inputs, outputs, weights=()):
    return h.make_model(h.make_graph(nodes, "test", inputs, outputs, weights),
                        ir_version=9, opset_imports=[h.make_opsetid("", 20)])


def switch(path, fixed=None):
    def tensor(name):
        return h.make_tensor_value_info(name, T.FLOAT, ["N", 3])

    def branch(op):
        value = "out" + op
        return h.make_graph([h.make_node(op, ["x"], [value])], op, [], [tensor(value)])

    node = h.make_node("If", ["choose"], ["y"], then_branch=branch("Relu"), else_branch=branch("Tanh"))
    inputs, init = [tensor("x")], []
    if fixed is None:
        inputs.append(h.make_tensor_value_info("choose", T.BOOL, []))
    else:
        init.append(nh.from_array(np.array(fixed), "choose"))
    onnx.save(model([node], inputs, [tensor("y")], init), path)


def reject(func, *args):
    try:
        func(*args)
    except (ValueError, onnx.checker.ValidationError, onnx.shape_inference.InferenceError):
        return
    raise AssertionError(f"unexpected success for {func}")


class Ops(nn.Module):
    def forward(self, x):
        y = torch.cat((x, x), 1)
        return y.sum(0), (x * 0.4 - 0.3).mean(1, keepdim=True), x.flatten()


class Conditional(nn.Module):
    def forward(self, x, y, pred):
        return torch.cond(pred, lambda a, b: (a + b).relu(), lambda a, b: (a - b).tanh(), (x, y))


def check_prediction(actual, target):
    refs = target if isinstance(target, tuple) else (target,)
    shapes, rows = json.loads(actual)
    maximum = 0.0
    for ref, shape, row in zip(refs, shapes, rows, strict=True):
        got = torch.tensor(row).reshape(shape)
        torch.testing.assert_close(got, ref, atol=1e-6, rtol=2e-5)
        maximum = max(maximum, (got-ref).abs().max().item())
    return maximum


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, help="built Rust graph_exchange example")
    parser.add_argument("--gpu-binary", type=Path, help="built Rust graph_exchange_gpu example")
    parser.add_argument("--torch-export", action="store_true", help="also run torch.onnx.export with onnxscript")
    options = parser.parse_args()
    exe = options.binary
    torch.manual_seed(71)
    torch.set_num_threads(1)
    counts = {"roundtrips": 0, "executions": 0, "rust_archives": 0, "rust_forward": 0, "gpu_forward": 0}
    errors = {}

    def validate(path):
        if exe:
            subprocess.run([exe, "validate", path], check=True)
            counts["rust_archives"] += 1

    with tempfile.TemporaryDirectory() as temp:
        a, path, b = (Path(temp) / name for name in ["source.safetensors", "net.onnx", "converted.safetensors"])
        for net, shapes, dt in [
            (Branches(), [("N", 3), ("N", 3)], torch.float32),
            (classifier(), [("N", 2, 8, 8)], torch.float32),
            (FunctionalClassifier(), [("N", 2, 8, 8)], torch.float32),
            (Ops(), [("N", 3)], torch.float64),
            (nn.Sequential(nn.Linear(3, 4), nn.SiLU(), nn.Linear(4, 2)), [("N", 5, 3)], torch.float64),
            (nn.Sequential(nn.GELU(), nn.Tanh(), nn.Sigmoid()), [("N", 3)], torch.float32),
            (nn.Sequential(nn.LayerNorm((2, 3)), nn.RMSNorm(3, eps=1e-5)), [("N", 2, 3)], torch.float32),
            (nn.Sequential(nn.GroupNorm(1, 2)), [("N", 2, 3)], torch.float32),
            (nn.Sequential(nn.Upsample((7, 4), mode="bilinear", align_corners=False)), [("N", 2, 5, 8)], torch.float32),
        ]:
            net.eval().to(dt)
            export_graph(net, a)
            export_onnx(a, path, shapes, dtype=dt)
            import_onnx(path, b)
            validate(b)
            loaded = load_graph(b)
            counts["roundtrips"] += 1
            for batch in [1, 3, 7]:
                inputs = tuple(torch.randn(batch, *s[1:], dtype=dt) for s in shapes)
                expected = net(*inputs)
                torch.testing.assert_close(loaded(*inputs), expected)
                torch.testing.assert_close(run_ort(path, *inputs), expected)
                torch.testing.assert_close(OnnxProgram(path)(*inputs), expected)
                counts["executions"] += 3
        switch(path)
        program = OnnxProgram(path)
        for batch, flag in [(1, True), (3, True), (2, False), (6, True)]:
            x = torch.randn(batch, 3)
            import_onnx(path, b, conditions={"choose": flag})
            validate(b)
            target = run_ort(path, x, flag)
            torch.testing.assert_close(program(x, flag), target)
            torch.testing.assert_close(load_graph(b)(x), target)
            counts["executions"] += 2
        reject(program, x, 1)
        reject(program, x[:, :2], True)
        reject(import_onnx, path, b)
        switch(path, False)
        import_onnx(path, b)
        torch.testing.assert_close(load_graph(b)(x), x.tanh())

        if options.torch_export:
            x = torch.arange(9).reshape(3, 3).float()
            dense = (x / 4 - 1, 1 - x / 8)
            images = ((torch.arange(384).reshape(3, 2, 8, 8).float() % 47) / 16 - 1,)
            gpu_cases = []
            for net, inputs in [(Branches(), dense), (classifier(), images),
                                (nn.LayerNorm([8, 8]), images), (FunctionalClassifier(), images), (Conditional(), (*dense, torch.tensor(True)))]:
                net.eval()
                torch.onnx.export(net, inputs, path, dynamo=True, opset_version=20,
                                  external_data=False, verbose=False)
                program = OnnxProgram(path)
                for flag in ([True, False] if isinstance(net, Conditional) else [None]):
                    select = {"pred": flag} if flag is not None else {}
                    data = inputs[:-1] if select else inputs
                    args = data + (flag,) if select else data
                    target = net(*data, torch.tensor(flag)) if select else net(*data)
                    dest = Path(temp) / f"{len(gpu_cases)}.safetensors"
                    import_onnx(path, dest, conditions=select)
                    torch.testing.assert_close(run_ort(path, *args), target)
                    torch.testing.assert_close(program(*args), target)
                    torch.testing.assert_close(load_graph(dest)(*data), target)
                    counts["executions"] += 3
                    validate(dest)
                    label = type(net).__name__ if not select else f"cond_{flag}"
                    if exe:
                        command = "predict-cnn" if inputs is images else "predict"
                        output = subprocess.check_output([exe, command, dest, "3"])
                        errors["cpu_" + label] = check_prediction(output, target)
                        counts["rust_forward"] += 1
                    if options.gpu_binary:
                        tensors = dest.with_suffix(".inputs")
                        save_file({str(i): value for i, value in enumerate(data)}, str(tensors))
                        gpu_cases.append((dest, tensors, target, label))
            if gpu_cases:
                pairs = [item for model_file, data_file, *_ in gpu_cases for item in (model_file, data_file)]
                result = subprocess.check_output([options.gpu_binary, *pairs], text=True)
                for (_, _, target, label), actual in zip(gpu_cases, result.splitlines(), strict=True):
                    errors["gpu_" + label] = check_prediction(actual, target)
                    counts["gpu_forward"] += 1

        tx = h.make_tensor_value_info("x", T.FLOAT, ["N", 3])
        ty = h.make_tensor_value_info("y", T.FLOAT, ["N", 3])
        # Hardmax selects the first maximum, including ties on negative rows.
        values = torch.tensor([[3., 3., 1.], [-5., -5., -5.], [-2., 0., 3.], [-1., 4., 4.]])
        for op in ("Softplus", "Softsign", "Trilu", "Hardmax"):
            onnx.save(model([h.make_node(op, ["x"], ["y"])], [tx], [ty]), path)
            tested = b.with_name("activation.safetensors")
            import_onnx(path, tested)
            validate(tested)
            torch.testing.assert_close(load_graph(tested)(values), run_ort(path, values))
            counts["executions"] += 1

        # A failed conversion must leave an existing destination unchanged.
        original = b.read_bytes()
        indices = h.make_tensor_value_info("indices", T.INT64, [2, "K"])
        onnx.save(model([h.make_node("NonZero", ["x"], ["indices"])], [tx], [indices]), path)
        reject(import_onnx, path, b)
        assert b.read_bytes() == original
        external = nh.from_array(np.ones((3, 3), dtype=np.float32), "w")
        onnx.external_data_helper.set_external_data(external, "absent.bin")
        external.ClearField("raw_data")
        path.write_bytes(model([h.make_node("MatMul", ["x", "w"], ["y"])], [tx], [ty], [external]).SerializeToString())
        reject(import_onnx, path, b)
        assert b.read_bytes() == original
        print(json.dumps({**counts, "maximum_absolute_error": errors}))


if __name__ == "__main__":
    main()
