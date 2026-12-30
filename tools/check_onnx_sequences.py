"""Check ONNX control flow, Scan axes and math nodes against ORT and Rust."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from safetensors.torch import save_file
import torch

from check_onnx_interop import check_prediction, model, reject, run_ort
from check_onnx_loop import write_loop
from xiyi_graph import _MATH, load_graph
from xiyi_onnx import OnnxProgram, export_onnx, import_onnx


def spec(name, shape=(3, 3), dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, list(shape))


def const(name, value, dtype=np.float32):
    return nh.from_array(np.asarray(value, dtype=dtype), name)


def make_loop(path, *, history=False, counter=False, while_style=False):
    args = [spec("step", (), T.INT64), spec("active", (), T.BOOL), spec("state"), spec("carry")]
    outs = [spec("go", (), T.BOOL), spec("next"), spec("other")]
    nodes = [
        h.make_node("Add", ["state", "one"], ["next"]),
        h.make_node("Add", ["carry", "state"], ["other"]),
    ]
    if counter:
        nodes.append(h.make_node("Less", ["step", "two"], ["go"]))
    else:
        nodes.extend(
            [
                h.make_node("ReduceSum", ["next"], ["total"], keepdims=0),
                h.make_node("Less", ["total", "limit"], ["go"]),
            ]
        )
    results = [spec("final"), spec("second")]
    if history:
        nodes.append(h.make_node("Identity", ["other"], ["emit"]))
        outs.append(spec("emit"))
        results.append(spec("history", ("S", 3, 3)))
    body = h.make_graph(nodes, "update", args, outs)
    control = ["", "enabled"] if while_style else ["n", ""]
    loop = h.make_node("Loop", control + ["x", "y"], [o.name for o in results], body=body)
    weights = [const("one", 1.0), const("two", 2, np.int64) if counter else const("limit", 22.0)]
    extra = spec("enabled", (), T.BOOL) if while_style else spec("n", (), T.INT64)
    onnx.save(model([loop], [spec("x"), spec("y"), extra], results, weights), path)


def make_scan(path, *, fixed=False, reversed_input=False):
    n = 3 if fixed else "T"
    args = [spec("h", (3,)), spec("row", (3,)), spec("col", (3,))]
    result = [spec("next", (3,)), spec("left", (3,)), spec("right", (3,))]
    body = h.make_graph(
        [
            h.make_node("Add", ["h", "row"], ["left"]),
            h.make_node("Sub", ["col", "h"], ["right"]),
            h.make_node("Tanh", ["left"], ["next"]),
        ],
        "scan_body",
        args,
        result,
    )
    nodes = [
        h.make_node("ReduceMean", ["x", "axis"], ["seed"], keepdims=0),
        h.make_node(
            "Scan",
            ["seed", "x", "y"],
            ["end", "first", "second"],
            body=body,
            num_scan_inputs=2,
            scan_input_axes=[0, 1],
            scan_input_directions=[int(reversed_input), 1],
            scan_output_axes=[1, 0],
            scan_output_directions=[1, 0],
        ),
    ]
    inputs = [spec("x", (n, 3)), spec("y", (3, n))]
    outputs = [spec("end", (3,)), spec("first", (3, n)), spec("second", (n, 3))]
    onnx.save(model(nodes, inputs, outputs, [const("axis", [0], np.int64)]), path)


def make_branch(path):
    def branch(op):
        return h.make_graph([h.make_node(op, ["y"], [op])], op, [], [spec(op)])

    nodes = [
        h.make_node("ReduceSum", ["x"], ["total"], keepdims=0),
        h.make_node("Greater", ["total", "zero"], ["flag"]),
        h.make_node("If", ["flag"], ["chosen"], then_branch=branch("Neg"), else_branch=branch("Abs")),
        h.make_node("Less", ["x", "y"], ["mask"]),
        h.make_node("Where", ["mask", "chosen", "x"], ["out"]),
    ]
    onnx.save(model(nodes, [spec("x"), spec("y")], [spec("out")], [const("zero", 0.0)]), path)


def make_math(path):
    nodes = [
        h.make_node("Max", ["x", "y"], ["high"]),
        h.make_node("Min", ["x", "y"], ["low"]),
        h.make_node("Abs", ["low"], ["positive"]),
        h.make_node("Sqrt", ["positive"], ["root"]),
        h.make_node("LogSoftmax", ["high"], ["logits"], axis=-1),
        h.make_node("Unsqueeze", ["root", "dims"], ["extra"]),
        h.make_node("Squeeze", ["extra", "dims"], ["back"]),
        h.make_node("Gather", ["back", "last"], ["row"], axis=0),
        h.make_node("CumSum", ["low", "last"], ["sums"]),
        h.make_node("ReduceLogSumExp", ["high", "dims"], ["lse"], keepdims=0),
        h.make_node("ReduceMax", ["x", "dims"], ["peak"], keepdims=0),
        h.make_node("ReduceMin", ["y", "dims"], ["bottom"], keepdims=0),
    ]
    outs = [
        spec("logits"),
        spec("row", (3,)),
        spec("sums"),
        spec("lse", (3,)),
        spec("peak", (3,)),
        spec("bottom", (3,)),
    ]
    onnx.save(
        model(
            nodes, [spec("x"), spec("y")], outs, [const("dims", [1], np.int64), const("last", -1, np.int64)]
        ),
        path,
    )


def make_unary(path):
    nodes = [
        h.make_node("Add", ["x", "bias"], ["shifted"]),
        h.make_node("Mul", ["shifted", "factor"], ["positive"]),
    ]
    outputs = []
    for op in _MATH:
        value = "shifted" if op == "acosh" else "positive"
        nodes.append(h.make_node(op.capitalize(), [value], [op]))
        outputs.append(spec(op))
    onnx.save(
        model(nodes, [spec("x"), spec("y")], outputs, [const("bias", 2.0), const("factor", 0.25)]), path
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--gpu-binary", type=Path)
    args = parser.parse_args()
    v = torch.arange(9, dtype=torch.float32).reshape(3, 3)
    x, y = v / 4 - 1, 1 - v / 8
    with tempfile.TemporaryDirectory() as folder:
        d = Path(folder)
        path = d / "example.onnx"
        inputs = d / "inputs.safetensors"
        save_file({"0": x, "1": y}, inputs)
        jobs, errors = [], {}
        runs = 0

        def runtime(program, *values):
            nonlocal runs
            expected = run_ort(path, *values)
            torch.testing.assert_close(program(*values), expected)
            runs += 1
            return expected

        def check(label, *controls, **options):
            expected = runtime(OnnxProgram(path), x, y, *controls)
            dest = d / (label + ".safetensors")
            import_onnx(path, dest, **options)
            torch.testing.assert_close(load_graph(dest)(x, y), expected)
            converted = d / "unrolled.onnx"
            export_onnx(dest, converted, [x.shape, y.shape])
            torch.testing.assert_close(run_ort(converted, x, y), expected)
            # Verify the exported graph remains in the bidirectional subset.
            torch.testing.assert_close(OnnxProgram(converted)(x, y), expected)
            if args.binary:
                actual = subprocess.check_output([args.binary, "predict", dest, "3"])
                errors["cpu_" + label] = check_prediction(actual, expected)
            jobs.append((dest, expected))
            return dest

        for fixed in [False, True]:
            make_scan(path, fixed=fixed, reversed_input=fixed)
            options = {} if fixed else {"scan_lengths": {"x": 3, "y": 3}}
            archive = check("scan_fixed" if fixed else "scan_dynamic", **options)
            reject(load_graph(archive), torch.ones(4, 3), torch.ones(3, 4))
            if not fixed:
                program = OnnxProgram(path)
                for n in (1, 4, 2, 4):
                    a = torch.arange(n * 3, dtype=x.dtype).reshape(n, 3) / 5
                    runtime(program, a, a.T.contiguous())
                reject(program, x, y[:, :2])
                reject(program, torch.ones(257, 3), torch.ones(3, 257))
                reject(import_onnx, path, d / "missing")
        write_loop(path, steps=4, scan=True)
        check("loop_history")
        make_loop(path, counter=True, history=True)
        check("counter", 6, trip_counts={"n": 6})
        for history in (False, True):
            make_loop(path, history=history)
            program = OnnxProgram(path)
            for initial in (x, x + 10, x - 10, x):
                runtime(program, initial, y, 5)
            runtime(program, x, y, 0)
            if history:
                reject(lambda: import_onnx(path, d / "variable", trip_counts={"n": 5}))
            else:
                check("dynamic_loop", 5, trip_counts={"n": 5})
        make_loop(path, history=True, while_style=True)
        program = OnnxProgram(path, max_steps=3)
        runtime(program, x, y, True)
        runtime(program, x, y, False)
        runtime(program, x + 3, y, True)
        reject(program, x - 4, y, True)
        reject(OnnxProgram(path), x, y, True)
        make_branch(path)
        check("branch")
        runtime(OnnxProgram(path), x + 3, y)
        make_math(path)
        check("math")
        make_unary(path)
        check("unary")
        if args.gpu_binary:
            pairs = [v for f, _ in jobs for v in (f, inputs)]
            actual = subprocess.check_output([args.gpu_binary, *pairs], text=True)
            for (f, expected), line in zip(jobs, actual.splitlines(), strict=True):
                errors["gpu_" + f.stem] = check_prediction(line, expected)
        print(
            json.dumps(
                {"runtime_cases": runs, "archive_roundtrips": len(jobs), "maximum_absolute_error": errors}
            )
        )


if __name__ == "__main__":
    main()
