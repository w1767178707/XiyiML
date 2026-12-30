"""Cross-check bounded ONNX Loop specializations with ORT and Rust inference."""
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
from xiyi_graph import load_graph
from xiyi_onnx import OnnxProgram, import_onnx


def write_loop(path, *, steps=None, stop=False, scan=False):
    def data(name):
        return h.make_tensor_value_info(name, T.FLOAT, ["N", 3])

    def scalar(name, dtype):
        return h.make_tensor_value_info(name, dtype, [])

    inputs = [scalar("iteration", T.INT64), scalar("condition", T.BOOL), data("left"), data("right")]
    outputs = [scalar("next_condition", T.BOOL), data("next_left"), data("next_right")]
    nodes = [
        h.make_node("Constant", [], ["next_condition"], value=nh.from_array(np.array(False)))
        if stop else h.make_node("Identity", ["condition"], ["next_condition"]),
        h.make_node("Add", ["left", "right"], ["total"]),
        h.make_node("Tanh", ["total"], ["next_left"]),
        h.make_node("Sub", ["right", "left"], ["next_right"]),
    ]
    names = ["u", "v"]
    results = [data("u"), data("v")]
    if scan:
        nodes.append(h.make_node("Identity", ["next_left"], ["history"]))
        outputs.append(data("history"))
        names.append("sequence")
        results.append(h.make_tensor_value_info("sequence", T.FLOAT, ["S", "N", 3]))
    body = h.make_graph(nodes, "iteration", inputs, outputs)
    node = h.make_node("Loop", ["steps", "active", "x", "y"], names, body=body)
    inputs, weights = [data("x"), data("y")], []
    if steps is None:
        inputs.extend([scalar("steps", T.INT64), scalar("active", T.BOOL)])
    else:
        weights = [nh.from_array(np.array(steps, dtype=np.int64), "steps"),
                   nh.from_array(np.array(True), "active")]
    onnx.save(model([node], inputs, results, weights), path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, help="Rust graph_exchange example")
    parser.add_argument("--gpu-binary", type=Path, help="Rust graph_exchange_gpu example")
    options = parser.parse_args()
    x = torch.arange(9, dtype=torch.float32).reshape(3, 3)
    x, y = x / 4 - 1, 1 - x / 8
    with tempfile.TemporaryDirectory() as folder:
        d = Path(folder)
        path = d / "loop.onnx"
        inputs = d / "inputs.safetensors"
        save_file({"0": x, "1": y}, inputs)
        write_loop(path)
        program = OnnxProgram(path)
        errors, jobs = {}, []
        for index, (steps, active, fixed, stop) in enumerate([
            (0, True, False, False), (1, True, False, False), (5, True, False, False),
            (2, False, False, False), (4, True, True, False), (5, True, True, True),
        ]):
            dest = d / f"logical_{index}.safetensors"
            if fixed:
                write_loop(path, steps=steps, stop=stop)
                args = x, y
                program = OnnxProgram(path)
                import_onnx(path, dest)
            else:
                args = x, y, steps, active
                import_onnx(path, dest, trip_counts={"steps": steps}, conditions={"active": active})
            target = run_ort(path, *args)
            torch.testing.assert_close(program(*args), target)
            torch.testing.assert_close(load_graph(dest)(x, y), target)
            if options.binary:
                actual = subprocess.check_output([options.binary, "predict", dest, "3"])
                errors[f"cpu_{index}"] = check_prediction(actual, target)
            jobs.append((dest, target))
        if options.gpu_binary:
            pairs = [item for dest, _ in jobs for item in (dest, inputs)]
            result = subprocess.check_output([options.gpu_binary, *pairs], text=True)
            for i, ((_, target), line) in enumerate(zip(jobs, result.splitlines(), strict=True)):
                errors[f"gpu_{i}"] = check_prediction(line, target)
        original = dest.read_bytes()
        write_loop(path)
        program = OnnxProgram(path)
        reject(program, x, y, -1, True)
        reject(program, x, y, 257, True)
        reject(program, x, y, True, True)
        reject(import_onnx, path, dest)
        write_loop(path, steps=257)
        reject(import_onnx, path, dest)
        write_loop(path, steps=0, scan=True)
        reject(import_onnx, path, dest)
        assert dest.read_bytes() == original
        print(json.dumps({"loop_cases": len(jobs), "maximum_absolute_error": errors}))


if __name__ == "__main__":
    main()
