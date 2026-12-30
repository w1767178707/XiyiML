"""Compare reusable Loop/Scan archives and compositional operators against ONNX Runtime."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
import torch
from safetensors.torch import load_file, save_file

from check_onnx_interop import model, reject, run_ort
from check_onnx_loop import write_loop
from check_onnx_sequences import make_loop, make_scan, spec, const
from xiyi_onnx import OnnxProgram, import_onnx, export_onnx
from xiyi_graph import load_graph


def weighted(path):
    body = h.make_graph(
        [
            h.make_node("MatMul", ["state", "w"], ["m"]),
            h.make_node("Add", ["m", "extra"], ["z"]),
            h.make_node("Tanh", ["z"], ["next"]),
            h.make_node("Identity", ["cond"], ["go"]),
        ],
        "update",
        [spec("counter", (), T.INT64), spec("cond", (), T.BOOL), spec("state")],
        [spec("go", (), T.BOOL), spec("next")],
    )
    nodes = [
        h.make_node("Add", ["x", "y"], ["extra"]),
        h.make_node("Loop", ["n", "", "x"], ["end"], body=body),
        h.make_node("Sub", ["end", "extra"], ["out"]),
    ]
    onnx.save(
        model(
            nodes,
            [spec("x"), spec("y"), spec("n", (), T.INT64)],
            [spec("out")],
            [const("w", np.eye(3) * 0.75)],
        ),
        path,
    )


def growing(path):
    body = h.make_graph(
        [
            h.make_node("Concat", ["state", "tail"], ["next"], axis=0),
            h.make_node("Identity", ["cond"], ["go"]),
        ],
        "grow",
        [spec("counter", (), T.INT64), spec("cond", (), T.BOOL), spec("state", ("N", 3))],
        [spec("go", (), T.BOOL), spec("next", ("M", 3))],
    )
    nodes = [h.make_node("Loop", ["n", "", "x"], ["end"], body=body)]
    onnx.save(
        model(
            nodes,
            [spec("x", ("N", 3)), spec("tail", (1, 3)), spec("n", (), T.INT64)],
            [spec("end", ("M", 3))],
        ),
        path,
    )


def nested(path, *, index=False, chain=False):
    inner = h.make_graph(
        [
            h.make_node("MatMul", ["v", "w"], ["prod"]),
            h.make_node("Add", ["prod", "offset"], ["changed"]),
            h.make_node("Identity", ["live"], ["again"]),
        ],
        "inner",
        [spec("j", (), T.INT64), spec("live", (), T.BOOL), spec("v")],
        [spec("again", (), T.BOOL), spec("changed")],
    )
    outer = h.make_graph(
        [
            h.make_node("Add", ["state", "y"], ["seed"]),
            h.make_node("Loop", ["i" if index else "m", "enabled", "seed"], ["z"], body=inner),
            h.make_node("Tanh", ["z"], ["next"]),
            h.make_node("Less", ["i", "limit"], ["go"]),
        ],
        "outer",
        [spec("i", (), T.INT64), spec("cond", (), T.BOOL), spec("state")],
        [spec("go", (), T.BOOL), spec("next")],
    )
    graph = [
        h.make_node("Sub", ["x", "y"], ["offset"]),
        h.make_node("Loop", ["n", "", "x"], ["end"], body=outer),
        h.make_node("Add", ["end", "x"], ["combined"]),
    ]
    if chain:
        graph.append(h.make_node("Loop", ["m", "", "combined"], ["out"], body=inner))
    args = [spec("x"), spec("y"), spec("n", (), T.INT64), spec("enabled", (), T.BOOL)]
    if not index:
        args.append(spec("m", (), T.INT64))
    weights = [const("limit", 2, np.int64), const("w", np.eye(3) * 0.5)]
    onnx.save(model(graph, args, [spec("out" if chain else "combined")], weights), path)


def guarded_nested(path, *, child=False, both=False, indexed=False):
    def condition(inner):
        if not both and inner != child:
            return [h.make_node("Identity", ["live" if inner else "cond"], ["again" if inner else "go"])]
        score = "inner_score" if inner else "score"
        return [h.make_node("ReduceMean", ["changed" if inner else "z"], [score], keepdims=0),
                h.make_node("Less", [score, "limit"], ["again" if inner else "go"])]

    inner = h.make_graph(
        [h.make_node("Add", ["v", "one"], ["changed"]), *condition(True)],
        "child",
        [spec("j", (), T.INT64), spec("live", (), T.BOOL), spec("v")],
        [spec("again", (), T.BOOL), spec("changed")],
    )
    outer = h.make_graph(
        [h.make_node("Loop", ["i" if indexed else "m", "", "state"], ["z"], body=inner),
         *condition(False),
         h.make_node("Identity", ["z"], ["sample"])],
        "guarded",
        [spec("i", (), T.INT64), spec("cond", (), T.BOOL), spec("state")],
        [spec("go", (), T.BOOL), spec("z"), spec("sample")],
    )
    graph = [h.make_node("Loop", ["n", "", "x"], ["end", "history"], body=outer)]
    args = [spec("x"), spec("n", (), T.INT64)]
    if not indexed:
        args.append(spec("m", (), T.INT64))
    onnx.save(model(graph, args, [spec("end"), spec("history", ("N", 3, 3))],
                    [const("one", 1.), const("limit", 5.)]), path)


def recurrent(path, kind, reverse=False, initial=True, reset=0):
    count = {"RNN": 1, "GRU": 3, "LSTM": 4}[kind] * 4
    args = ["x", "W", "R", "B"]
    inputs = [spec("x", ("T", "N", 3))]
    targets = [spec("Y", ("T", 1, "N", 4)), spec("Yh", (1, "N", 4))]
    if kind == "LSTM":
        targets.append(spec("Yc", (1, "N", 4)))
    if initial:
        args += ["", "h0"]
        if kind == "LSTM":
            args.append("c0")
        inputs.extend(spec(key, (1, "N", 4)) for key in args[5:])
    weights = [const(key, np.sin(np.arange(count * size)).reshape(1, count, size) / 3)
               for key, size in (("W", 3), ("R", 4))]
    weights.append(const("B", np.cos(np.arange(count * 2)).reshape(1, -1) / 5))
    options = {"linear_before_reset": reset} if kind == "GRU" else {}
    node = h.make_node(kind, args, [v.name for v in targets], hidden_size=4,
                       direction="reverse" if reverse else "forward", **options)
    onnx.save(model([node], inputs, targets, weights), path)


def optional_inner(path, *, branch, indexed):
    inner = h.make_graph(
        [h.make_node("Add", ["v", "one"], ["changed"]),
         h.make_node("Identity", ["live"], ["again"])] if branch else
        [h.make_node("Add", ["v", "one"], ["changed"]),
         h.make_node("ReduceMean", ["changed"], ["score"], keepdims=0),
         h.make_node("Less", ["score", "limit"], ["again"])],
        "child", [spec("j", (), T.INT64), spec("live", (), T.BOOL), spec("v")],
        [spec("again", (), T.BOOL), spec("changed")],
    )
    steps = "i" if indexed else "m"
    if branch:
        yes = h.make_graph([h.make_node("Loop", [steps, "", "state"], ["z"], body=inner)],
                           "run", [], [spec("z")])
        no = h.make_graph([h.make_node("Identity", ["state"], ["keep"])], "skip", [], [spec("keep")])
        nested = h.make_node("If", ["gate"], ["result"], then_branch=yes, else_branch=no)
    else:
        nested = h.make_node("Loop", [steps, "gate", "state"], ["result"], body=inner)
    outer = h.make_graph(
        [h.make_node("ReduceMean", ["state"], ["average"], keepdims=0),
         h.make_node("Less", ["average", "limit"], ["gate"]), nested,
         h.make_node("Identity", ["cond"], ["go"]),
         h.make_node("Identity", ["result"], ["sample"])],
        "parent", [spec("i", (), T.INT64), spec("cond", (), T.BOOL), spec("state")],
        [spec("go", (), T.BOOL), spec("result"), spec("sample")],
    )
    graph = [h.make_node("Loop", ["n", "", "x"], ["end", "history"], body=outer)]
    args = [spec("x"), spec("n", (), T.INT64)]
    if not indexed:
        args.append(spec("m", (), T.INT64))
    onnx.save(model(graph, args, [spec("end"), spec("history", ("N", 3, 3))],
                    [const("one", 1.), const("limit", 5.)]), path)


def nested_scan(path):
    inner = h.make_graph(
        [
            h.make_node("Add", ["v", "row"], ["tmp"]),
            h.make_node("Tanh", ["tmp"], ["changed"]),
            h.make_node("Identity", ["changed"], ["emitted"]),
        ],
        "inner",
        [spec("v", (3,)), spec("row", (3,))],
        [spec("changed", (3,)), spec("emitted", (3,))],
    )
    outer = h.make_graph(
        [h.make_node("Scan", ["state", "seq"], ["next", "ys"], body=inner, num_scan_inputs=1,
                     scan_input_directions=[1])],
        "outer",
        [spec("state", (3,)), spec("seq", ("M", 3))],
        [spec("next", (3,)), spec("ys", ("M", 3))],
    )
    graph = [h.make_node("Scan", ["x", "stream"], ["end", "series"], body=outer, num_scan_inputs=1)]
    args = [spec("x", (3,)), spec("stream", ("N", "M", 3))]
    onnx.save(model(graph, args, [spec("end", (3,)), spec("series", ("N", "M", 3))]), path)


def vision(path, depth):
    if depth:
        nodes = [h.make_node("DepthToSpace", ["x"], [mode], mode=mode, blocksize=2)
                 for mode in ("DCR", "CRD")]
        graph = model(nodes, [spec("x", ("N", 8, 4, 4))],
                      [spec(mode, ("N", 2, 8, 8)) for mode in ("DCR", "CRD")])
    else:
        nodes = [h.make_node("SpaceToDepth", ["x"], ["blocks"], blocksize=2),
                 h.make_node("InstanceNormalization", ["x", "scale", "bias"], ["instance"]),
                 h.make_node("GroupNormalization", ["x", "scale", "bias"], ["group"], num_groups=1)]
        graph = model(nodes, [spec("x", ("N", 2, 8, 8))],
                      [spec("blocks", ("N", 8, 4, 4)), spec("instance", ("N", 2, 8, 8)),
                       spec("group", ("N", 2, 8, 8))],
                      [const("scale", [1.3, -0.5]), const("bias", [1., 0.5])])
        graph.opset_import[0].version = 21
    onnx.save(graph, path)


def norms(path):
    nodes = [
        h.make_node("Cast", ["x"], ["same"], to=T.FLOAT),
        h.make_node("CastLike", ["same", "x"], ["image"]),
        h.make_node("GlobalLpPool", ["image"], ["l1"], p=1),
        h.make_node("GlobalLpPool", ["image"], ["l2"]),
        h.make_node("LpPool", ["image"], ["local"], kernel_shape=[3, 3],
                    pads=[1, 1, 1, 1], strides=[2, 2], p=2),
        h.make_node("LpPool", ["image"], ["cubic"], kernel_shape=[2, 2], strides=[2, 2], p=3),
    ]
    outputs = [spec(tag, ("N", 2, 1, 1)) for tag in ("l1", "l2")]
    outputs.extend(spec(tag, ("N", 2, 4, 4)) for tag in ("local", "cubic"))
    onnx.save(model(nodes, [spec("x", ("N", 2, 8, 8))], outputs), path)


def resize(path):
    nodes = [h.make_node("Resize", ["x", "", "scale"], ["nearest"], mode="nearest",
                         coordinate_transformation_mode="asymmetric", nearest_mode="floor"),
             h.make_node("Resize", ["x", "", "double"], ["default"])]
    for name, mode, coord in (("linear", "linear", "half_pixel"),
                              ("corners", "linear", "align_corners"),
                              ("cubic", "cubic", "half_pixel"),
                              ("exact", "nearest", "half_pixel")):
        nodes.append(h.make_node("Resize", ["x", "", "", "size"], [name], mode=mode, axes=[2, 3],
                                 coordinate_transformation_mode=coord, nearest_mode="round_prefer_ceil"))
    graph = model(nodes, [spec("x", ("N", 2, 8, 8))],
                  [spec("nearest", ("N", 2, 16, 4)), spec("default", ("N", 2, 16, 16))] + [
                      spec(n.output[0], ("N", 2, 5, 11)) for n in nodes[2:]],
                  [const("scale", [1., 1., 2., 0.5]), const("size", [5, 11], np.int64),
                   const("double", [1., 1., 2., 2.])])
    onnx.save(graph, path)


def signals(path):
    nodes = [
        h.make_node("Conv", ["x", "w", "b"], ["upper"], auto_pad="SAME_UPPER", group=2, strides=[2]),
        h.make_node("Conv", ["x", "w", "b"], ["lower"], auto_pad="SAME_LOWER", group=2, strides=[2]),
        h.make_node("Conv", ["x", "w"], ["padded"], pads=[2, 1], group=2, dilations=[2]),
        h.make_node("AveragePool", ["x"], ["avg"], kernel_shape=[3], pads=[1, 1], strides=[2]),
        h.make_node("MaxPool", ["x"], ["peak"], kernel_shape=[3], auto_pad="VALID"),
        h.make_node("LpPool", ["x"], ["lp"], kernel_shape=[4], strides=[2], p=2),
        h.make_node("BatchNormalization", ["x", "gain", "bias", "mean", "variance"], ["bn"]),
        h.make_node("ReverseSequence", ["x", "lengths"], ["reversed"]),
        h.make_node("ReverseSequence", ["x", "other"], ["batch_first"], batch_axis=0, time_axis=1),
        h.make_node("ConvTranspose", ["x", "wt", "b"], ["decoded"], group=2,
                    strides=[3], pads=[2, 1], output_padding=[1]),
    ]
    weights = [const("w", np.arange(12).reshape(4, 1, 3) / 16 - 0.25),
               const("b", [0.5, 0.25, -0.125, -0.5]), const("gain", [1.5, 0.5]), const("bias", [0.2, 0.]),
               const("mean", [0.1, 0.2]), const("variance", [0.3, 1.2]), const("lengths", [2, 3], np.int64),
               const("other", [1, 1, 2], np.int64), const("wt", np.arange(12).reshape(2, 2, 3) / 16 - 0.5)]
    shapes = [(3, 4, 32), (3, 4, 32), (3, 4, 63), (3, 2, 32), (3, 2, 62), (3, 2, 31)] + [(3, 2, 64)] * 3 + [(3, 4, 190)]
    outputs = [spec(node.output[0], shape) for node, shape in zip(nodes, shapes, strict=True)]
    onnx.save(model(nodes, [spec("x", (3, 2, 64))], outputs, weights), path)


def index_ops(path):
    nodes = [
        h.make_node("Pad", ["x", "p", "fill", "axes"], ["border"]),
        h.make_node("Trilu", ["border", "k"], ["upper"]),
        h.make_node("Trilu", ["x"], ["lower"], upper=0),
        h.make_node("Pad", ["x", "p", "", "axes"], ["reflected"], mode="reflect"),
        h.make_node("Pad", ["x", "p", "", "axes"], ["replicated"], mode="edge"),
        h.make_node("Pad", ["x", "p", "", "axes"], ["wrapped"], mode="wrap"),
        h.make_node("GatherND", ["x", "indices"], ["slices"]),
        h.make_node("GatherND", ["x", "per_image"], ["batched"], batch_dims=1),
        h.make_node("Gather", ["x", "per_image"], ["rows"], axis=2),
        h.make_node("GatherElements", ["x", "pixels"], ["sampled"], axis=-1),
        h.make_node("Compress", ["x", "flags"], ["picked"], axis=-1),
        h.make_node("LRN", ["x"], ["lrn"], size=3, bias=1.25, alpha=0.25, beta=0.75),
        h.make_node("ConvTranspose", ["x", "decoder"], ["up"], strides=[2, 3],
                    pads=[1, 0, 2, 0], dilations=[2, 1], output_padding=[1, 0]),
    ]
    weights = [const("p", [1, 2, 2, 0], np.int64), const("axes", [-1, 2], np.int64),
               const("k", -1, np.int64), const("fill", -0.375),
               const("indices", [[[1, 1], [0, 1]], [[-1, 0], [1, 1]]], np.int64),
               const("per_image", [[1], [0], [-1]], np.int64),
               const("pixels", [[[[2, -1], [0, 6]], [[1, 5], [5, -1]]]], np.int64),
               const("flags", [True, False, True, False, False, True], np.bool_)]
    out = [spec(name, ("N", 2, 10, 11)) for name in ("upper", "reflected", "replicated", "wrapped")]
    out += [spec("lower", ("N", 2, 8, 8)), spec("slices", (2, 2, 8, 8)), spec("picked", ("N", 2, 8, 3)),
            spec("batched", (3, 8, 8)), spec("rows", ("N", 2, 3, 1, 8)), spec("sampled", (1, 2, 2, 2))]
    out.append(spec("lrn", ("N", 2, 8, 8)))
    weights.append(const("decoder", np.arange(36).reshape(2, 3, 3, 2) / 32 - 0.5))
    out.append(spec("up", ("N", 3, 17, 23)))
    weights += [const("start", [-1, 0], np.int64), const("end", [-(1 << 63), 7], np.int64),
                const("stride", [-2, 3], np.int64)]
    nodes.append(h.make_node("Slice", ["x", "start", "end", "axes", "stride"], ["stepped"]))
    out.append(spec("stepped", ("N", 2, 3, 4)))
    weights.append(const("scan_axis", -2, np.int64))
    for name, reverse, exclusive in (("right", 1, 0), ("before", 0, 1), ("after", 1, 1)):
        nodes.append(h.make_node("CumSum", ["x", "scan_axis"], [name], reverse=reverse, exclusive=exclusive))
        out.append(spec(name, ("N", 2, 8, 8)))
    for name, options, spatial in (
        ("top", dict(auto_pad="SAME_UPPER"), (16, 16)),
        ("bottom", dict(auto_pad="SAME_LOWER"), (16, 16)),
        ("specified", dict(pads=[1, 1, 1, 1], output_shape=[16, 15]), (16, 15)),
    ):
        nodes.append(h.make_node("ConvTranspose", ["x", "decoder"], [name], strides=[2, 2], **options))
        out.append(spec(name, ("N", 3, *spatial)))
    onnx.save(model(nodes, [spec("x", ("N", 2, 8, 8))], out, weights), path)


def arithmetic(path):
    nodes = []

    def op(tag, args, **attrs):
        nodes.append(h.make_node(tag, args, [tag], **attrs))

    op("Sum", ["x", "y", "x"])
    op("Mean", ["x", "y", "x"])
    op("Clip", ["x", "lo", "hi"])
    op("Pow", ["x", "exp"])
    op("LeakyRelu", ["x"], alpha=0.15)
    op("HardSigmoid", ["x"])
    op("HardSwish", ["x"])
    op("Hardmax", ["x"], axis=0)
    op("ReduceL1", ["x", "axes"])
    op("ReduceL2", ["x", "axes"])
    op("ReduceSumSquare", ["x", "axes"])
    op("ReduceLogSum", ["y", "axes"])
    nodes.append(h.make_node("Unsqueeze", ["x", "zero"], ["image"]))
    op("GlobalMaxPool", ["image"])
    for name in ("Softplus", "Mish", "Softsign", "Elu", "Selu", "Celu", "ThresholdedRelu", "LpNormalization"):
        op(name, ["x"])
    op("Shrink", ["x"], bias=0.125, lambd=0.5)
    op("PRelu", ["x", "y"])
    outputs = [
        spec(
            n.output[0],
            (1, 3, 1)
            if n.op_type == "GlobalMaxPool"
            else (3, 1)
            if n.op_type.startswith("Reduce")
            else (3, 3),
        )
        for n in nodes
        if n.op_type != "Unsqueeze"
    ]
    weights = [
        const("lo", -0.5),
        const("hi", 0.5),
        const("exp", 2.0),
        const("axes", [1], np.int64),
        const("zero", [0], np.int64),
    ]
    nodes.extend([
        h.make_node("LayerNormalization", ["x", "scale", "offset"], ["layer"], axis=-1),
        h.make_node("LayerNormalization", ["x", "full_scale"], ["multi"], axis=0),
        h.make_node("RMSNormalization", ["x", "scale"], ["rms"], axis=-1),
        h.make_node("MeanVarianceNormalization", ["x"], ["mvn"], axes=[0, 1]),
        h.make_node("LessOrEqual", ["x", "y"], ["p"]),
        h.make_node("GreaterOrEqual", ["x", "lo"], ["q"]),
        h.make_node("Equal", ["x", "y"], ["equal"]),
        h.make_node("Not", ["p"], ["inverse"]),
        h.make_node("Xor", ["inverse", "q"], ["mask"]),
        h.make_node("Cast", ["mask"], ["bits"], to=T.FLOAT),
        h.make_node("Where", ["equal", "x", "y"], ["where"]),
        h.make_node("Sub", ["x", "x"], ["zeros"]),
        h.make_node("Hardmax", ["zeros"], ["first"]),
        h.make_node("Einsum", ["x", "y"], ["scores"], equation="ij,kj->ik"),
        h.make_node("Split", ["x", "sizes"], ["part1", "part2"], axis=1),
        h.make_node("Gather", ["y", "indices"], ["rows"], axis=-1),
        h.make_node("Tile", ["x", "repeat"], ["tiles"]),
        h.make_node("Expand", ["y", "shape"], ["expanded"]),
        h.make_node("Slice", ["x", "starts", "ends"], ["crop"]),
    ])
    weights.extend([
        const("scale", [1.2, -0.5, 1.0]), const("offset", [0.1, -0.3, 0.2]),
        const("full_scale", np.eye(3)),
        const("sizes", [1, 2], np.int64), const("indices", [2, -1, 1, 0], np.int64),
        const("repeat", [2, 1], np.int64), const("shape", [2, 1, 3], np.int64),
        const("starts", [0, -2], np.int64), const("ends", [-1, 10], np.int64),
    ])
    outputs.extend([
        spec("layer"), spec("multi"), spec("rms"), spec("mvn"),
        spec("bits"), spec("where"), spec("first"), spec("scores"), spec("part1", (3, 1)), spec("part2", (3, 2)),
        spec("rows", (3, 4)), spec("tiles", (6, 3)), spec("expanded", (2, 3, 3)), spec("crop", (2, 2)),
    ])
    graph = model(nodes, [spec("x"), spec("y")], outputs, weights)
    graph.opset_import[0].version = 23
    onnx.save(graph, path)


def check(line, expected):
    shapes, rows = json.loads(line)
    errors = []
    for shape, row, ref in zip(
        shapes, rows, expected if isinstance(expected, tuple) else (expected,), strict=True
    ):
        got = torch.tensor(row, dtype=ref.dtype).reshape(shape)
        torch.testing.assert_close(got, ref, atol=1e-6, rtol=2e-5)
        if ref.numel():
            errors.append((got - ref).abs().max().item())
    return max(errors, default=0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--gpu-binary", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    x = torch.arange(9, dtype=torch.float32).reshape(3, 3) / 4 - 1
    y = 1 - torch.arange(9, dtype=torch.float32).reshape(3, 3) / 8
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        src = d / "source.onnx"
        jobs = []
        report = {"runtime_cases": 0, "bytes": {}, "max_abs": {}}

        def test(label, cases):
            dest = d / (label + ".safetensors")
            import_onnx(src, dest, sequence=True)
            net = load_graph(dest)
            direct = OnnxProgram(src, sequence=True, max_steps=1000)
            report["bytes"][label] = dest.stat().st_size
            refs = []
            files = []
            for i, values in enumerate(cases):
                expected = run_ort(src, *values)
                torch.testing.assert_close(net(*values, max_steps=1000), expected)
                torch.testing.assert_close(direct(*values), expected)
                report["runtime_cases"] += 1
                inp = d / f"{label}_{i}.safetensors"
                save_file(
                    {str(k): torch.as_tensor(value).contiguous().clone() for k, value in enumerate(values)},
                    inp,
                )
                files.append(inp)
                refs.append(expected)
                if all(t.numel() for t in (expected if isinstance(expected, tuple) else (expected,))):
                    jobs.append((dest, inp, expected))
            if args.binary:
                lines = subprocess.check_output(
                    [args.binary, "sequence", dest, *files], text=True
                ).splitlines()
                report["max_abs"]["cpu_" + label] = max(
                    check(line, ref) for line, ref in zip(lines, refs, strict=True)
                )
            return net

        make_scan(src, reversed_input=True)
        frames = [torch.arange(n * 3, dtype=torch.float32).reshape(n, 3) / 5 for n in [1, 7, 300, 2]]
        scan = test("scan", [(v, v.T.contiguous()) for v in frames])
        reject(scan, x, y[:, :2])
        reject(lambda: scan(x, y, max_steps=2))
        make_loop(src, history=True)
        loop = test("loop", [(x, y, 0), (x, y, 5), (x + 5, y, 5), (x - 10, y, 5), (x, y, 1000000),
                             (x - 29, y, 80), (x - 30, y, 80), (x - 62, y, 80), (x - 62, y, 32)])
        reject(loop, x, y, -1)
        reject(loop, x, y, True)
        reject(lambda: loop(x - 10, y, 5, max_steps=2))
        make_loop(src, history=True, counter=True)
        test("counter", [(x, y, n) for n in (2, 3, 5, 500)])
        make_loop(src, history=True, while_style=True)
        program = test("while", [(x, y, True), (x, y, False)])
        reject(program, x, y, True)
        reject(lambda: program(x, y, True, max_steps=2))
        write_loop(src, scan=True)
        test("flags", [(x, y, 4, False), (x, y, 3, True), (x[:1], y[:1], 8, True)])
        write_loop(src, steps=4, scan=True)
        test("fixed", [(x, y)])
        weighted(src)
        test("captures", [(x, y, n) for n in (0, 2, 11)])
        growing(src)
        test("growing", [(x, y[:1], 3), (x[:2], y[:1], 6)])
        nested(src)
        net = test("nested", [(x, y, 4, True, 3), (x, y, 0, True, 2), (x, y, 2, False, 3),
                              (x, y, 1, True, 305), (x, y, 3, True, 0)])
        reject(lambda: net(x, y, 2, True, 3, step_budget=7))
        net(x, y, 2, True, 3, step_budget=8)
        nested(src, index=True)
        test("outer_index", [(x, y, 11, True), (x, y, 2, True), (x, y, 2, False)])
        nested(src, chain=True)
        test("chain", [(x, y, 3, True, 2), (x, y, 0, True, 1)])
        guarded_nested(src)
        test("guarded_nested", [(x, 80, 2), (x - 64, 80, 2), (x + 8, 8, 2), (x, 6, 0)])
        guarded_nested(src, indexed=True)
        test("guarded_index", [(x, 16), (x - 600, 40), (x + 8, 1), (x + 8, 7)])
        guarded_nested(src, child=True, indexed=True)
        net = test("index_with_exit", [(x, 1), (x, 2), (x - 12, 8), (x + 8, 6), (x - 80, 17)])
        # The first invocation executes no child work, the next two one
        # and two steps respectively, and later invocations can exit early.
        net(x, 3, step_budget=6)
        reject(lambda: net(x, 3, step_budget=5))
        guarded_nested(src, both=True, indexed=True)
        test("guarded_index_with_exit", [(x, 16), (x - 600, 40), (x + 8, 7), (x, 1)])
        guarded_nested(src, child=True)
        test("guarded_child", [(x, 6, 7), (x - 20, 6, 7), (x + 8, 10, 40), (x, 6, 0)])
        guarded_nested(src, both=True)
        test("guarded_both", [(x, 80, 2), (x - 64, 80, 3), (x + 8, 5, 7), (x, 5, 0)])
        for kind in ("RNN", "GRU", "LSTM"):
            for backwards in (False, True):
                recurrent(src, kind, reverse=backwards, initial=not backwards, reset=int(backwards))
                cases = []
                for length, batch in ((4, 2), (1, 3), (11, 1)):
                    seq = torch.arange(length * batch * 3).reshape(length, batch, 3).float() / 7
                    h0 = torch.arange(batch * 4).reshape(1, batch, 4).float() / 5
                    states = () if backwards else ((h0, h0 * -0.25) if kind == "LSTM" else (h0,))
                    cases.append((seq, *states))
                test(kind.lower() + ("_reverse" if backwards else "_forward"), cases)
        for branch in (False, True):
            for indexed in (False, True):
                optional_inner(src, branch=branch, indexed=indexed)
                cases = [(x, 8), (x + 8, 4), (x - 12, 7), (x, 1)]
                if not indexed:
                    cases = [(*args, 3) for args in cases] + [(x, 3, 0)]
                label = "optional_" + ("if" if branch else "loop") + ("_index" if indexed else "")
                net = test(label, cases)
                net(*cases[1], step_budget=4)
                reject(lambda: net(*cases[1], step_budget=3))
        nested_scan(src)
        test("nested_scan", [(x[0], torch.arange(n*m*3).reshape(n,m,3).float()/7)
                             for n,m in [(2,3),(1,4),(4,1)]])
        images = (torch.arange(384).reshape(3, 2, 8, 8).float() % 47) / 16 - 1
        for label, data in (("vision", images), ("depth", images.reshape(3, 8, 4, 4)), ("norms", images),
                            ("resize", images), ("index_ops", images), ("signals", images.flatten(2))):
            if label == "signals":
                signals(src)
            elif label == "index_ops":
                index_ops(src)
            elif label == "resize":
                resize(src)
            elif label == "norms":
                norms(src)
            else:
                vision(src, label == "depth")
            target = run_ort(src, data)
            dest = d / (label + ".safetensors")
            import_onnx(src, dest)
            torch.testing.assert_close(load_graph(dest)(data), target)
            # GatherND's batch dimension must match the fixed index table.
            signature = data.shape if label in ("index_ops", "signals") else ("N", *data.shape[1:])
            export_onnx(dest, src, [signature])
            torch.testing.assert_close(run_ort(src, data), target)
            data_file = d / "image.safetensors"
            save_file({"0": data}, data_file)
            if args.binary:
                report["max_abs"]["cpu_" + label] = check(
                    subprocess.check_output([args.binary, "predict-file", dest, data_file]), target)
            if args.gpu_binary:
                setup = ["--warmup"] if label == "resize" else []
                report["max_abs"]["gpu_" + label] = check(
                    subprocess.check_output([args.gpu_binary, *setup, dest, data_file]), target)
        # The importer must never turn a dtype change into identity or
        # silently apply an undefined norm when the exponent is zero.
        for node, out, dtype in (
            (h.make_node("Cast", ["x"], ["bad"], to=T.DOUBLE), (2, 3, 4), T.DOUBLE),
            (h.make_node("GlobalLpPool", ["x"], ["bad"], p=0), (2, 3, 1), T.FLOAT),
        ):
            onnx.save(model([node], [spec("x", (2, 3, 4))],
                            [h.make_tensor_value_info("bad", dtype, out)]), src)
            reject(import_onnx, src, d / "bad.safetensors")
        for node, shape, weights in (
            (h.make_node("Slice", ["x", "a", "b", "", "s"], ["bad"]), (4,),
             [const("a", [0], np.int64), const("b", [3], np.int64), const("s", [0], np.int64)]),
            (h.make_node("ConvTranspose", ["x", "w"], ["bad"], output_shape=[12]),
             (2, 3, 4), [const("w", np.ones((3, 3, 3)))]),
            (h.make_node("LRN", ["x"], ["bad"], size=4), (2, 3, 4, 4), []),
            (h.make_node("ReverseSequence", ["x", "sizes"], ["bad"]), (3, 2, 4),
             [const("sizes", [3, 4], np.int64)]),
            (h.make_node("AveragePool", ["x"], ["bad"], kernel_shape=[3], pads=[1, 0]), (2, 3, 4), []),
            (h.make_node("Conv", ["x", "k"], ["bad"], auto_pad="SAME_UPPER", strides=[2]),
             (2, 3, "T"), [const("k", np.ones((3, 3, 3)))]),
        ):
            onnx.save(model([node], [spec("x", shape)], [spec("bad", shape)], weights), src)
            reject(import_onnx, src, d / "bad.safetensors")
        arithmetic(src)
        dest = d / "arithmetic.safetensors"
        target = run_ort(src, x, y)
        import_onnx(src, dest)
        torch.testing.assert_close(load_graph(dest)(x, y), target)
        export_onnx(dest, src, [x.shape, y.shape])
        torch.testing.assert_close(run_ort(src, x, y), target)
        if args.binary:
            report["max_abs"]["cpu_operators"] = check(
                subprocess.check_output([args.binary, "predict", dest, "3"]), target
            )
        if args.gpu_binary:
            params = [p for f, inp, _ in jobs for p in (f, inp)]
            proc = subprocess.run(
                [args.gpu_binary, "device-sequence", *params], text=True, check=True, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, env=dict(os.environ, XIYI_SEQUENCE_STATS="1"),
            )
            stats = [tuple(map(int, line.split()[1:])) for line in proc.stderr.splitlines()
                     if line.startswith("sequence ")]
            for (f, input_file, ref), line, (device, host, reads, size, submits) in zip(
                    jobs, proc.stdout.splitlines(), stats, strict=True):
                assert host == 0, (f.stem, device, host)
                if f.stem in ("nested", "outer_index", "chain", "nested_scan"):
                    assert reads == 0 and submits <= 4, (f.stem, reads, submits)
                assert size == reads * 8, (f.stem, reads, size)
                if f.stem in ("loop", "while"):
                    assert device == ref[-1].shape[0] and reads == (device + 31) // 32
                if f.stem.startswith("optional_"):
                    data = load_file(input_file)
                    steps = data["1"].item()
                    assert device == steps + int((ref[0] - data["0"]).mean().round())
                    assert reads == int(steps > 1 if f.stem.endswith("_index") else data["2"].item() > 0)
                if f.stem == "guarded_child":
                    data = load_file(input_file)
                    outer = data["1"].item()
                    # Every executed child step adds exactly one to each element.
                    assert device == outer + int((ref[0] - data["0"]).mean())
                    assert reads == int(data["2"].item() > 0)
                if f.stem == "guarded_both":
                    data = load_file(input_file)
                    outer = ref[-1].shape[0]
                    inner = int((ref[0] - data["0"]).mean().round())
                    assert device == outer + inner, (device, outer, inner)
                    assert reads == 1 + (outer - 1 + 31) // 32 + int(data["2"].item() > 0)
                if f.stem in ("index_with_exit", "guarded_index_with_exit"):
                    data = load_file(input_file)
                    outer = ref[-1].shape[0]
                    inner = int((ref[0] - data["0"]).mean().round())
                    assert device == outer + inner, (device, outer, inner)
                    if f.stem == "index_with_exit":
                        assert reads == int(outer > 1)
                    else:
                        assert 1 <= reads <= outer + 1
                if f.stem == "guarded_index":
                    outer = ref[-1].shape[0]
                    assert device == outer * (outer + 1) // 2 and 1 <= reads <= outer
                if f.stem == "guarded_nested":
                    outer = ref[-1].shape[0]
                    inner = load_file(input_file)["2"].item()
                    assert device == outer * (1 + inner)
                    assert reads == 1 + (outer - 1 + 31) // 32
                if f.stem == "scan":
                    assert device == ref[1].shape[1] and reads == 0 and submits <= 2 + (device + 255) // 256
                key = "gpu_" + f.stem
                report["max_abs"][key] = max(report["max_abs"].get(key, 0.0), check(line, ref))
            report["device_steps"] = sum(row[0] for row in stats)
            report["host_steps"] = sum(row[1] for row in stats)
            report["status_reads"] = sum(row[2] for row in stats)
            report["gpu_cases"] = len(jobs)
            data = d / "operator_inputs.safetensors"
            save_file({"0": x, "1": y}, data)
            report["max_abs"]["gpu_operators"] = check(
                subprocess.check_output([args.gpu_binary, dest, data]), target
            )
        print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
