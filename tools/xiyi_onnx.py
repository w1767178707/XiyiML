"""Convert inference graphs between xiyi-v1 SafeTensors and standard ONNX.

The ONNX dependency is optional. No ONNX Runtime or pickled Python objects are
needed for conversion. Compile control inputs on the host. Lower supported
tensor predicates to XiyiML selection nodes and retain the state after exit.
"""

import argparse
import math
import os
import tempfile
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
import torch

if __package__:
    from .xiyi_graph import Graph, SequenceGraph, _LIMIT, _MATH, _require, _write_archive, load_graph
else:
    from xiyi_graph import Graph, SequenceGraph, _LIMIT, _MATH, _require, _write_archive, load_graph

_TYPES = {T.FLOAT: torch.float32, T.DOUBLE: torch.float64}
_MAX_TRIPS = 256
_UNARY = {"Relu": "relu", "Sigmoid": "sigmoid", "Tanh": "tanh", "Identity": "identity", "Gelu": "gelu"}
_UNARY.update({name.capitalize(): name for name in _MATH})
_BINARY = {
    "Add": "add",
    "Sub": "sub",
    "Mul": "mul",
    "Div": "div",
    "MatMul": "matmul",
    "Min": "minimum",
    "Max": "maximum",
}
_REDUCE = {
    "ReduceSum": "sum",
    "ReduceMean": "mean",
    "ReduceMin": "amin",
    "ReduceMax": "amax",
    "ReduceLogSumExp": "logsumexp",
}


@dataclass(frozen=True)
class _Mask:
    # A comparison represented as a floating slot, true where strictly positive.
    slot: int


@dataclass(frozen=True)
class _Step:
    # A symbolic iteration index, usable in a direct loop-exit comparison.
    test: str = ""


def _axis(d, rank):
    _require(type(d) is int and -rank <= d < rank, "axis outside input rank")
    return d % rank


def _check_data(graph, budget, opset, depth=0):
    # Reject every external reference before calling the checker or decoding a
    # tensor. This includes nested subgraphs and both sides of an If.
    _require(depth <= 16 and not graph.sparse_initializer, "unsupported nested or sparse graph")
    budget[0] -= len(graph.node) + len(graph.initializer)
    _require(budget[0] >= 0, "too many ONNX nodes")

    def check(t):
        _require(
            not t.external_data and t.data_location == T.DEFAULT and not t.HasField("segment"),
            "ONNX tensors must contain inline data",
        )
        empty_axes = t.data_type == T.INT64 and list(t.dims) == [0]
        _require(
            empty_axes or (len(t.dims) <= 32 and all(0 < d <= 32 << 20 for d in t.dims)),
            "invalid initializer shape",
        )
        budget[1] -= math.prod(t.dims)
        _require(budget[1] >= 0, "too many ONNX elements")

    for t in graph.initializer:
        check(t)
    for node in graph.node:
        _require(not node.domain and not node.overload, "custom ONNX domains are unsupported")
        _require(opset >= 21 or node.op_type != "GroupNormalization",
                 "GroupNormalization requires opset 21+ channel-wise scale and bias")
        for a in node.attribute:
            _require(
                not a.ref_attr_name
                and not a.tensors
                and not a.graphs
                and not a.sparse_tensors
                and not a.HasField("sparse_tensor")
            )
            if a.HasField("t"):
                check(a.t)
            if a.HasField("g"):
                _require(node.op_type in ("If", "Loop", "Scan"), "unsupported ONNX subgraph")
                _check_data(a.g, budget, opset, depth + 1)


def _read(path):
    with Path(path).open("rb") as source:
        data = source.read((256 << 20) + 1)
    _require(len(data) <= 256 << 20, "ONNX model too large")
    model = onnx.load_model_from_string(data)
    _require(
        not model.functions
        and not model.training_info
        and len(model.opset_import) == 1
        and not model.opset_import[0].domain
        and 13 <= model.opset_import[0].version <= 24,
        "expected standard inference opset 13–24",
    )
    _check_data(model.graph, [_LIMIT, 32 << 20], model.opset_import[0].version)
    onnx.checker.check_model(model, full_check=True)
    return model.graph


def _trip_count(value):
    _require(
        type(value) is int and 0 <= value <= _MAX_TRIPS,
        f"Loop count must be a Python integer from 0 through {_MAX_TRIPS}",
    )
    return value


class _Compiler:
    def __init__(
        self,
        graph,
        conditions,
        trip_counts,
        scan_lengths=None,
        *,
        runtime=False,
        max_steps=None,
        sequence=False,
    ):
        self.graph = graph
        self.max_steps = max_steps
        self.pending = []
        self.lengths = dict(scan_lengths or {})
        self.runtime = runtime
        self.prefixes = {}
        self.used_lengths = set()
        self.lines, self.weights, self.layers, self.ranks = [], {}, {}, []
        self.weight_count = 0
        self.remaining = _LIMIT
        self.decoded = {}
        self.dtype = None
        self.slots = {}
        self.constants = {}
        for x in graph.input:
            tp = x.type.tensor_type
            rank = len(tp.shape.dim)
            if sequence and tp.elem_type in (T.BOOL, T.INT64):
                _require(rank == 0, "expected scalar control inputs")
                continue
            if tp.elem_type == T.BOOL:
                _require(
                    rank == 0 and x.name in conditions and type(conditions[x.name]) is bool,
                    f"specify a boolean value for control input {x.name}",
                )
                self.constants[x.name] = torch.tensor(conditions[x.name], dtype=torch.bool)
            elif tp.elem_type == T.INT64:
                _require(rank == 0 and x.name in trip_counts, f"missing Loop count for {x.name}")
                self.constants[x.name] = torch.tensor(_trip_count(trip_counts[x.name]), dtype=torch.int64)
            else:
                dtype = _TYPES.get(tp.elem_type)
                _require(
                    dtype and self.dtype in (None, dtype) and rank <= 32, "expected uniform F32 or F64 inputs"
                )
                self.dtype = dtype
                self.slots[x.name] = len(self.ranks)
                self.ranks.append(rank)
        _require(
            not conditions.keys() & trip_counts.keys()
            and conditions.keys() | trip_counts.keys() == self.constants.keys(),
            "unknown control input",
        )
        self.count = len(self.ranks)
        _require(
            self.count and all(_TYPES.get(y.type.tensor_type.elem_type) == self.dtype for y in graph.output),
            "expected floating model inputs and outputs",
        )
        _require(
            not ({t.name for t in graph.initializer} & {x.name for x in graph.input}),
            "overridable initializers cannot be frozen implicitly",
        )
        if sequence:
            self.compile_sequence()
            return
        outputs = self.lower(graph)
        _require(self.used_lengths == self.lengths.keys(), "unknown Scan input")
        self.crops = {}
        # Keep runtime-only guard slots out of portable SafeTensors files.
        for i, slot in enumerate(outputs):
            if slot in self.prefixes:
                fixed, guards = self.prefixes[slot]
                self.crops[i] = (fixed, len(outputs), len(guards))
                outputs += tuple(guards)
        outputs += tuple(self.pending)
        self.program = f"xiyi-v1 {self.count}\n" + "\n".join(
            [*self.lines, "outputs " + " ".join(map(str, outputs))]
        )

    def emit(self, rank, *fields):
        _require(0 <= rank <= 32 and len(self.ranks) < _LIMIT, "graph limits exceeded")
        self.lines.append(" ".join(map(str, fields)))
        self.ranks.append(rank)
        return len(self.ranks) - 1

    def tensor(self, t):
        _require(t.data_type in (*_TYPES, T.INT64, T.BOOL), "unsupported initializer type")
        # Hold the protobuf reference as well, preventing identity reuse while
        # repeated iterations share one immutable copy of the body's weights.
        if id(t) not in self.decoded:
            self.decoded[id(t)] = (t, torch.from_numpy(nh.to_array(t).copy()))
        return self.decoded[id(t)][1]

    def const(self, name, dtype=None):
        t = self.constants.get(name)
        _require(
            isinstance(t, torch.Tensor) and t.dtype == (dtype or self.dtype),
            f"expected a static initializer of matching dtype for {name!r}",
        )
        return t

    def layer(self, op, x, names, config, transpose=False):
        signature = op, tuple(self.const(k) for k in names), config, transpose
        if signature not in self.layers:
            key = self.layers[signature] = f"layer{len(self.layers)}"
            for field, name in zip(("weight", "bias", "running_mean", "running_var"), names):
                value = self.const(name)
                self.weight_count += value.numel()
                _require(self.weight_count <= 32 << 20, "too many weights")
                if op == "conv2d" and field == "weight":
                    if value.ndim == 3:
                        value = value.unsqueeze(2)
                    if transpose:
                        # [Cin, Cout/group, H, W] -> grouped correlation filters.
                        groups = config[3]
                        value = value.reshape(groups, -1, *value.shape[1:]).transpose(1, 2)
                        value = value.flatten(0, 1).flip(-2, -1)
                elif field == "weight" and transpose:
                    value = value.T
                self.weights[f"{key}.{field}"] = value.clone(memory_format=torch.contiguous_format)
        return self.emit(self.ranks[x], op, x, self.layers[signature], *config)

    def scope(self):
        # Charge the lexical capture cost as well as newly emitted nodes.
        self.remaining -= len(self.slots) + len(self.constants)
        _require(self.remaining >= 0, "ONNX control flow scope limit exceeded")
        return self.slots.copy(), self.constants.copy()

    def condition(self, name, *, scalar=True):
        value = self.constants.get(name)
        if isinstance(value, _Mask):
            _require(not scalar or self.ranks[value.slot] == 0, "expected a scalar predicate")
            return value
        _require(
            isinstance(value, torch.Tensor) and value.dtype == torch.bool and value.ndim == 0,
            f"expected a boolean condition for {name!r}",
        )
        return value

    def input_width(self, name, axis):
        # Narrow is exact; ONNX Slice clips to the actual input bounds.
        # Only use a statically known dimension, and guard it in the archive.
        for port in self.graph.input:
            if port.name == name:
                dim = port.type.tensor_type.shape.dim[axis]
                if dim.HasField("dim_value") and 0 < dim.dim_value <= _LIMIT:
                    return dim.dim_value
        raise ValueError(f"need a fixed input dimension for {name!r} at axis {axis}")

    def gather(self, op, args, attrs):
        x = self.slots[args[0]]
        rank = self.ranks[x]
        index = self.const(args[1], torch.int64)
        _require(0 < index.numel() <= _LIMIT // 3, "expected small static gather indices")
        shape = tuple(index.shape)
        if op == "GatherND":
            batch = attrs.pop("batch_dims", 0)
            _require(0 <= batch < min(index.ndim, rank) and 1 <= shape[-1] <= rank - batch)
            for d, width in enumerate(shape[:batch]):
                x = self.emit(rank, "expect_dim", x, d, width)
            shape = shape[:-1]
            coords = (pos[:batch] + tuple(row) for pos, row in
                      zip(product(*map(range, shape)), index.reshape(-1, index.shape[-1]).tolist(), strict=True))
            axis = 0
        elif op == "GatherElements":
            _require(index.ndim == rank)
            d = _axis(attrs.pop("axis", 0), rank)
            coords = (pos[:d] + (value,) + pos[d + 1:] for pos, value in
                      zip(product(*map(range, shape)), index.flatten().tolist(), strict=True))
            axis = 0
        else:
            axis = _axis(attrs.pop("axis", 0), rank)
            coords = ((i,) for i in index.flatten().tolist())
        # Select a shared prefix once, including repeated batch coordinates.
        selected, picked = {}, []
        for coord in coords:
            item = x
            for j, pos in enumerate(coord):
                key = (item, pos)
                if key not in selected:
                    selected[key] = self.emit(rank - j - 1, "select", item, axis, pos)
                item = selected[key]
            picked.append(item)
        for width in reversed(shape):
            picked = [self.stack(picked[i:i + width], axis) for i in range(0, len(picked), width)]
        return picked[0]

    def pad(self, args, attrs):
        x = self.slots[args[0]]
        rank = self.ranks[x]
        axes = list(range(rank))
        if len(args) == 4:
            which = self.const(args[3], torch.int64)
            _require(which.ndim == 1 and 0 < which.numel() <= rank)
            axes = [_axis(d, rank) for d in which.tolist()]
            _require(len(set(axes)) == len(axes), "duplicate Pad axis")
        size = self.const(args[1], torch.int64)
        _require(size.ndim == 1 and size.numel() == 2 * len(axes))
        pairs = [(0, 0)] * rank
        for d, a, b in zip(axes, *size.reshape(2, len(axes)).tolist(), strict=True):
            pairs[rank - d - 1] = (a, b)
        modes = {b"constant": "constant", b"edge": "replicate", b"reflect": "reflect", b"wrap": "circular"}
        mode = modes.get(attrs.pop("mode", b"constant"))
        _require(mode, "unsupported Pad mode")
        fill = 0
        if len(args) >= 3 and args[2]:
            value = self.const(args[2])
            _require(value.ndim == 0 and mode == "constant", "expected a scalar Pad constant")
            fill = value.item()
        while pairs and pairs[-1] == (0, 0):
            pairs.pop()
        if not pairs:
            return x
        if mode != "constant":
            # Torch spatial padding preserves one or two leading axes.
            _require(2 <= rank <= 5 and len(pairs) < rank and len(pairs) <= 3)
            pairs.extend([(0, 0)] * (rank - 2 - len(pairs)))
            _require(all(min(pair) >= 0 for pair in pairs),
                     "nonconstant Pad with cropping needs explicit Slice")
        return self.emit(rank, "pad", x, mode, fill, *(n for pair in pairs for n in pair))

    def resize(self, args, attrs):
        x = self.slots[args[0]]
        rank = self.ranks[x]
        _require(3 <= rank <= 5 and len(args) in (3, 4) and not args[1],
                 "Resize expects one to three spatial axes and no ROI")
        axes = [_axis(i, rank) for i in attrs.pop("axes", range(rank))]
        _require(axes in (list(range(rank)), list(range(2, rank))), "Resize expects spatial or all axes")
        _require(not attrs.pop("antialias", 0) and not attrs.pop("exclude_outside", 0)
                 and attrs.pop("keep_aspect_ratio_policy", b"stretch") == b"stretch")
        attrs.pop("extrapolation_value", None)  # Used only by unsupported tf_crop_and_resize.
        if len(args) == 4:
            sizes = self.const(args[3], torch.int64)
            _require(not args[2] and sizes.shape == (len(axes),), "expected constant Resize sizes")
            size = sizes.tolist()
            if axes[0] == 0:
                for i, n in enumerate(size[:2]):
                    x = self.emit(rank, "expect_dim", x, i, n)
                size = size[2:]
        else:
            scales = self.const(args[2], torch.float32)
            _require(scales.shape == (len(axes),), "expected constant Resize scales")
            if axes[0] == 0:
                _require(scales[:2].tolist() == [1., 1.], "cannot resize batch or channels")
                scales = scales[2:]
            size = []
            for i, scale in enumerate(scales.tolist(), 2):
                width = self.input_width(args[0], i)
                _require(math.isfinite(scale) and scale > 0 and (scale * width).is_integer(),
                         "Resize scales must specify exact integer output sizes")
                x = self.emit(rank, "expect_dim", x, i, width)
                size.append(int(scale * width))
        coord = attrs.pop("coordinate_transformation_mode", b"half_pixel")
        method = attrs.pop("mode", b"nearest")
        nearest = attrs.pop("nearest_mode", b"round_prefer_floor")
        cubic = attrs.pop("cubic_coeff_a", -0.75)
        if method == b"nearest":
            if coord == b"half_pixel" and nearest == b"round_prefer_floor":
                # The two tie policies agree iff the reduced source/target
                # ratio has an odd numerator on every spatial axis.
                for i, n in enumerate(size, 2):
                    width = self.input_width(args[0], i)
                    _require(width // math.gcd(width, n) % 2, "Resize has ambiguous nearest ties")
                    if len(args) == 4:
                        x = self.emit(rank, "expect_dim", x, i, width)
                nearest = b"round_prefer_ceil"
            mode = {(b"asymmetric", b"floor"): "nearest",
                    (b"half_pixel", b"round_prefer_ceil"): "nearest-exact"}.get((coord, nearest))
            _require(mode, "unsupported Resize nearest rounding")
        else:
            _require(coord in (b"half_pixel", b"align_corners")
                     or (coord == b"pytorch_half_pixel" and min(size) > 1),
                     "unsupported Resize coordinate transformation")
            _require(method == b"linear" or (method == b"cubic" and rank == 4 and cubic == -0.75))
            mode = "bicubic" if method == b"cubic" else ("linear", "bilinear", "trilinear")[rank - 3]
        return self.emit(rank, "resize", x, mode, int(coord == b"align_corners"), *size)

    def split(self, args, attrs, outputs):
        x = self.slots[args[0]]
        rank = self.ranks[x]
        axis = _axis(attrs.pop("axis", 0), rank)
        if len(args) == 2:
            sizes = self.const(args[1], torch.int64)
            _require(sizes.ndim == 1 and sizes.numel() == len(outputs))
            sizes = sizes.tolist()
        else:
            width = self.input_width(args[0], axis)
            parts = len(outputs)
            if "num_outputs" in attrs:
                _require(attrs.pop("num_outputs") == parts)
            else:
                _require(width % parts == 0, "equal Split needs divisible axis length")
            part = (width + parts - 1) // parts
            sizes = [part] * (parts - 1) + [width - part * (parts - 1)]
        _require(not attrs and min(sizes) > 0 and sum(sizes) <= _LIMIT, "invalid Split")
        x = self.emit(rank, "expect_dim", x, axis, sum(sizes))
        start = 0
        for dst, size in zip(outputs, sizes, strict=True):
            self.slots[dst] = self.emit(rank, "narrow", x, axis, start, size)
            start += size

    def einsum(self, args, equation):
        # Two matrix factors with an optional common batch prefix. Permit a
        # transposed last pair on either operand, e.g. attention scores.
        _require(len(args) == 2 and all(n in self.slots for n in args), "expected two Einsum inputs")
        a, b = (self.slots[n] for n in args)
        factors, arrow, result = equation.decode("ascii").replace(" ", "").partition("->")
        left, right = factors.split(",")
        _require(arrow and len(result) >= 2, "Einsum needs explicit matrix indices")
        prefix, m, n = result[:-2], result[-2], result[-1]
        _require(left[:-2] == right[:-2] == prefix and len(left) >= 2 and len(right) >= 2)
        if prefix == "...":
            _require(min(self.ranks[a], self.ranks[b]) >= 2)
        else:
            _require(self.ranks[a] == self.ranks[b] == len(result))
        k = left[-1] if left[-2] == m else left[-2]
        labels = ("" if prefix == "..." else prefix) + m + n + k
        _require(labels.isalpha() and len(labels) == len(set(labels)))
        _require(set(left[-2:]) == {m, k} and set(right[-2:]) == {n, k})
        if left[-1] == m:
            rank = self.ranks[a]
            a = self.emit(rank, "transpose", a, rank - 2, rank - 1)
        if right[-1] == k:
            rank = self.ranks[b]
            b = self.emit(rank, "transpose", b, rank - 2, rank - 1)
        return self.emit(max(self.ranks[a], self.ranks[b]), "matmul", a, b)

    def mask_value(self, value, invert=False):
        if not isinstance(value, _Mask):
            return torch.logical_not(value) if invert else value
        x = value.slot
        rank = self.ranks[x]
        one = self.emit(rank, "clamp", x, 1, 1)
        zero = self.emit(rank, "clamp", x, 0, 0)
        return _Mask(self.choose(value, zero, one) if invert else self.choose(value, one, zero))

    def comparison(self, op, left, right):
        if left in self.constants and right in self.constants:
            a, b = self.constants[left], self.constants[right]
            if isinstance(a, _Step) or isinstance(b, _Step):
                if isinstance(b, _Step):
                    a, b = b, a
                    op = {
                        "Less": "Greater",
                        "Greater": "Less",
                        "LessOrEqual": "GreaterOrEqual",
                        "GreaterOrEqual": "LessOrEqual",
                        "Equal": "Equal",
                    }[op]
                _require(
                    not a.test and isinstance(b, torch.Tensor) and b.dtype == torch.int64 and b.ndim == 0,
                    "the loop counter can only be compared to an integer scalar",
                )
                return _Step(f"{op}={b.item()}")
            _require(
                isinstance(a, torch.Tensor)
                and isinstance(b, torch.Tensor)
                and a.ndim == b.ndim == 0
                and a.dtype == b.dtype,
                "expected two scalar constants",
            )
            return {
                "Less": torch.lt,
                "Greater": torch.gt,
                "LessOrEqual": torch.le,
                "GreaterOrEqual": torch.ge,
                "Equal": torch.eq,
            }[op](a, b)
        if op in ("LessOrEqual", "GreaterOrEqual"):
            opposite = "Greater" if op == "LessOrEqual" else "Less"
            return self.mask_value(self.comparison(opposite, left, right), invert=True)
        if op == "Equal":
            difference = self.comparison("Greater", left, right).slot
            magnitude = self.emit(self.ranks[difference], "abs", difference)
            return self.mask_value(_Mask(magnitude), invert=True)
        a, b = (left, right) if op == "Greater" else (right, left)
        if a in self.constants:
            scalar = self.const(a)
            _require(scalar.ndim == 0 and b in self.slots, "expected scalar comparison")
            x = self.slots[b]
            return _Mask(self.emit(self.ranks[x], "affine", x, -1, scalar.item()))
        return _Mask(self.convert("Sub", [a, b], {}))

    def choose(self, predicate, yes, no):
        if isinstance(predicate, _Mask):
            i = predicate.slot
            return self.emit(max(self.ranks[i], self.ranks[yes], self.ranks[no]), "where", i, yes, no)
        return yes if predicate.item() else no

    def logical(self, op, a, b):
        if not isinstance(a, _Mask):
            return b if a.item() == (op == "And") else a
        if not isinstance(b, _Mask):
            return self.logical(op, b, a)
        yes, no = (b.slot, a.slot) if op == "And" else (a.slot, b.slot)
        return _Mask(self.choose(a, yes, no))

    def stack(self, items, axis):
        _require(items, "an empty scan has no materializable device result")
        rank = self.ranks[items[0]] + 1
        axis = _axis(axis, rank)
        _require(all(self.ranks[i] == rank - 1 for i in items), "scan output rank changed")
        slots = [self.emit(rank, "unsqueeze", i, axis) for i in items]
        # A balanced concatenation avoids quadratic copies for long histories.
        while len(slots) > 1:
            slots = [self.emit(rank, "concat", a, b, axis) for a, b in zip(slots[::2], slots[1::2])] + (
                [slots[-1]] if len(slots) % 2 else []
            )
        return slots[0]

    def recurrent_scan(self, g):
        """Lower top-level, single-direction recurrent layers to a reusable Scan."""
        kinds = {"RNN": 1, "GRU": 3, "LSTM": 4}
        if not any(n.op_type in kinds for n in g.node):
            return
        params = {v.name: v for v in g.initializer}
        names = set(params) | {v.name for v in g.input} | {s for n in g.node for s in n.output}
        nodes, added = [], 0
        serial = 0

        def name():
            nonlocal serial
            while True:
                serial += 1
                key = f"xiyi_rec_{serial}"
                if key not in names:
                    return key

        def weight(key):
            _require(key in params, "recurrent layers need static weights")
            v = self.tensor(params[key])
            _require(v.dtype == self.dtype, "inconsistent recurrent weight type")
            return v

        def const(v):
            nonlocal added
            added += v.numel()
            _require(added <= 32 << 20, "too many recurrent parameters")
            key = name()
            g.initializer.append(nh.from_array(v.numpy(), key))
            return key

        def emit(dest, op, *args, **attrs):
            key = name()
            dest.append(h.make_node(op, args, [key], **attrs))
            return key

        for n in g.node:
            kind = n.op_type
            if kind not in kinds:
                nodes.append(n)
                continue
            args = list(n.input) + [""] * (8 - len(n.input))
            a = {v.name: h.get_attribute_value(v) for v in n.attribute}
            size = a.pop("hidden_size")
            direction = a.pop("direction", b"forward")
            defaults = {"RNN": [b"Tanh"], "GRU": [b"Sigmoid", b"Tanh"],
                        "LSTM": [b"Sigmoid", b"Tanh", b"Tanh"]}[kind]
            activations = a.pop("activations", defaults)
            reset = a.pop("linear_before_reset", 0) if kind == "GRU" else 0
            if kind == "LSTM":
                _require(a.pop("input_forget", 0) == 0 and not args[7], "unsupported coupled gates or peepholes")
            _require(not a.pop("layout", 0) and not args[4] and direction in (b"forward", b"reverse"),
                     "expected time-major, single direction, equal-length sequences")
            _require(not a and reset in (0, 1) and
                     (activations == defaults or (kind == "RNN" and activations in ([b"Relu"], [b"Sigmoid"]))),
                     "unsupported recurrent attributes")
            w, r = weight(args[1]), weight(args[2])
            total = size * kinds[kind]
            _require(size > 0 and w.ndim == 3 and w.shape[:2] == (1, total) and r.shape == (1, total, size),
                     "incorrect recurrent weight shape")
            bias = weight(args[3]) if args[3] else None
            _require(bias is None or bias.shape == (1, 2 * total), "incorrect recurrent bias")
            axis = const(torch.tensor([0]))
            initial, zero = [], None
            for slot in args[5:7 if kind == "LSTM" else 6]:
                if slot:
                    initial.append(emit(nodes, "Squeeze", slot, axis))
                else:
                    # Derive the batch size from the first frame, never freeze it.
                    if zero is None:
                        row = emit(nodes, "Gather", args[0], const(torch.tensor(0)), axis=0)
                        row = emit(nodes, "ReduceMean", row, const(torch.tensor([1])), keepdims=1)
                        zero = emit(nodes, "MatMul", row, const(w.new_zeros((1, size))))
                    initial.append(zero)
            body = []
            hidden, cell, frame = name(), name(), name()

            def project(source, matrix, index, base):
                section = slice(index * size, (index + 1) * size)
                inputs = [source, const(matrix[0, section])]
                if bias is not None:
                    inputs.append(const(bias[0, base:][section]))
                return emit(body, "Gemm", *inputs, transB=1)

            def gate(index, op, *, mask=None):
                x = project(frame, w, index, 0)
                source = hidden if mask is None or reset else emit(body, "Mul", hidden, mask)
                y = project(source, r, index, total)
                if mask is not None and reset:
                    y = emit(body, "Mul", y, mask)
                return emit(body, op, emit(body, "Add", x, y))

            if kind == "RNN":
                state = [gate(0, activations[0].decode())]
            elif kind == "GRU":
                z = gate(0, "Sigmoid")
                proposal = gate(2, "Tanh", mask=gate(1, "Sigmoid"))
                complement = emit(body, "Add", emit(body, "Neg", z), const(w.new_tensor(1.)))
                state = [emit(body, "Add", emit(body, "Mul", complement, proposal), emit(body, "Mul", z, hidden))]
            else:
                i, o, f = (gate(j, "Sigmoid") for j in range(3))
                c = emit(body, "Add", emit(body, "Mul", f, cell), emit(body, "Mul", i, gate(3, "Tanh")))
                state = [emit(body, "Mul", o, emit(body, "Tanh", c)), c]

            def port(key, width=size):
                return h.make_tensor_value_info(key, params[args[1]].data_type, [None, width])

            history = bool(n.output[0])
            outputs = state + ([emit(body, "Identity", state[0])] if history else [])
            ins = [port(hidden)] + ([port(cell)] if kind == "LSTM" else []) + [port(frame, w.shape[2])]
            step = h.make_graph(body, kind, ins, [port(key) for key in outputs])
            out = [name() for _ in outputs]
            rev = int(direction == b"reverse")
            attrs = {"scan_output_directions": [rev]} if history else {}
            nodes.append(h.make_node("Scan", [*initial, args[0]], out, body=step, num_scan_inputs=1,
                                     scan_input_directions=[rev], **attrs))
            for j, key in enumerate(n.output):
                if key:
                    dim = axis if j else const(torch.tensor([1]))
                    nodes.append(h.make_node("Unsqueeze", [out[j - 1], dim], [key]))
        del g.node[:]
        g.node.extend(nodes)

    @staticmethod
    def fold_optional_loops(graph):
        """Lower If(Loop(...), identity states) to a gated Loop.

        An inactive Loop returns its initial states and spends zero steps.
        Requiring an exact bypass avoids evaluating unselected branch work.
        """
        for node in graph.node:
            for attr in node.attribute:
                if attr.HasField("g"):
                    _Compiler.fold_optional_loops(attr.g)
            if node.op_type != "If":
                continue
            branches = {a.name: a.g for a in node.attribute}
            yes, no = branches["then_branch"], branches["else_branch"]
            if any(g.initializer or g.input for g in (yes, no)) or len(yes.node) != 1:
                continue
            loop = yes.node[0]
            if loop.op_type != "Loop" or loop.input[1]:
                continue
            states = list(loop.input[2:])
            if len(states) != len(node.output) or list(loop.output) != [v.name for v in yes.output]:
                continue
            if len(no.node) != len(states) or any(n.op_type != "Identity" for n in no.node):
                continue
            bypass = {n.output[0]: n.input[0] for n in no.node}
            if states != [bypass.get(v.name) for v in no.output]:
                continue
            loop.input[1] = node.input[0]
            loop.output[:] = node.output
            node.CopyFrom(loop)

    def compile_sequence(self):
        """Compile recurrent nodes recursively, without specializing trip counts."""
        g = self.graph
        self.fold_optional_loops(g)
        self.recurrent_scan(g)
        loops = [n for n in g.node if n.op_type in ("Loop", "Scan")]
        _require(loops, "sequence export needs at least one Loop or Scan")
        nested = len(loops) > 1 or any(
            n.op_type in ("Loop", "Scan")
            for node in loops for attr in node.attribute if attr.name == "body" for n in attr.g.node
        )
        types = {x.name: x.type.tensor_type for x in g.input}
        controls = {name: i for i, name in enumerate(types) if name not in self.slots}
        self.sequence_controls = controls
        self.used_controls = set()
        self.sequence_version = "xiyi-seq-v2" if nested else "xiyi-seq-v1"
        self.stage_weights = {}
        symbols = {}
        records = []

        def shape(t):
            _require(_TYPES.get(t.elem_type) == self.dtype and t.HasField("shape"), "missing floating shape")
            parts = []
            for dim in t.shape.dim:
                if dim.HasField("dim_value"):
                    parts.append(str(dim.dim_value))
                elif dim.dim_param:
                    parts.append("$" + str(symbols.setdefault(dim.dim_param, len(symbols))))
                else:
                    parts.append("?")
            return " ".join(parts)

        for name, t in types.items():
            records.append(
                {T.BOOL: "bool", T.INT64: "count"}[t.elem_type]
                if name in controls
                else f"input {shape(t)}".rstrip()
            )

        self.program, _ = self.sequence_stage(g, 0, False, "", records, shape, 0)
        _require(self.used_controls == controls.keys(), "unused control inputs")
        self.weights = self.stage_weights

    def sequence_stage(self, g, start, outer_loop, prefix, records, shape, depth):
        _require(depth <= 16, "too many nested or chained sequence stages")

        def save(path, slots):
            self.stage_weights.update({path + k: v for k, v in self.weights.items()})
            return f"xiyi-v1 {self.count}\n" + "\n".join(
                [*self.lines, "outputs " + " ".join(map(str, slots))]
            )

        loops = ((i, n) for i, n in enumerate(g.node) if i >= start and n.op_type in ("Loop", "Scan"))
        index, op = next(loops, (None, None))
        if op is None:
            results = self.lower(g, start=start, loop=outer_loop)
            specs = g.output[int(outer_loop):]
            _require(all(self.ranks[i] == len(spec.type.tensor_type.shape.dim)
                         for i, spec in zip(results, specs, strict=True)), "inconsistent sequence rank")
            test = "always"
            if outer_loop:
                name = g.output[0].name
                value = self.constants.get(name)
                if isinstance(value, _Step):
                    _require(value.test, "expected a comparison of the loop counter")
                    test = value.test
                else:
                    predicate = self.condition(name)
                    if isinstance(predicate, _Mask):
                        test = "positive"
                        results += (predicate.slot,)
                    elif not predicate.item():
                        test = "never"
            return save(prefix, results), test
        attributes = {a.name: h.get_attribute_value(a) for a in op.attribute}
        body = attributes.pop("body")
        scan = op.op_type == "Scan"
        streams = attributes.pop("num_scan_inputs") if scan else 0
        refs = list(op.input if scan else op.input[2:])
        states = len(refs) - streams
        outputs = list(op.output)
        history = len(outputs) - states
        _require(
            len(op.input) == len(body.input)
            and len(outputs) + int(not scan) == len(body.output)
            and states >= 0
            and history >= 0
            and refs
            and (not scan or streams > 0),
            "invalid recurrent signature",
        )

        def vector(key, n):
            v = attributes.pop("scan_" + key, [0] * n)
            _require(len(v) == n and ("directions" not in key or all(d in (0, 1) for d in v)))
            return v

        def captures(graph, start=0):
            names = {o.name for o in graph.output}
            for n in graph.node[start:]:
                names.update(n.input)
                for attr in n.attribute:
                    if attr.HasField("g"):
                        names |= captures(attr.g)
            return names

        # Prefix outputs are the recurrent arguments followed by references
        # captured by either the body or the suffix.
        self.lower(g, start=start, end=index, outputs=[])
        extra = sorted(self.slots.keys() & (captures(body) | captures(g, index + 1)))
        refs += extra
        _require(all(n in self.slots for n in refs), "expected floating state and sequence arguments")
        ranks = {name: self.ranks[self.slots[name]] for name in refs}
        captures_rank = [ranks[n] for n in extra]
        ins = vector("input_axes", streams)
        backwards = vector("input_directions", streams)
        in_ranks = []
        for i, name in enumerate(refs[: states + streams]):
            rank = ranks[name]
            if i >= states:
                j = i - states
                records.append(f"stream {_axis(ins[j], rank)} {backwards[j]}")
                rank -= 1
            in_ranks.append(rank)
        out_axes = vector("output_axes", history)
        reverse = vector("output_directions", history)
        _require(not attributes)
        specs = list(body.output[int(not scan) :])
        out_ranks = []
        for i, spec in enumerate(specs):
            t = spec.type.tensor_type
            dims = shape(t)
            rank = len(t.shape.dim)
            if i < states:
                _require(rank == in_ranks[i], "recurrent state rank changed")
            else:
                rank += 1
                j = i - states
                records.append(f"history {_axis(out_axes[j], rank)} {reverse[j]} {dims}".rstrip())
            out_ranks.append(rank)

        prefix_slots = [self.slots[n] for n in refs]
        gated = not scan and isinstance(self.constants.get(op.input[1]), _Mask)
        if gated:
            prefix_slots.append(self.condition(op.input[1]).slot)
        before = save(prefix + "before.", prefix_slots)
        constants = self.constants.copy()

        def stage(names, dims):
            self.slots = {name: i for i, name in enumerate([*names, *extra])}
            self.ranks = [*dims, *captures_rank]
            self.count = len(self.ranks)
            _require(len(self.slots) == self.count, "ambiguous captured name")
            self.constants = constants.copy()
            self.lines, self.layers, self.weights = [], {}, {}

        def control(name, kind, default):
            if not name:
                return default
            if name in self.sequence_controls:
                index = self.sequence_controls[name]
                _require(self.graph.input[index].type.tensor_type.elem_type == kind, "incorrect control type")
                self.used_controls.add(name)
                return "*" if self.sequence_version == "xiyi-seq-v1" else f"@{index}"
            value = self.constants.get(name)
            if kind == T.INT64 and isinstance(value, _Step) and not value.test:
                _require(outer_loop, "expected outer Loop iteration")
                return "index"
            t = self.const(name, torch.int64 if kind == T.INT64 else torch.bool)
            _require(t.ndim == 0 and t.item() >= 0, "invalid control initializer")
            return str(int(t.item()))

        count, active = "scan", "1"
        if not scan:
            count = control(op.input[0], T.INT64, "while")
            active = "predicate" if gated else control(op.input[1], T.BOOL, "1")

        stage([x.name for x in body.input[int(not scan) * 2 :]], in_ranks)
        self.constants = {n: v for n, v in constants.items() if isinstance(v, torch.Tensor)}
        if not scan:
            self.constants[body.input[0].name] = _Step()
            self.constants[body.input[1].name] = torch.tensor(True)
        step, test = self.sequence_stage(body, 0, not scan, prefix + "step.", [], shape, depth + 1)
        stage(outputs, out_ranks)
        self.constants = {n: v for n, v in constants.items() if not isinstance(v, _Mask)}
        after, outer_test = self.sequence_stage(
            g, index + 1, outer_loop, prefix + "after.", [], shape, depth + 1
        )
        dtype = "f32" if self.dtype == torch.float32 else "f64"
        header = f"{self.sequence_version} {dtype} {states} {count} {active} {test}"
        return "\n---\n".join(["\n".join([header, *records]), before, step, after]), outer_test

    def unroll(self, node, body, *, root):
        inputs = node.input
        _require(len(inputs) >= 3, "Loop needs carried tensors")
        carried = len(inputs) - 2
        _require(
            len(inputs) == len(body.input)
            and len(body.output) == len(node.output) + 1
            and len(node.output) >= carried,
            "inconsistent Loop signature",
        )
        if inputs[0]:
            count = self.const(inputs[0], torch.int64)
            _require(count.ndim == 0, "scalar Loop count required")
            n = _trip_count(count.item())
        else:
            _require(
                root and self.runtime and inputs[1] and self.max_steps is not None,
                "a while-style Loop needs OnnxProgram(..., max_steps=...)",
            )
            n = self.max_steps
        active = self.condition(inputs[1]) if inputs[1] else torch.tensor(True)
        _require(all(name in self.slots for name in inputs[2:]), "expected floating Loop states")
        states = tuple(self.slots[name] for name in inputs[2:])
        outer_slots, outer_constants = self.slots, self.constants
        histories = [[] for _ in node.output[carried:]]
        fixed, guards = 0, []
        empty = n == 0 or (not isinstance(active, _Mask) and not active.item())
        if histories and empty:
            _require(self.runtime and root, "zero-length Loop scan requires OnnxProgram")
            # Infer the shape of an empty history using the statically typed body.
            n = 1
        for step in range(n):
            if not empty and not isinstance(active, _Mask) and not active.item():
                break
            self.slots, self.constants = outer_slots, outer_constants
            self.slots, self.constants = self.scope()
            self.constants[body.input[0].name] = torch.tensor(step, dtype=torch.int64)
            self.constants[body.input[1].name] = torch.tensor(True)
            for spec, slot in zip(body.input[2:], states, strict=True):
                self.slots[spec.name] = slot
            result = self.lower(body, loop=True)
            if isinstance(active, _Mask):
                for arg, out in zip(body.input[2:], body.output[1 : 1 + carried], strict=True):
                    shape = arg.type.tensor_type.shape
                    _require(
                        shape == out.type.tensor_type.shape
                        and all(d.HasField("dim_value") or d.dim_param for d in shape.dim),
                        "a data-dependent Loop needs stable state shapes",
                    )
            if not empty:
                states = tuple(
                    self.choose(active, new, old) for new, old in zip(result[:carried], states, strict=True)
                )
            for values, slot in zip(histories, result[carried:], strict=True):
                values.append(slot)
            if isinstance(active, _Mask):
                guards.append(active.slot)
            elif not empty:
                fixed += 1
            # Latch the first false condition, even if later unrolled steps would restart.
            active = self.logical("And", active, self.condition(body.output[0].name))
        if not inputs[0]:
            if isinstance(active, _Mask):
                self.pending.append(active.slot)
            else:
                _require(not active.item(), "Loop still active at max_steps")
        self.slots, self.constants = outer_slots, outer_constants
        self.slots.update(zip(node.output[:carried], states, strict=True))
        for name, items in zip(node.output[carried:], histories, strict=True):
            slot = self.slots[name] = self.stack(items, 0)
            if guards or empty:
                _require(
                    self.runtime
                    and root
                    and name in {v.name for v in self.graph.output}
                    and all(name not in n.input for n in self.graph.node),
                    "a variable-length Loop scan must be a terminal OnnxProgram result",
                )
                self.prefixes[slot] = fixed, guards

    def scan(self, node, attrs):
        body = attrs.pop("body")
        streams = attrs.pop("num_scan_inputs")
        carried = len(node.input) - streams
        _require(
            streams > 0
            and carried >= 0
            and len(body.input) == len(node.input)
            and len(body.output) == len(node.output)
            and len(node.output) >= carried,
            "inconsistent Scan signature",
        )
        _require(all(name in self.slots for name in node.input), "Scan needs floating input tensors")
        histories = [[] for _ in node.output[carried:]]

        def vector(key, n):
            values = attrs.pop("scan_" + key, [0] * n)
            _require(
                len(values) == n and ("directions" not in key or all(i in (0, 1) for i in values)),
                "invalid Scan axes or directions",
            )
            return values

        axes = vector("input_axes", streams)
        reverse = vector("input_directions", streams)
        out_axes = vector("output_axes", len(histories))
        out_reverse = vector("output_directions", len(histories))
        _require(not attrs, "unsupported Scan attributes")
        specs = {v.name: v.type.tensor_type for v in self.graph.input}
        series, n = [], None
        for name, axis, back in zip(node.input[carried:], axes, reverse, strict=True):
            x = self.slots[name]
            rank = self.ranks[x]
            axis = _axis(axis, rank)
            spec = specs.get(name)
            declared = spec.shape.dim[axis] if spec is not None else None
            length = declared.dim_value if declared is not None and declared.HasField("dim_value") else None
            if name in self.lengths:
                self.used_lengths.add(name)
                requested = self.lengths[name]
                _require(length in (None, requested), "fixed Scan length mismatch")
                length = requested
            _require(
                type(length) is int and 0 < length <= _MAX_TRIPS and n in (None, length),
                f"specify equal positive Scan lengths up to {_MAX_TRIPS} for {name!r}",
            )
            n = length
            series.append((self.emit(rank, "expect_dim", x, axis, n), axis, back))
        states = [self.slots[name] for name in node.input[:carried]]
        outer_slots, outer_constants = self.slots, self.constants
        for step in range(n):
            self.slots, self.constants = outer_slots, outer_constants
            self.slots, self.constants = self.scope()
            slices = [
                self.emit(self.ranks[x] - 1, "select", x, d, n - 1 - step if back else step)
                for x, d, back in series
            ]
            self.slots.update(zip((v.name for v in body.input), [*states, *slices], strict=True))
            result = self.lower(body)
            states = result[:carried]
            for values, y in zip(histories, result[carried:], strict=True):
                values.append(y)
        self.slots, self.constants = outer_slots, outer_constants
        self.slots.update(zip(node.output[:carried], states, strict=True))
        for name, values, d, back in zip(
            node.output[carried:], histories, out_axes, out_reverse, strict=True
        ):
            self.slots[name] = self.stack(values[::-1] if back else values, d)

    def branch(self, graph):
        _require(not graph.input, "unexpected If branch arguments")
        slots, constants = self.slots, self.constants
        self.slots, self.constants = self.scope()
        result = self.lower(graph)
        self.slots, self.constants = slots, constants
        return result

    def lower(self, graph, loop=False, *, start=0, end=None, outputs=None):
        self.remaining -= 1 + len(graph.node) + len(graph.initializer) + len(graph.input)
        _require(self.remaining >= 0, "ONNX control flow expansion limit exceeded")
        for t in graph.initializer:
            self.constants[t.name] = self.tensor(t)
        uses = Counter(i for n in graph.node for i in n.input)
        uses.update(o.name for o in graph.output)
        # A nested branch can also reference a parent matrix before a bias add.
        allow_fuse = all(n.op_type not in ("If", "Loop", "Scan") for n in graph.node)
        skip = False
        for idx, node in enumerate(graph.node):
            if idx < start or (end is not None and idx >= end):
                continue
            if skip:
                skip = False
                continue
            attrs = {a.name: h.get_attribute_value(a) for a in node.attribute}
            op = node.op_type
            if op == "Loop":
                self.unroll(node, attrs["body"], root=graph is self.graph)
                continue
            if op == "Scan":
                self.scan(node, attrs)
                continue
            args = list(node.input)
            while args and not args[-1]:
                args.pop()
            if op == "If":
                cond = self.condition(args[0])
                if isinstance(cond, _Mask):
                    yes, no = attrs["then_branch"], attrs["else_branch"]
                    for a, b in zip(yes.output, no.output, strict=True):
                        sa, sb = a.type.tensor_type.shape, b.type.tensor_type.shape
                        _require(
                            sa == sb and all(d.HasField("dim_value") or d.dim_param for d in sa.dim),
                            "data-dependent If needs matching, specified result shapes",
                        )
                    result = [
                        self.choose(cond, a, b)
                        for a, b in zip(self.branch(yes), self.branch(no), strict=True)
                    ]
                else:
                    result = self.branch(attrs["then_branch" if cond.item() else "else_branch"])
                _require(len(result) == len(node.output), "If result count differs")
                self.slots.update(zip(node.output, result))
                continue
            if op == "Split":
                _require(args[0] in self.slots, "expected floating Split input")
                self.split(args, attrs, node.output)
                continue
            _require(len(node.output) == 1, f"{op} with multiple outputs is unsupported")
            dst = node.output[0]
            if op in ("Less", "Greater", "LessOrEqual", "GreaterOrEqual", "Equal"):
                self.constants[dst] = self.comparison(op, *args)
                continue
            if op == "Not":
                self.constants[dst] = self.mask_value(self.condition(args[0], scalar=False), invert=True)
                continue
            if op == "Xor":
                a, b = (self.condition(v, scalar=False) for v in args)
                if isinstance(a, _Mask) and isinstance(b, _Mask):
                    result = _Mask(self.choose(a, self.mask_value(b, invert=True).slot, b.slot))
                else:
                    if isinstance(a, _Mask):
                        a, b = b, a
                    result = self.mask_value(b, invert=True) if a.item() else b
                self.constants[dst] = result
                continue
            if op == "Cast" and isinstance(self.constants.get(args[0]), _Mask):
                _require(_TYPES.get(attrs["to"]) == self.dtype, "expected cast to model precision")
                self.slots[dst] = self.mask_value(self.constants[args[0]]).slot
                continue
            if op in ("And", "Or"):
                self.constants[dst] = self.logical(op, *(self.condition(a, scalar=False) for a in args))
                continue
            if op == "Where":
                _require(all(name in self.slots for name in args[1:]), "Where expects floating branches")
                cond = self.condition(args[0], scalar=False)
                _require(isinstance(cond, _Mask), "Where requires a tensor comparison")
                self.slots[dst] = self.choose(cond, self.slots[args[1]], self.slots[args[2]])
                continue
            if op == "Identity" and args[0] in self.constants:
                self.constants[dst] = self.constants[args[0]]
                continue
            if op == "Constant":
                _require(set(attrs) == {"value"}, "expected a dense tensor constant")
                self.constants[dst] = self.tensor(attrs["value"])
                continue
            if (
                allow_fuse
                and op == "MatMul"
                and args[1] in self.constants
                and uses[dst] == 1
                and idx + 1 < len(graph.node)
            ):
                add = graph.node[idx + 1]
                if add.op_type == "Add" and dst in add.input:
                    other = add.input[1 - list(add.input).index(dst)]
                    if other in self.constants and self.constants[other].ndim == 1:
                        args.append(other)
                        dst = add.output[0]
                        skip = True
            self.slots[dst] = self.convert(op, args, attrs)
            _require(not attrs, f"unhandled {op} attributes {list(attrs)}")
        if outputs is None:
            outputs = [o.name for o in (graph.output[1:] if loop else graph.output)]
        _require(all(o in self.slots for o in outputs), "expected tensor outputs")
        return tuple(self.slots[o] for o in outputs)

    def convert(self, op, args, a):
        if op in ("Add", "Mul") and args[0] in self.constants:
            args.reverse()
        _require(args and args[0] in self.slots, f"{op} needs a graph input")
        x = self.slots[args[0]]
        rank = self.ranks[x]
        if op in _UNARY:
            if op == "Gelu":
                _require(a.pop("approximate", b"none") == b"none", "approximate Gelu is unsupported")
            return self.emit(rank, _UNARY[op], x)
        if op in ("Cast", "CastLike"):
            if op == "Cast":
                target = _TYPES.get(a.pop("to"))
            else:
                target = (self.dtype if args[1] in self.slots
                          else getattr(self.constants.get(args[1]), "dtype", None))
            _require(target == self.dtype, "floating graph casts must preserve model precision")
            # Saturation and rounding apply only when converting to low precision.
            a.pop("saturate", None)
            a.pop("round_mode", None)
            return self.emit(rank, "identity", x)
        if op == "Dropout":
            if len(args) == 3:
                _require(not self.const(args[2], torch.bool).item(), "training Dropout is unsupported")
            a.pop("seed", None)
            return self.emit(rank, "identity", x)
        if op == "Gemm" or (op == "MatMul" and args[1] in self.constants):
            if op == "Gemm":
                _require(
                    rank == 2
                    and a.pop("alpha", 1.0) == 1.0
                    and a.pop("beta", 1.0) == 1.0
                    and not a.pop("transA", 0),
                    "expected an unscaled linear projection",
                )
            transpose = not a.pop("transB", 0)
            w = self.const(args[1])
            _require(rank >= 1 and w.ndim == 2, "expected matrix projection")
            width, out = w.shape if transpose else w.T.shape
            return self.layer("linear", x, tuple(args[1:]), (width, out, int(len(args) == 3)), transpose)
        if op == "GlobalLpPool":
            _require(rank >= 3, "GlobalLpPool requires one or more spatial axes")
            p, x = self.lp_terms(rank, x, a)
            for axis in range(rank - 1, 1, -1):
                x = self.emit(rank, "sum", x, axis, 1)
            return self.lp_root(rank, x, p)
        if op in ("Conv", "ConvTranspose", "AveragePool", "MaxPool", "LpPool"):
            return self.spatial(op, args, a)
        if op == "LRN":
            size = a.pop("size")
            _require(rank == 4 and 1 <= size <= 129 and size % 2 == 1, "expected NCHW and odd LRN size up to 129")
            # Channel windows become width windows. Count the padded zeros
            # in the divisor even at the first and last channel.
            y = self.emit(4, "transpose", self.emit(4, "mul", x, x), 1, 3)
            y = self.emit(4, "avg_pool2d", y, 1, size, 1, 1, 0, size // 2, 1)
            y = self.emit(4, "affine", y, a.pop("alpha", 1e-4), a.pop("bias", 1.0))
            y = self.emit(4, "powf", y, a.pop("beta", 0.75))
            return self.emit(4, "div", x, self.emit(4, "transpose", y, 1, 3))
        if op == "ReverseSequence":
            return self.reverse_sequence(args, a)
        if op in ("GroupNormalization", "InstanceNormalization"):
            scale, bias = (self.const(name) for name in args[1:])
            _require(rank >= 3 and scale.ndim == 1 and bias.shape == scale.shape,
                     "normalization expects [N,C,...] and channel vectors")
            groups = scale.numel()
            if op == "GroupNormalization":
                _require(self.dtype == torch.float32 and a.pop("stash_type", T.FLOAT) == T.FLOAT,
                         "GroupNormalization needs F32 input and accumulation")
                groups = a.pop("num_groups")
            return self.layer("group_norm", x, tuple(args[1:]), (groups, a.pop("epsilon", 1e-5)))
        if op == "Pad":
            return self.pad(args, a)
        if op == "Trilu":
            _require(rank >= 2)
            diagonal = 0
            if len(args) > 1:
                k = self.const(args[1], torch.int64)
                _require(k.ndim == 0)
                diagonal = k.item()
            upper = a.pop("upper", 1)
            _require(upper in (0, 1))
            return self.emit(rank, "triu" if upper else "tril", x, diagonal)
        if op == "Resize":
            return self.resize(args, a)
        if op in ("DepthToSpace", "SpaceToDepth"):
            block = a.pop("blocksize")
            _require(rank == 4 and 0 < block <= _LIMIT, "expected NCHW and positive blocksize")
            c, h, w = (self.input_width(args[0], i) for i in (1, 2, 3))
            for i, size in enumerate((c, h, w), 1):
                x = self.emit(4, "expect_dim", x, i, size)
            if op == "SpaceToDepth":
                _require(h % block == w % block == 0, "spatial dimensions must divide into blocks")
                shape = (c, h // block, block, w // block, block)
                perm = (0, 3, 5, 1, 2, 4)
                result = (c * block * block, h // block, w // block)
            else:
                mode = a.pop("mode", b"DCR")
                _require(mode in (b"DCR", b"CRD") and c % (block * block) == 0,
                         "invalid DepthToSpace mode or channels")
                out = c // (block * block)
                if mode == b"DCR":
                    shape, perm = (block, block, out, h, w), (0, 3, 4, 1, 5, 2)
                else:
                    shape, perm = (out, block, block, h, w), (0, 1, 4, 2, 5, 3)
                result = (out, h * block, w * block)
            x = self.emit(6, "reshape", x, -1, *shape)
            x = self.emit(6, "permute", x, *perm)
            return self.emit(4, "reshape", x, -1, *result)
        if op in ("LayerNormalization", "RMSNormalization"):
            axis = _axis(a.pop("axis", -1), rank)
            _require(self.dtype == torch.float32 and a.pop("stash_type", T.FLOAT) == T.FLOAT,
                     "ONNX normalization needs F32 input and accumulation")
            eps = a.pop("epsilon", 1e-5)
            rms = op == "RMSNormalization"
            _require(len(args) == 2 or (len(args) == 3 and not rms))
            _require(self.const(args[1]).ndim == rank - axis, "expected a full trailing normalization scale")
            return self.layer("rms_norm" if rms else "layer_norm", x, tuple(args[1:]), (int(len(args) == 3), eps))
        if op == "MeanVarianceNormalization":
            axes = [_axis(i, rank) for i in a.pop("axes", [0, 2, 3])]
            _require(axes and len(set(axes)) == len(axes), "expected distinct normalization axes")

            def average(v):
                for i in axes:
                    v = self.emit(rank, "mean", v, i, 1)
                return v

            center = self.emit(rank, "sub", x, average(x))
            variance = average(self.emit(rank, "mul", center, center))
            divisor = self.emit(rank, "affine", self.emit(rank, "sqrt", variance), 1, 1e-9)
            return self.emit(rank, "div", center, divisor)
        if op == "BatchNormalization":
            _require(2 <= rank <= 4 and not a.pop("training_mode", 0), "expected frozen channel normalization")
            a.pop("momentum", None)
            for d in range(rank, 4):
                x = self.emit(d + 1, "unsqueeze", x, d)
            x = self.layer(
                "batch_norm2d", x, tuple(args[1:]), (self.const(args[1]).numel(), a.pop("epsilon", 1e-5))
            )
            for d in reversed(range(rank, 4)):
                x = self.emit(d, "squeeze", x, d)
            return x
        if op in ("Softplus", "Mish"):
            # Stable across the floating range. Never evaluate exp(large positive).
            # Use x itself at zero to retain Softplus' derivative of 1/2.
            z = self.emit(rank, "where", x, self.emit(rank, "neg", x), x)
            v = self.emit(rank, "affine", self.emit(rank, "exp", z), 1, 1)
            y = self.emit(rank, "add", self.emit(rank, "log", v), self.emit(rank, "relu", x))
            return self.emit(rank, "mul", x, self.emit(rank, "tanh", y)) if op == "Mish" else y
        if op == "Softsign":
            divisor = self.emit(rank, "affine", self.emit(rank, "abs", x), 1, 1)
            return self.emit(rank, "div", x, divisor)
        if op in ("Elu", "Selu", "Celu"):
            alpha = a.pop("alpha", 1.6732631921768188 if op == "Selu" else 1.0)
            _require(op != "Celu" or alpha > 0, "Celu needs positive alpha")
            scale = 1.0 / alpha if op == "Celu" else 1.0
            neg = self.emit(rank, "where", x, self.emit(rank, "clamp", x, 0, 0), x)
            z = self.emit(rank, "exp", self.emit(rank, "affine", neg, scale, 0))
            neg = self.emit(rank, "affine", z, alpha, -alpha)
            y = self.emit(rank, "where", x, x, neg)
            if op == "Selu":
                y = self.emit(rank, "affine", y, a.pop("gamma", 1.0507010221481323), 0)
            return y
        if op == "ThresholdedRelu":
            mask = self.emit(rank, "affine", x, 1, -a.pop("alpha", 1.0))
            return self.emit(rank, "where", mask, x, self.emit(rank, "clamp", x, 0, 0))
        if op == "Shrink":
            bias, threshold = a.pop("bias", 0.0), a.pop("lambd", 0.5)
            _require(threshold >= 0, "Shrink needs non-negative lambd")
            v = self.emit(rank, "abs", x)
            mask = self.emit(rank, "affine", v, 1, -threshold)
            shifted = self.emit(rank, "mul", self.emit(rank, "sign", x), self.emit(rank, "affine", v, 1, -bias))
            return self.emit(rank, "where", mask, shifted, self.emit(rank, "clamp", x, 0, 0))
        if op == "PRelu":
            y = self.convert("Mul", args, {})
            _require(self.ranks[y] == rank, "PRelu slope rank exceeds input rank")
            return self.emit(rank, "where", x, x, y)
        if op == "LpNormalization":
            p = a.pop("p", 2)
            _require(p in (1, 2), "LpNormalization supports only L1 or L2")
            axis = _axis(a.pop("axis", -1), rank)
            norm = self.emit(rank, "abs", x) if p == 1 else self.emit(rank, "mul", x, x)
            norm = self.emit(rank, "sum", norm, axis, 1)
            if p == 2:
                norm = self.emit(rank, "sqrt", norm)
            one = self.emit(rank, "affine", norm, 0, 1)
            return self.emit(rank, "div", x, self.emit(rank, "where", norm, norm, one))
        if op in ("HardSigmoid", "HardSwish"):
            alpha, beta = (a.pop("alpha", 0.2), a.pop("beta", 0.5)) if op == "HardSigmoid" else (1 / 6, 0.5)
            y = self.emit(rank, "affine", x, alpha, beta)
            y = self.emit(rank, "clamp", y, 0, 1)
            return self.emit(rank, "mul", x, y) if op == "HardSwish" else y
        if op == "LeakyRelu":
            negative = self.emit(rank, "affine", x, a.pop("alpha", 0.01), 0)
            return self.emit(rank, "where", x, x, negative)
        if op == "Clip":
            _require(len(args) == 3 and all(args), "Clip requires both scalar bounds")
            lo, hi = [self.const(name) for name in args[1:]]
            _require(lo.ndim == hi.ndim == 0 and lo.item() <= hi.item(), "invalid Clip bounds")
            return self.emit(rank, "clamp", x, lo.item(), hi.item())
        if op == "Pow":
            power = self.constants.get(args[1])
            _require(
                isinstance(power, torch.Tensor)
                and power.ndim == 0
                and power.dtype in (*_TYPES.values(), torch.int64),
                "expected a scalar exponent",
            )
            exponent = float(power.item())
            _require(exponent == power.item(), "inexact exponent")
            return self.emit(rank, "powf", x, exponent)
        if op in ("Min", "Max", "Sum", "Mean"):
            for name in args[1:]:
                _require(name in self.slots, "expected floating operands")
                y = self.slots[name]
                rank = max(rank, self.ranks[y])
                x = self.emit(rank, _BINARY.get(op, "add"), x, y)
            return self.emit(rank, "affine", x, 1 / len(args), 0) if op == "Mean" else x
        if op in _BINARY:
            if args[1] not in self.slots:
                value = self.const(args[1])
                _require(value.ndim == 0 and op in ("Add", "Sub", "Mul", "Div"), "expected a floating scalar")
                v = value.item()
                _require(op != "Div" or v != 0, "invalid division")
                factor, shift = {"Add": (1, v), "Sub": (1, -v), "Mul": (v, 0)}.get(op, (None, 0))
                return self.emit(rank, "affine", x, 1 / v if op == "Div" else factor, shift)
            y = self.slots[args[1]]
            r = self.ranks[y]
            out = max(rank, r)
            if op == "MatMul":
                _require(rank and r, "MatMul requires rank >= 1")
                out = max(2, rank, r) - (rank == 1) - (r == 1)
            return self.emit(out, _BINARY[op], x, y)
        if op in ("Softmax", "LogSoftmax"):
            return self.emit(
                rank, "softmax" if op == "Softmax" else "log_softmax", x, _axis(a.pop("axis", -1), rank)
            )
        if op in ("Squeeze", "Unsqueeze"):
            _require(len(args) == 2, "explicit axes required")
            dims = self.const(args[1], torch.int64)
            _require(dims.ndim == 1 and dims.numel() <= 32, "invalid squeeze axes")
            out = rank + (1 if op == "Unsqueeze" else -1) * dims.numel()
            axes = [_axis(d, max(rank, out)) for d in dims.tolist()]
            _require(len(set(axes)) == len(axes), "duplicate squeeze axis")
            for d in sorted(axes, reverse=op == "Squeeze"):
                if op == "Squeeze":
                    x = self.emit(rank, "expect_dim", x, d, 1)
                rank += 1 if op == "Unsqueeze" else -1
                x = self.emit(rank, op.lower(), x, d)
            return x
        if op in ("Tile", "Expand"):
            dims = self.const(args[1], torch.int64)
            _require(dims.ndim == 1 and 1 <= dims.numel() <= 32)
            dims = dims.tolist()
            _require(min(dims) > 0, "expected nonempty dimensions")
            if op == "Tile":
                _require(len(dims) == rank and math.prod(dims) <= _LIMIT)
            else:
                # ONNX broadcasts both shapes. A requested 1 preserves the
                # input extent when that is larger.
                dims = [1] * (rank - len(dims)) + dims
                for i in range(rank):
                    j = len(dims) - rank + i
                    if dims[j] == 1:
                        dims[j] = self.input_width(args[0], i)
                _require(math.prod(dims) <= 32 << 20)
            return self.emit(len(dims), op.lower(), x, *dims)
        if op == "Slice":
            starts, ends = (self.const(name, torch.int64) for name in args[1:3])
            _require(starts.ndim == ends.ndim == 1 and 0 < starts.numel() == ends.numel() <= rank)
            axes = list(range(starts.numel()))
            if len(args) >= 4 and args[3]:
                axes = self.const(args[3], torch.int64).tolist()
            steps = [1] * len(axes)
            if len(args) == 5:
                stride = self.const(args[4], torch.int64)
                _require(stride.shape == starts.shape, "Slice needs a step per axis")
                steps = stride.tolist()
            axes = [_axis(axis, rank) for axis in axes]
            _require(len(set(axes)) == len(axes), "duplicate Slice axis")
            slices = []
            for axis, start, end, step in zip(axes, starts.tolist(), ends.tolist(), steps, strict=True):
                width = self.input_width(args[0], axis)
                _require(step != 0, "Slice cannot use a zero step")
                # Reverse slices clamp their starting index to [0, width-1].
                begin, stop, _ = slice(start, end, step).indices(width)
                indices = range(max(0, begin), stop, step)
                _require(indices, "empty Slice outputs are unsupported")
                # Keep all shape checks attached to the original input, so
                # re-export can preserve them even after a strided gather.
                x = self.emit(rank, "expect_dim", x, axis, width)
                slices.append((axis, indices))
            for axis, indices in slices:
                if indices.step == 1:
                    x = self.emit(rank, "narrow", x, axis, indices.start, len(indices))
                else:
                    _require(len(indices) <= _LIMIT // 3, "too many strided Slice indices")
                    x = self.stack([self.emit(rank - 1, "select", x, axis, i) for i in indices], axis)
            return x
        if op == "Einsum":
            return self.einsum(args, a.pop("equation"))
        if op in ("Gather", "GatherElements", "GatherND"):
            return self.gather(op, args, a)
        if op == "Compress":
            mask = self.const(args[1], torch.bool)
            _require(mask.ndim == 1 and 0 < mask.numel() <= _LIMIT // 3, "expected static Compress vector")
            if "axis" in a:
                axis = _axis(a.pop("axis"), rank)
                width = self.input_width(args[0], axis)
                x = self.emit(rank, "expect_dim", x, axis, width)
            else:
                width = 1
                for i in range(rank):
                    extent = self.input_width(args[0], i)
                    x = self.emit(rank, "expect_dim", x, i, extent)
                    width *= extent
                rank, axis = 1, 0
                x = self.emit(rank, "reshape", x, -1)
            selected = mask[:width].nonzero().flatten().tolist()
            _require(selected, "empty Compress outputs are unsupported")
            return self.stack([self.emit(rank - 1, "select", x, axis, i) for i in selected], axis)
        if op == "Hardmax":
            axis = _axis(a.pop("axis", -1), rank)
            peak = self.emit(rank, "amax", x, axis, 1)
            # Use the first occurrence when several entries equal the peak.
            gap = self.emit(rank, "sub", peak, x)
            tied = self.mask_value(_Mask(gap), invert=True).slot
            count = self.emit(rank, "cumsum", tied, axis)
            later = self.emit(rank, "affine", count, 1, -1)
            zero = self.emit(rank, "clamp", tied, 0, 0)
            return self.emit(rank, "where", later, zero, tied)
        if op == "CumSum":
            axis = self.const(args[1], torch.int64)
            reverse, exclusive = a.pop("reverse", 0), a.pop("exclusive", 0)
            _require(axis.ndim == 0 and reverse in (0, 1) and exclusive in (0, 1))
            axis = _axis(axis.item(), rank)
            if not reverse and not exclusive:
                return self.emit(rank, "cumsum", x, axis)
            width = self.input_width(args[0], axis)
            x = self.emit(rank, "expect_dim", x, axis, width)
            if width == 1:
                return self.emit(rank, "clamp", x, 0, 0) if exclusive else x

            def flip(value):
                if not reverse:
                    return value
                _require(width <= _LIMIT // 6, "too many reversed CumSum indices")
                indices = range(width - 1, -1, -1)
                return self.stack([self.emit(rank - 1, "select", value, axis, i) for i in indices], axis)

            x = flip(x)
            if exclusive:
                # Shift the inputs instead of subtracting from an inclusive
                # sum. The latter loses small values after a large addend.
                pads = [0, 0] * (rank - axis - 1) + [1, -1]
                x = self.emit(rank, "pad", x, "constant", 0, *pads)
            return flip(self.emit(rank, "cumsum", x, axis))
        if op == "Concat":
            axis = _axis(a.pop("axis"), rank)
            for name in args[1:]:
                _require(name in self.slots and self.ranks[self.slots[name]] == rank)
                x = self.emit(rank, "concat", x, self.slots[name], axis)
            return x
        if op == "Transpose":
            dims = a.pop("perm", list(reversed(range(rank))))
            _require(len(dims) == rank)
            return self.emit(rank, "permute", x, *dims)
        if op == "Flatten":
            axis = a.pop("axis", 1)
            axis = rank if axis == rank else _axis(axis, rank)
            if axis == 0 or axis == rank:
                return self.emit(2, "reshape", x, *((1, -1) if axis == 0 else (-1, 1)))
            if axis > 1:
                x = self.emit(rank - axis + 1, "flatten", x, 0, axis - 1)
            return self.emit(2, "flatten", x, 1, -1)
        if op == "Reshape":
            shape = self.const(args[1], torch.int64)
            allowzero = a.pop("allowzero", 0)
            _require(shape.ndim == 1 and shape.numel() <= 32 and allowzero in (0, 1))
            if not allowzero and 2 <= shape.numel() <= rank and shape.tolist() == [0] * (shape.numel() - 1) + [-1]:
                return self.emit(shape.numel(), "flatten", x, shape.numel() - 1, -1)
            _require(0 not in shape.tolist(), "cannot map literal zeros or copied axes in Reshape")
            return self.emit(shape.numel(), "reshape", x, *shape.tolist())
        combined = {"ReduceL1", "ReduceL2", "ReduceSumSquare", "ReduceLogSum"}
        spatial = {"GlobalAveragePool": "mean", "GlobalMaxPool": "amax"}
        if op in _REDUCE or op in combined or op in spatial:
            keep = a.pop("keepdims", 1)
            if op in spatial:
                _require(rank >= 3)
                axes = range(2, rank)
            else:
                axes = a.pop("axes", [])
                if len(args) == 2:
                    t = self.const(args[1], torch.int64)
                    _require(t.ndim == 1)
                    axes = t.tolist()
                noop = a.pop("noop_with_empty_axes", 0)
                if not axes and not noop:
                    axes = range(rank)
            axes = [_axis(d, rank) for d in axes]
            _require(len(set(axes)) == len(axes) and keep in (0, 1))
            if op == "ReduceL1":
                x = self.emit(rank, "abs", x)
            if op in ("ReduceL2", "ReduceSumSquare"):
                x = self.emit(rank, "mul", x, x)
            for axis in sorted(axes, reverse=True):
                rank -= 1 - keep
                x = self.emit(rank, _REDUCE.get(op, spatial.get(op, "sum")), x, axis, keep)
            if op in ("ReduceLogSum", "ReduceL2"):
                x = self.emit(rank, "log" if op == "ReduceLogSum" else "sqrt", x)
            return x
        raise ValueError(f"unsupported ONNX operation {op}")

    def reverse_sequence(self, args, attrs):
        x = self.slots[args[0]]
        rank = self.ranks[x]
        batch, time = attrs.pop("batch_axis", 1), attrs.pop("time_axis", 0)
        lengths = self.const(args[1], torch.int64)
        _require(rank >= 2 and {batch, time} == {0, 1} and lengths.ndim == 1)
        width = self.input_width(args[0], time)
        _require(0 < lengths.numel() <= _LIMIT // 3)
        sizes = lengths.tolist()
        _require(all(0 <= n <= width for n in sizes) and sum(sizes) <= _LIMIT // 3)
        x = self.emit(rank, "expect_dim", x, time, width)
        x = self.emit(rank, "expect_dim", x, batch, len(sizes))
        rows = []
        for i, n in enumerate(sizes):
            row = self.emit(rank - 1, "select", x, batch, i)
            # Removing either of the first two axes leaves time leading.
            if n > 1:
                head = self.stack([self.emit(rank - 2, "select", row, 0, j) for j in reversed(range(n))], 0)
                if n < width:
                    tail = self.emit(rank - 1, "narrow", row, 0, n, width - n)
                    head = self.emit(rank - 1, "concat", head, tail, 0)
                row = head
            rows.append(row)
        return self.stack(rows, batch)

    def spatial(self, op, args, attrs):
        x = self.slots[args[0]]
        dims = self.ranks[x] - 2
        _require(dims in (1, 2), "expected NCL or NCHW input")

        def pair(key, default):
            values = attrs.pop(key, default)
            _require(values is not None and len(values) == dims and all(v > 0 for v in values))
            return (1,) * (2 - dims) + tuple(values)

        stride = pair("strides", [1] * dims)
        dilation = pair("dilations", [1] * dims)
        weight = self.const(args[1]) if op in ("Conv", "ConvTranspose") else None
        kernel = pair("kernel_shape", weight.shape[2:] if weight is not None else None)
        auto = attrs.pop("auto_pad", b"NOTSET")
        _require(auto in (b"VALID", b"NOTSET", b"SAME_UPPER", b"SAME_LOWER"))
        _require(auto == b"NOTSET" or "pads" not in attrs, "cannot combine auto_pad with pads")
        pads = attrs.pop("pads", [0] * (dims * 2))
        _require(len(pads) == dims * 2 and min(pads) >= 0)
        before, after = [0] * (2 - dims) + pads[:dims], [0] * (2 - dims) + pads[dims:]
        extra = [0, 0]
        if op == "ConvTranspose":
            extra = [0] * (2 - dims) + attrs.pop("output_padding", [0] * dims)
            _require(len(extra) == 2 and math.prod(stride) <= _LIMIT)
            target = attrs.pop("output_shape", None)
            _require(target is None or (len(target) == dims and min(target) > 0))
            for i in range(2 - dims, 2):
                _require(0 <= extra[i] < max(stride[i], dilation[i]))
                if target is None and not auto.startswith(b"SAME"):
                    continue
                # Explicit output_shape overrides pads. For SAME, the input
                # size cancels against the requested input * stride extent.
                trim = dilation[i] * (kernel[i] - 1) + 1 + extra[i] - stride[i]
                if target is not None:
                    axis = i + dims
                    width = self.input_width(args[0], axis)
                    x = self.emit(dims + 2, "expect_dim", x, axis, width)
                    trim += width * stride[i] - target[axis - 2]
                _require(trim >= 0, "ConvTranspose output requires negative padding")
                before[i] = trim // 2 if auto == b"SAME_UPPER" else (trim + 1) // 2
                after[i] = trim - before[i]
        elif auto.startswith(b"SAME"):
            for i in range(2 - dims, 2):
                extent = (kernel[i] - 1) * dilation[i]
                if stride[i] != 1:
                    d = i + dims
                    width = self.input_width(args[0], d)
                    x = self.emit(dims + 2, "expect_dim", x, d, width)
                    extent = max(0, extent - (width - 1) % stride[i])
                low = extent // 2
                before[i] = low if auto == b"SAME_UPPER" else extent - low
                after[i] = extent - before[i]
        if dims == 1:
            x = self.emit(4, "unsqueeze", x, 2)
        if weight is not None:
            _require(weight.ndim == dims + 2 and tuple(weight.shape[2:]) == kernel[-dims:])
            group = attrs.pop("group", 1)
            _require(group > 0 and weight.shape[0] % group == 0)
            inputs, outputs = weight.shape[1] * group, weight.shape[0]
            transpose = op == "ConvTranspose"
            if transpose:
                inputs, outputs = outputs, inputs
                for i, step in enumerate(stride):
                    # Dilate samples by inserting trailing zeros, then adjust
                    # the right edge for the last (unneeded) stride gap.
                    if step > 1:
                        if i == 0:
                            x = self.emit(4, "transpose", x, 2, 3)
                        x = self.emit(5, "unsqueeze", x, 4)
                        x = self.emit(5, "pad", x, "constant", 0, 0, step - 1)
                        x = self.emit(4, "flatten", x, 3, 4)
                        if i == 0:
                            x = self.emit(4, "transpose", x, 2, 3)
                    extent = (kernel[i] - 1) * dilation[i]
                    before[i] = extent - before[i]
                    after[i] = extent - after[i] + extra[i] - (step - 1)
                stride = (1, 1)
            if before != after or min(before) < 0 or max(before) > 64:
                x = self.emit(4, "pad", x, "constant", 0, before[1], after[1], before[0], after[0])
                before = [0, 0]
            config = (inputs, outputs, int(len(args) == 3), group, *kernel, *stride, *before, *dilation)
            x = self.layer("conv2d", x, tuple(args[1:]), config, transpose)
        else:
            _require(before == after, "expected symmetric pooling")
            _require(not attrs.pop("ceil_mode", 0) and dilation == (1, 1) and not attrs.pop("storage_order", 0))
            if op == "MaxPool":
                x = self.emit(4, "max_pool2d", x, *kernel, *stride, *before)
            elif op == "LpPool":
                p, x = self.lp_terms(4, x, attrs)
                x = self.emit(4, "avg_pool2d", x, *kernel, *stride, *before, 1)
                x = self.emit(4, "affine", x, math.prod(kernel), 0)
                x = self.lp_root(4, x, p)
            else:
                x = self.emit(4, "avg_pool2d", x, *kernel, *stride, *before, attrs.pop("count_include_pad", 0))
        return self.emit(3, "squeeze", x, 2) if dims == 1 else x

    def lp_terms(self, rank, x, attrs):
        p = attrs.pop("p", 2)
        _require(1 <= p < 1 << 24, "expected a positive, representable Lp exponent")
        if p == 2:
            return p, self.emit(rank, "mul", x, x)
        x = self.emit(rank, "abs", x)
        return p, x if p == 1 else self.emit(rank, "powf", x, p)

    def lp_root(self, rank, x, p):
        if p == 1:
            return x
        if p == 2:
            return self.emit(rank, "sqrt", x)
        return self.emit(rank, "powf", x, 1 / p)


def import_onnx(source, destination, *, conditions=None, trip_counts=None, scan_lengths=None, sequence=False):
    """Save a static specialization or a sequence preserving the original ONNX ports."""
    _require(
        not sequence or not (conditions or trip_counts or scan_lengths),
        "do not specialize controls when saving a runtime sequence",
    )
    c = _Compiler(_read(source), conditions or {}, trip_counts or {}, scan_lengths, sequence=sequence)
    _write_archive(destination, c.program, c.weights)


class OnnxProgram:
    """Specialize control inputs and Scan lengths on demand.

    With sequence=True, lower each Loop or Scan body once. Step
    counts and stream lengths may vary between calls without recompiling.
    Without sequence=True, specialize the statically expanded graph.

    While-style Loop nodes require max_steps or a runtime sequence step_budget. Predicates
    select the carried state after each unrolled step. Check the final guard
    before returning the result and never silently truncate a live loop.

    The cache holds the last compiled specialization. Shape checks are done on
    every call, including when using the same branch with a different batch.
    """

    def __init__(self, source, *, max_steps=None, sequence=False, step_budget=None):
        self.graph = _read(source)
        self._sequence = None
        _require(step_budget is None or (sequence and type(step_budget) is int and step_budget >= 0),
                 "step_budget requires a runtime sequence and a nonnegative integer")
        self._step_budget = step_budget
        if sequence:
            _require(max_steps is None or (type(max_steps) is int and max_steps >= 0), "invalid step limit")
            c = _Compiler(self.graph, {}, {}, sequence=True)
            self._sequence = SequenceGraph(c.program, c.weights)
            self._max_steps = max_steps
            self._device = torch.device("cpu")
            return
        if max_steps is not None:
            _require(_trip_count(max_steps) > 0, "max_steps must be positive")
        self._max_steps = max_steps
        self._cache = None
        self._scan_axes = {}
        for node in self.graph.node:
            if node.op_type == "Scan":
                attrs = {a.name: h.get_attribute_value(a) for a in node.attribute}
                n = attrs["num_scan_inputs"]
                for name, axis in zip(node.input[-n:], attrs.get("scan_input_axes", [0] * n), strict=True):
                    self._scan_axes.setdefault(name, []).append(axis)

    def __call__(self, *inputs):
        _require(len(inputs) == len(self.graph.input), "wrong ONNX argument count")
        if self._sequence is not None:
            device = next((v.device for v in inputs if isinstance(v, torch.Tensor)), None)
            _require(device is not None, "expected a floating sequence input")
            if self._device != device:
                self._sequence.to(device)
                self._device = device
            return self._sequence(*inputs, max_steps=self._max_steps, step_budget=self._step_budget)
        flags, counts, values, dimensions, lengths = {}, {}, [], {}, {}
        for spec, value in zip(self.graph.input, inputs):
            tp = spec.type.tensor_type
            if tp.elem_type == T.BOOL:
                _require(type(value) is bool, "selectors must be Python bools")
                flags[spec.name] = value
                continue
            if tp.elem_type == T.INT64:
                counts[spec.name] = _trip_count(value)
                continue
            _require(
                isinstance(value, torch.Tensor)
                and value.dtype == _TYPES.get(tp.elem_type)
                and value.ndim == len(tp.shape.dim),
                "incorrect ONNX input type or rank",
            )
            for axis, size in zip(tp.shape.dim, value.shape):
                if axis.HasField("dim_value"):
                    _require(size == axis.dim_value, "fixed input dimension mismatch")
                elif axis.dim_param:
                    _require(
                        dimensions.setdefault(axis.dim_param, size) == size,
                        f"inconsistent size for {axis.dim_param}",
                    )
            for axis in self._scan_axes.get(spec.name, ()):
                size = value.shape[_axis(axis, value.ndim)]
                _require(
                    lengths.setdefault(spec.name, size) == size, "different scan lengths for the same input"
                )
            values.append(value)
        _require(values and all(t.device == values[0].device for t in values))
        key = (tuple(flags.values()), tuple(counts.values()), tuple(lengths.values()), values[0].device)
        cached = self._cache
        if cached is None or key != cached[0]:
            c = _Compiler(self.graph, flags, counts, lengths, runtime=True, max_steps=self._max_steps)
            cached = key, Graph(c.program, c.weights).to(values[0].device), c.crops, len(c.pending)
            self._cache = cached
        result = cached[1](*values)
        if not cached[2] and not cached[3]:
            return result
        tape = list(result) if isinstance(result, tuple) else [result]
        if cached[3]:
            active = torch.stack(tape[-cached[3] :])
            _require(not (active > 0).any().item(), "Loop still active at max_steps")
        for i, (fixed, start, num) in cached[2].items():
            n = fixed + (int((torch.stack(tape[start : start + num]) > 0).sum().item()) if num else 0)
            tape[i] = tape[i][:n]
        output = tuple(tape[: len(self.graph.output)])
        return output[0] if len(output) == 1 else output


def export_onnx(source, destination, input_shapes, *, dtype=None):
    """Export opset 20, 21 with GroupNorm or 23 with RMSNorm. Shapes may include named dynamic axes."""
    graph = load_graph(source)
    _require(isinstance(graph, Graph), "runtime sequence re-export requires the original ONNX graph")
    weights = {k: graph.get_buffer(v) for k, v in graph._names.items()}
    if dtype is None:
        dtype = next(iter(weights.values())).dtype if weights else torch.float32
    _require(
        dtype in _TYPES.values() and all(t.dtype == dtype for t in weights.values()),
        "expected one floating dtype",
    )
    elem = T.FLOAT if dtype == torch.float32 else T.DOUBLE
    _require(len(input_shapes) == graph.input_count, "supply one shape per graph input")
    inputs, values, ranks, nodes, init = [], [], [], [], {}
    for i, shape in enumerate(input_shapes):
        _require(
            len(shape) <= 32 and all((type(d) is int and d > 0) or (type(d) is str and d) for d in shape)
        )
        values.append(f"x{i}")
        ranks.append(len(shape))
        inputs.append(h.make_tensor_value_info(values[-1], elem, shape))

    def const(name, value):
        if name not in init:
            init[name] = nh.from_array(value.numpy(), name)
        return name

    def weight(name):
        return const("w_" + name, weights[name])

    def append(kind, args, dst, **attrs):
        nodes.append(h.make_node(kind, args, [dst], **attrs))

    reverse = {v: k for k, v in {**_UNARY, **_BINARY, **_REDUCE}.items()}
    for i, (op, left, p) in enumerate(graph.nodes):
        x, rank, y = values[left], ranks[left], f"v{i}"
        if op == "linear":
            w, b = p
            if rank == 2:
                append("Gemm", [x, weight(w)] + ([weight(b)] if b else []), y, transB=1)
            else:
                append("MatMul", [x, const("wt_" + w, weights[w].T)], y + "_p" if b else y)
                if b:
                    append("Add", [y + "_p", weight(b)], y)
        elif op == "conv2d":
            w, b, s, pad, d, g = p
            append(
                "Conv",
                [x, weight(w)] + ([weight(b)] if b else []),
                y,
                strides=s,
                pads=pad * 2,
                dilations=d,
                group=g,
            )
        elif op == "pad":
            widths, mode, fill = p
            _require(len(widths) <= rank * 2, "Pad exceeds input rank")
            if mode != "constant":
                _require(min(widths) >= 0, "negative padding requires explicit Slice")
            widths += (0,) * (rank * 2 - len(widths))
            pads = torch.tensor(widths[::2][::-1] + widths[1::2][::-1], dtype=torch.int64)
            args = [x, const(y + "_pads", pads)]
            if mode == "constant":
                args.append(const(y + "_fill", torch.tensor(fill, dtype=dtype)))
            append("Pad", args, y, mode={"replicate": "edge", "circular": "wrap"}.get(mode, mode))
        elif op in ("tril", "triu"):
            _require(rank >= 2)
            append("Trilu", [x, const(y + "_k", torch.tensor(p[0], dtype=torch.int64))],
                   y, upper=int(op == "triu"))
        elif op == "resize":
            size, mode, align = p
            _require(rank == len(size) + 2, "Resize rank mismatch")
            attrs = {"axes": list(range(2, rank)),
                     "coordinate_transformation_mode": "align_corners" if align else "half_pixel"}
            if mode in ("nearest", "nearest-exact"):
                attrs.update(mode="nearest", nearest_mode="floor" if mode == "nearest" else "round_prefer_ceil")
                if mode == "nearest":
                    attrs["coordinate_transformation_mode"] = "asymmetric"
            else:
                attrs["mode"] = "cubic" if mode == "bicubic" else "linear"
            append("Resize", [x, "", "", const(y + "_size", torch.tensor(size))], y, **attrs)
        elif op == "group_norm":
            scale, bias, eps, groups = p
            _require(rank >= 3, "normalization requires [N,C,...]")
            if groups == weights[scale].numel():
                append("InstanceNormalization", [x, weight(scale), weight(bias)], y, epsilon=eps)
            else:
                _require(dtype == torch.float32, "GroupNormalization export requires F32")
                append("GroupNormalization", [x, weight(scale), weight(bias)], y,
                       num_groups=groups, epsilon=eps, stash_type=T.FLOAT)
        elif op in ("layer_norm", "rms_norm"):
            _require(dtype == torch.float32, "ONNX normalization export requires F32")
            scale, bias, eps = p
            axis = rank - weights[scale].ndim
            _require(axis >= 0, "normalization rank exceeds input rank")
            args = [x, weight(scale)] + ([] if bias is None else [weight(bias)])
            append("LayerNormalization" if op == "layer_norm" else "RMSNormalization",
                   args, y, axis=axis, epsilon=eps, stash_type=T.FLOAT)
        elif op == "batch_norm2d":
            append("BatchNormalization", [x, *map(weight, (p[2], p[3], p[0], p[1]))], y, epsilon=p[4])
        elif op in ("max_pool2d", "avg_pool2d"):
            k, s, pad, count = p
            avg = op == "avg_pool2d"
            append(
                "AveragePool" if avg else "MaxPool",
                [x],
                y,
                kernel_shape=k,
                strides=s,
                pads=pad * 2,
                **({"count_include_pad": int(count)} if avg else {}),
            )
        elif op == "silu":
            append("Sigmoid", [x], y + "_s")
            append("Mul", [x, y + "_s"], y)
        elif op in _UNARY.values():
            append(reverse[op], [x], y)
        elif op in _BINARY.values() or op == "concat":
            r = ranks[p[0]]
            args = [x, values[p[0]]]
            if op == "concat":
                append("Concat", args, y, axis=p[1])
            else:
                append(reverse[op], args, y)
                rank = max(2, rank, r) - (rank == 1) - (r == 1) if op == "matmul" else max(rank, r)
        elif op in ("clamp", "powf"):
            values_const = [const(f"{y}_{j}", torch.tensor(v, dtype=dtype)) for j, v in enumerate(p)]
            append("Clip" if op == "clamp" else "Pow", [x, *values_const], y)
        elif op == "affine":
            a, b = (const(f"{y}_{j}", torch.tensor(v, dtype=dtype)) for j, v in enumerate(p))
            append("Mul", [x, a], y + "_m")
            append("Add", [y + "_m", b], y)
        elif op in ("softmax", "log_softmax"):
            append("Softmax" if op == "softmax" else "LogSoftmax", [x], y, axis=p[0])
        elif op == "where":
            zero = const("predicate_zero", torch.tensor(0.0, dtype=dtype))
            append("Greater", [x, zero], y + "_mask")
            append("Where", [y + "_mask", values[p[0]], values[p[1]]], y)
            rank = max(rank, ranks[p[0]], ranks[p[1]])
        elif op == "expect_dim":
            # Preserve fixed extents for scans, indexing and shape operators.
            # Intermediate singleton checks are also enforced by Squeeze.
            root = left
            while root >= graph.input_count and graph.nodes[root - graph.input_count][0] in ("narrow", "expect_dim"):
                prior_op, prior_left, prior_params = graph.nodes[root - graph.input_count]
                if prior_op == "narrow" and prior_params[0] == p[0]:
                    break
                root = prior_left
            guarded = root < graph.input_count and p[0] < rank and input_shapes[root][p[0]] == p[1]
            if not guarded and p[1] == 1 and i + 1 < len(graph.nodes):
                guarded = graph.nodes[i + 1] == ("squeeze", graph.input_count + i, (p[0],))
            _require(guarded, f"export axis {p[0]} with fixed length {p[1]} in input_shapes")
            append("Identity", [x], y)
        elif op in ("squeeze", "unsqueeze"):
            append(op.capitalize(), [x, const(y + "_axis", torch.tensor([p[0]]))], y)
            rank += 1 if op == "unsqueeze" else -1
        elif op == "narrow":
            args = [const(f"{y}_{i}", torch.tensor([v])) for i, v in enumerate((p[1], p[1] + p[2], p[0]))]
            append("Slice", [x, *args], y)
        elif op in ("expand", "tile"):
            if op == "tile" and len(p) < rank:
                p = (1,) * (rank - len(p)) + p
            if op == "tile" and len(p) > rank:
                axes = tuple(range(len(p) - rank))
                append("Unsqueeze", [x, const(y + "_axes", torch.tensor(axes))], y + "_input")
                x = y + "_input"
            append(op.capitalize(), [x, const(y + "_dims", torch.tensor(p))], y)
            rank = len(p)
        elif op == "select":
            append("Gather", [x, const(y + "_idx", torch.tensor(p[1]))], y, axis=p[0])
            rank -= 1
        elif op == "cumsum":
            append("CumSum", [x, const(y + "_axis", torch.tensor(p[0]))], y)
        elif op == "reshape":
            append("Reshape", [x, const(y + "_shape", torch.tensor(p, dtype=torch.int64))], y)
            rank = len(p)
        elif op in ("permute", "transpose"):
            perm = list(range(rank))
            if op == "permute":
                perm = list(p)
            else:
                a, b = (_axis(d, rank) for d in p)
                perm[a], perm[b] = perm[b], perm[a]
            if perm:
                append("Transpose", [x], y, perm=perm)
            else:
                append("Identity", [x], y)
        elif op == "flatten":
            start, end = (_axis(d, rank) for d in p)
            _require(start <= end, "invalid flatten range")
            if start == end:
                append("Identity", [x], y)
            elif end == rank - 1 and start != 1:
                append("Reshape", [x, const(y + "_shape", torch.tensor([0] * start + [-1]))], y)
                rank = start + 1
            else:
                _require(rank - end + start == 2, "partial flatten needs two output axes")
                append("Flatten", [x], y, axis=end + 1 if start == 0 else start)
                rank = 2
        elif op in _REDUCE.values():
            append(reverse[op], [x, const(y + "_axis", torch.tensor([p[0]]))], y, keepdims=int(p[1]))
            rank -= int(not p[1])
        else:
            raise ValueError(f"unsupported XiyiML operation {op}")
        values.append(y)
        ranks.append(rank)
    outputs = []
    for i, index in enumerate(graph.outputs):
        name = f"output{i}"
        append("Identity", [values[index]], name)
        outputs.append(h.make_tensor_value_info(name, elem, [None] * ranks[index]))
    required = {"rms_norm": 23, "group_norm": 21}
    opset = max((required.get(op, 20) for op, _, _ in graph.nodes), default=20)
    model = h.make_model(
        h.make_graph(nodes, "XiyiML", inputs, outputs, list(init.values())),
        ir_version=9,
        opset_imports=[h.make_opsetid("", opset)],
        producer_name="XiyiML",
    )
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model)
    _require(model.ByteSize() <= 256 << 20, "ONNX model too large")
    with tempfile.NamedTemporaryFile(dir=Path(destination).parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        onnx.save_model(model, tmp)
        os.replace(tmp, destination)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--shape", action="append", help="one per input, e.g. N,3,224,224")
    parser.add_argument("--dtype", choices=["float32", "float64"])
    parser.add_argument(
        "--select", action="append", default=[], help="specialize boolean If input, e.g. flag=1"
    )
    parser.add_argument("--count", action="append", default=[], help="specialize Loop input, e.g. steps=4")
    parser.add_argument("--scan-length", action="append", default=[], help="specialize Scan input, e.g. x=8")
    parser.add_argument("--sequence", action="store_true", help="store reusable Loop and Scan bodies, including nested loops")
    args = parser.parse_args()
    if args.source.suffix == ".onnx" and args.destination.suffix == ".safetensors":
        _require(not args.shape and not args.dtype, "ONNX inputs already specify shapes and dtypes")
        flags = {}
        for option in args.select:
            name, value = option.rsplit("=", 1)
            _require(name not in flags and value in ("0", "1"))
            flags[name] = value == "1"
        counts, lengths = {}, {}
        for options, destination in ((args.count, counts), (args.scan_length, lengths)):
            for option in options:
                name, value = option.rsplit("=", 1)
                _require(name not in destination and value.isdigit())
                destination[name] = _trip_count(int(value))
        import_onnx(
            args.source,
            args.destination,
            conditions=flags,
            trip_counts=counts,
            scan_lengths=lengths,
            sequence=args.sequence,
        )
    elif args.source.suffix == ".safetensors" and args.destination.suffix == ".onnx":
        _require(
            args.shape and not args.select and not args.count and not args.scan_length and not args.sequence,
            "supply one --shape per input",
        )
        shapes = [[int(d) if d.lstrip("-").isdigit() else d for d in s.split(",")] for s in args.shape]
        export_onnx(
            args.source, args.destination, shapes, dtype=getattr(torch, args.dtype) if args.dtype else None
        )
    else:
        parser.error("expected .onnx and .safetensors filenames")
