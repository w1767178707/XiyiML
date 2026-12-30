"""Read and write XiyiML inference graphs in a single SafeTensors file.

Loading accepts a closed list of operations. Only export_graph traces Python
code, so use it on trusted, locally constructed torch modules.
"""

import math
import operator
import os
import re
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

_KEY = "xiyiml.graph"
_LIMIT = 65_536
_UNARY = {"relu": torch.relu, "sigmoid": torch.sigmoid, "tanh": torch.tanh,
          "silu": F.silu, "gelu": F.gelu, "identity": lambda x: x}
_MATH = (
    "abs",
    "neg",
    "floor",
    "ceil",
    "round",
    "sign",
    "exp",
    "log",
    "sqrt",
    "reciprocal",
    "erf",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "asinh",
    "acosh",
    "atanh",
)
_UNARY.update({name: getattr(torch, name) for name in _MATH})
_REDUCTIONS = {
    "sum": torch.sum,
    "mean": torch.mean,
    "amin": torch.amin,
    "amax": torch.amax,
    "logsumexp": torch.logsumexp,
}
_BINARY = {
    "add": torch.add,
    "sub": torch.sub,
    "mul": torch.mul,
    "minimum": torch.minimum,
    "maximum": torch.maximum,
    "div": torch.div,
    "matmul": torch.matmul,
}


def _require(ok, message="malformed XiyiML graph"):
    if not ok:
        raise ValueError(message)


def _int(s, low=0, high=_LIMIT):
    _require(re.fullmatch(r"[+-]?[0-9]+", s))
    n = int(s)
    _require(low <= n < high, "integer outside graph limits")
    return n


def _spatial(h, w, padding=False):
    bounds = (0, 65) if padding else (1, 4097)
    return _int(h, *bounds), _int(w, *bounds)


def _layer(op, args, tensors, used):
    key, *config = args
    _require(re.fullmatch("[a-zA-Z0-9_-]{1,256}", key))
    weight = key + ".weight"
    _require(weight in tensors, "missing weight")

    def parameter(name, shape):
        name = key + "." + name
        _require(name in tensors and tensors[name].shape == shape, "weight shape mismatch")
        _require(tensors[name].dtype == tensors[weight].dtype, "inconsistent layer dtype")
        used.add(name)
        return name

    if op in ("layer_norm", "rms_norm", "group_norm"):
        bias, eps = config
        shape = tuple(tensors[weight].shape)
        _require(0 < len(shape) <= 32 and min(shape) > 0, "invalid normalized shape")
        if op == "group_norm":
            groups = _int(bias, 1, shape[0] + 1)
            _require(len(shape) == 1 and shape[0] % groups == 0, "invalid GroupNorm channel count")
        else:
            _require(bias == "0" or (op == "layer_norm" and bias == "1"))
        eps = float(eps)
        cast = float(torch.tensor(eps, dtype=tensors[weight].dtype))
        _require(math.isfinite(cast) and cast > 0, "invalid normalization epsilon")
        if op == "group_norm":
            return parameter("weight", shape), parameter("bias", shape), eps, groups
        return parameter("weight", shape), parameter("bias", shape) if bias == "1" else None, eps
    if op == "batch_norm2d":
        channels, eps = config
        shape = (_int(channels, 1, _LIMIT + 1),)
        params = tuple(parameter(name, shape) for name in ("running_mean", "running_var", "weight", "bias"))
        _require((tensors[params[1]] >= 0).all(), "negative running variance")
        eps = float(eps)
        cast = float(torch.tensor(eps, dtype=tensors[weight].dtype))
        _require(math.isfinite(cast) and cast > 0, "invalid batch norm epsilon")
        return (*params, eps)

    inputs, outputs, bias, *tail = config
    inputs, outputs = _int(inputs, 1, 1 << 32), _int(outputs, 1, 1 << 32)
    _require(bias in ("0", "1"))
    b = parameter("bias", (outputs,)) if bias == "1" else None
    if op == "linear":
        _require(not tail)
        return parameter("weight", (outputs, inputs)), b
    groups, kh, kw, sh, sw, ph, pw, dh, dw = tail
    groups = _int(groups, 1, 1 << 32)
    _require(inputs % groups == outputs % groups == 0, "invalid convolution groups")
    w = parameter("weight", (outputs, inputs // groups, *_spatial(kh, kw)))
    return w, b, _spatial(sh, sw), _spatial(ph, pw, True), _spatial(dh, dw), groups


def _parse(text, tensors):
    _require(text.isascii() and len(text) + len(_KEY) <= 4 << 20)
    lines = text.splitlines()
    _require(2 <= len(lines) <= _LIMIT + 2)
    version, count = lines[0].split()
    _require(version == "xiyi-v1", "unknown graph version")
    n = _int(count, 1, _LIMIT + 1)
    _require(n + len(lines) - 2 <= _LIMIT)
    _require(len(tensors) <= _LIMIT and sum(t.numel() for t in tensors.values()) <= 32 << 20)
    for t in tensors.values():
        _require(t.dtype in (torch.float32, torch.float64) and torch.isfinite(t).all(), "invalid weights")
    nodes, used, layers = [], set(), {}
    channels = [None] * n
    for line in lines[1:-1]:
        _require(len(line) <= 1024)
        op, left, *args = line.split()
        end = n + len(nodes)
        left = _int(left, 0, end)
        if op in ("linear", "conv2d", "batch_norm2d", "layer_norm", "rms_norm", "group_norm"):
            _require(args)
            key = args[0]
            if key not in layers:
                layers[key] = op, args, _layer(op, args, tensors, used)
            kind, signature, params = layers[key]
            _require((kind, signature) == (op, args), "inconsistent shared layer signature")
        elif op in ("tril", "triu"):
            diagonal, = args
            params = (_int(diagonal, -(2**31 - 1), 2**31),)
        elif op == "pad":
            mode, value, *widths = args
            _require(mode in ("constant", "reflect", "replicate", "circular"))
            _require(0 < len(widths) <= 64 and len(widths) % 2 == 0)
            widths = tuple(_int(n, -4096, 4097) for n in widths)
            _require(math.prod(1 + max(0, a) + max(0, b)
                               for a, b in zip(widths[::2], widths[1::2])) <= 1 << 20)
            fill = float(value)
            _require(math.isfinite(fill) and (mode == "constant" or fill == 0))
            params = widths, mode, fill
        elif op == "resize":
            mode, align, *dims = args
            size = tuple(_int(d, 1, (32 << 20) + 1) for d in dims)
            _require(1 <= len(size) <= 3 and math.prod(size) <= 32 << 20)
            _require(align in ("0", "1"))
            if mode in ("nearest", "nearest-exact"):
                _require(align == "0")
                params = size, mode, None
            else:
                _require({"linear": 1, "bilinear": 2, "bicubic": 2, "trilinear": 3}.get(mode) == len(size))
                params = size, mode, align == "1"
        elif op in ("max_pool2d", "avg_pool2d"):
            kh, kw, sh, sw, ph, pw, *tail = args
            k, s, p = _spatial(kh, kw), _spatial(sh, sw), _spatial(ph, pw, True)
            _require(all(2 * a <= b for a, b in zip(p, k)))
            _require(tail in (["0"], ["1"]) if op == "avg_pool2d" else not tail)
            params = k, s, p, tail == ["1"]
        elif op in _UNARY:
            _require(not args)
            params = ()
        elif op in _BINARY or op == "concat":
            _require(len(args) == (2 if op == "concat" else 1))
            params = (_int(args[0], 0, end),)
            if op == "concat":
                params += (_int(args[1], 0, 32),)
        elif op == "where":
            yes, no = args
            params = (_int(yes, 0, end), _int(no, 0, end))
        elif op == "narrow":
            axis, start, size = args
            params = (_int(axis, 0, 32), _int(start, 0, 1 << 63), _int(size, 1, 1 << 63))
            _require(sum(params[1:]) < 1 << 63, "narrow range overflow")
        elif op in ("expand", "tile"):
            _require(1 <= len(args) <= 32)
            params = tuple(_int(a, 1, 1 << 63) for a in args)
            _require(math.prod(params) <= (32 << 20 if op == "expand" else _LIMIT))
        elif op == "select":
            axis, index = args
            params = (_int(axis, -32, 32), _int(index, -(1 << 63), 1 << 63))
        elif op == "expect_dim":
            axis, size = args
            params = (_int(axis, 0, 32), _int(size, 1, _LIMIT + 1))
        elif op in ("squeeze", "unsqueeze", "cumsum", "log_softmax"):
            _require(len(args) == 1)
            params = (_int(args[0], 0 if op == "log_softmax" else -32, 32),)
        elif op in ("reshape", "permute"):
            _require(len(args) <= 32)
            params = tuple(_int(a, -1, 1 << 63) for a in args)
            if op == "reshape":
                _require(params.count(-1) <= 1 and 0 not in params and abs(math.prod(params)) < 1 << 63)
            else:
                _require(sorted(params) == list(range(len(params))))
        elif op in ("softmax", "transpose", "flatten"):
            _require(len(args) == (1 if op == "softmax" else 2))
            params = tuple(_int(a, -32 if op == "flatten" else 0, 32) for a in args)
        elif op in _REDUCTIONS:
            dim, keep = args
            _require(keep in ("0", "1"))
            params = (_int(dim, -32, 32), keep == "1")
        elif op in ("affine", "clamp", "powf"):
            params = tuple(map(float, args))
            _require(len(params) == (1 if op == "powf" else 2) and all(map(math.isfinite, params)))
            _require(op != "clamp" or params[0] <= params[1], "invalid Clip bounds")
        else:
            raise ValueError(f"unsupported graph operation {op!r}")
        if op in ("conv2d", "batch_norm2d"):
            _require(channels[left] in (None, int(args[1])), "inconsistent NCHW channels")
            channels.append(int(args[2] if op == "conv2d" else args[1]))
        elif op in _UNARY or op in ("max_pool2d", "avg_pool2d", "affine", "softmax"):
            channels.append(channels[left])
        else:
            channels.append(None)
        nodes.append((op, left, params))
    tag, *outs = lines[-1].split()
    _require(tag == "outputs" and 0 < len(outs) <= _LIMIT)
    _require(used == tensors.keys(), "unexpected weights")
    return n, nodes, tuple(_int(i, 0, n + len(nodes)) for i in outs)


class Graph(nn.Module):
    """PyTorch inference module. A single output returns a tensor, multiple return a tuple."""

    def __init__(self, program, tensors):
        super().__init__()
        self.input_count, self.nodes, self.outputs = _parse(program, tensors)
        self._names = {}
        for i, (key, tensor) in enumerate(tensors.items()):
            name = f"weight_{i}"
            self.register_buffer(name, tensor)
            self._names[key] = name
        self.eval()

    def forward(self, *inputs):
        _require(len(inputs) == self.input_count, "wrong input count")
        tape = list(inputs)
        for op, left, p in self.nodes:
            x = tape[left]
            if op in ("linear", "conv2d"):
                _require(op != "conv2d" or x.ndim == 4, "Conv2d requires NCHW input")
                w = self.get_buffer(self._names[p[0]])
                b = None if p[1] is None else self.get_buffer(self._names[p[1]])
                y = F.linear(x, w, b) if op == "linear" else F.conv2d(x, w, b, *p[2:])
            elif op in ("layer_norm", "rms_norm", "group_norm"):
                w = self.get_buffer(self._names[p[0]])
                b = None if p[1] is None else self.get_buffer(self._names[p[1]])
                if op == "group_norm":
                    y = F.group_norm(x, p[3], w, b, p[2])
                elif op == "layer_norm":
                    y = F.layer_norm(x, w.shape, w, b, p[2])
                else:
                    y = F.rms_norm(x, w.shape, w, p[2])
            elif op == "batch_norm2d":
                _require(x.ndim == 4, "BatchNorm2d requires NCHW input")
                y = F.batch_norm(x, *(self.get_buffer(self._names[k]) for k in p[:4]), eps=p[4])
            elif op == "pad":
                y = F.pad(x, p[0], p[1], p[2] if p[1] == "constant" else None)
            elif op in ("tril", "triu"):
                y = getattr(torch, op)(x, p[0])
            elif op == "max_pool2d":
                y = F.max_pool2d(x, *p[:3])
            elif op == "avg_pool2d":
                y = F.avg_pool2d(x, *p[:3], count_include_pad=p[3])
            elif op in _UNARY:
                y = _UNARY[op](x)
            elif op in _BINARY:
                y = _BINARY[op](x, tape[p[0]])
            elif op == "concat":
                y = torch.cat((x, tape[p[0]]), dim=p[1])
            elif op == "where":
                y = torch.where(x > 0, tape[p[0]], tape[p[1]])
            elif op == "expect_dim":
                _require(p[0] < x.ndim and x.shape[p[0]] == p[1], "fixed sequence length mismatch")
                y = x
            elif op == "resize":
                y = F.interpolate(x, size=p[0], mode=p[1], align_corners=p[2])
            elif op == "narrow":
                y = x.narrow(*p)
            elif op in ("expand", "tile"):
                y = getattr(x, op)(p)
            elif op == "select":
                y = x.select(*p)
            elif op in ("squeeze", "unsqueeze", "cumsum", "log_softmax"):
                y = getattr(torch, op)(x, p[0])
            elif op == "powf":
                y = torch.pow(x, p[0])
            elif op == "clamp":
                y = torch.clamp(x, *p)
            elif op == "affine":
                y = x * p[0] + p[1]
            elif op == "reshape":
                y = x.reshape(p)
            elif op == "permute":
                y = x.permute(p)
            elif op == "transpose":
                y = x.transpose(*p)
            elif op == "flatten":
                y = x.flatten(*p)
            elif op == "softmax":
                y = x.softmax(p[0])
            elif op in _REDUCTIONS:
                y = _REDUCTIONS[op](x, dim=p[0], keepdim=p[1])
            else:
                raise ValueError("invalid operation")
            tape.append(y)
        out = tuple(tape[i] for i in self.outputs)
        return out[0] if len(out) == 1 else out


def _sequence_dims(dims):
    _require(len(dims) <= 32, "too many sequence dimensions")
    return tuple(
        None if d == "?" else ("$" + str(_int(d[1:])) if d.startswith("$") else _int(d, 0, 1 << 63))
        for d in dims
    )


class SequenceGraph(nn.Module):
    """Execute a reusable prefix, recurrent body and suffix in original ONNX input order."""

    def __init__(self, program, tensors, *, _context=None, prefix="", depth=0, in_loop=False):
        super().__init__()
        _require(depth <= 16, "sequence nesting exceeds limit")
        if _context is None:
            _require(program.isascii() and len(program) + len(_KEY) <= 4 << 20)
            sections = iter(program.split("\n---\n"))
            program = next(sections)
        lines = program.splitlines()
        version, dtype, states, count, active, test = lines[0].split()
        _require(version in ("xiyi-seq-v1", "xiyi-seq-v2") and dtype in ("f32", "f64"))
        self.dtype = torch.float32 if dtype == "f32" else torch.float64
        if _context is None:
            _require(all(t.dtype == self.dtype for t in tensors.values()))
            _require(len(tensors) <= _LIMIT and sum(t.numel() for t in tensors.values()) <= 32 << 20)
            used, controls = set(), set()
        else:
            sections, used, controls, tags, root_dtype = _context
            _require(version == "xiyi-seq-v2" and self.dtype == root_dtype)
        self.states = _int(states)
        op, sep, value = test.partition("=")
        if sep:
            _require(op in {"Less", "Greater", "LessOrEqual", "GreaterOrEqual", "Equal"})
            self.test = (op, _int(value, -(1 << 63), 1 << 63))
        else:
            _require(op in ("always", "never", "positive"))
            self.test = op
        self.inputs, self.streams, self.history = [], [], []
        for line in lines[1:]:
            tag, *parts = line.split()
            if tag in ("count", "bool", "input"):
                _require(tag == "input" or not parts)
                self.inputs.append((tag, _sequence_dims(parts)))
            elif tag in ("stream", "history"):
                axis, rev, *dims = parts
                pair = _int(axis, 0, 32), bool(_int(rev, 0, 2))
                if tag == "stream":
                    _require(not dims)
                    self.streams.append(pair)
                else:
                    _require(int(axis) <= len(dims) < 32)
                    self.history.append((*pair, _sequence_dims(dims)))
            else:
                raise ValueError("unknown sequence directive")
        if not depth:
            tags = [i[0] for i in self.inputs]
        else:
            _require(not self.inputs)
        context = sections, used, controls, tags, self.dtype

        def control(token, tag):
            if token == "*" and version == "xiyi-seq-v1":
                _require(tags.count(tag) == 1, "missing control")
                i = tags.index(tag)
            elif token.startswith("@") and version == "xiyi-seq-v2":
                i = _int(token[1:], 0, len(tags))
                _require(tags[i] == tag, "control type mismatch")
            else:
                return None
            controls.add(i)
            return i

        self.count_slot = control(count, "count")
        self.bool_slot = control(active, "bool")
        self.count = None
        if self.count_slot is None:
            if count == "index":
                _require(in_loop, "index requires an enclosing Loop")
            self.count = count if count in ("scan", "while", "index") else _int(count, 0, 1 << 63)
        self.gated = active == "predicate"
        self.active = bool(_int(active, 0, 2)) if self.bool_slot is None and not self.gated else None
        _require(bool(self.streams) == (count == "scan"))
        _require(count != "scan" or (self.active is True and self.test == "always"))
        _require(count == "scan" or all(pair[:2] == (0, False) for pair in self.history))
        _require(self.states + len(self.streams) > 0 and self.states + len(self.history) > 0)

        def stage(name, loop=False):
            text = next(sections, None)
            _require(text, "missing sequence stage")
            tag = prefix + name + "."
            if text.startswith("xiyi-seq-v2 "):
                _require(name != "before" and version == "xiyi-seq-v2")
                return SequenceGraph(text, tensors, _context=context, prefix=tag, depth=depth + 1, in_loop=loop)
            weights = {k[len(tag):]: v for k, v in tensors.items() if k.startswith(tag)}
            used.update(tag + k for k in weights)
            return Graph(text, weights)

        self.before = stage("before")
        self.step = stage("step", count != "scan")
        self.after = stage("after", in_loop)
        self.input_count = self.before.input_count
        self.outputs = self.after.outputs
        n = len(self.before.outputs) - int(self.gated)
        extras = n - self.states - len(self.streams)
        outputs = self.states + len(self.history)
        _require(
            extras >= 0 and self.step.input_count == n
            and len(self.step.outputs) == outputs + int(test == "positive")
            and self.after.input_count == outputs + extras,
            "inconsistent sequence arguments",
        )
        if not depth:
            _require(next(sections, None) is None and used == tensors.keys(), "unused stages or weights")
            _require(controls == {i for i, tag in enumerate(tags) if tag != "input"}, "unused controls")
            _require(self.input_count == tags.count("input"), "incorrect input count")
        self.eval()

    def forward(self, *inputs, max_steps=None, step_budget=None):
        _require(len(inputs) == len(self.inputs), "wrong sequence input count")
        dims, values = {}, []
        for value, (kind, spec) in zip(inputs, self.inputs, strict=True):
            if kind == "count":
                _require(type(value) is int and 0 <= value < 1 << 63, "invalid loop count")
            elif kind == "bool":
                _require(type(value) is bool, "invalid initial condition")
            else:
                _require(
                    isinstance(value, torch.Tensor) and value.dtype == self.dtype and value.ndim == len(spec)
                )
                for d, size in zip(spec, value.shape, strict=True):
                    if isinstance(d, str):
                        d = dims.setdefault(d, size)
                    _require(d is None or d == size, "input shape mismatch")
                values.append(value)
        _require(all(t.device == values[0].device for t in values))
        _require(max_steps is None or (type(max_steps) is int and max_steps >= 0))
        _require(step_budget is None or (type(step_budget) is int and step_budget >= 0))
        result = self._run(values, inputs, None, max_steps, [step_budget])
        return tuple(result) if len(result) != 1 else result[0]

    def _run(self, values, inputs, index, max_steps, budget):
        count = self.count if self.count_slot is None else inputs[self.count_slot]
        if count == "index":
            count = index
        active = self.active if self.bool_slot is None else inputs[self.bool_slot]
        _require(count != "while" or max_steps is not None or budget[0] is not None,
                 "while-style Loop needs max_steps or step_budget")

        def run(model, index, *args):
            if isinstance(model, SequenceGraph):
                return model._run(args, inputs, index, max_steps, budget)
            y = model(*args)
            return list(y) if isinstance(y, tuple) else [y]

        start = run(self.before, None, *values)
        if self.gated:
            gate = start.pop()
            _require(gate.ndim == 0, "expected a scalar initial Loop condition")
            active = gate.item() > 0
        state = start[: self.states]
        end = self.states + len(self.streams)
        streams = start[self.states : end]
        carry = start[end:]
        if streams:
            lengths = {x.shape[d] for x, (d, _) in zip(streams, self.streams, strict=True)}
            _require(len(lengths) == 1, "Scan inputs have unequal lengths")
            count = lengths.pop()
        history = [[] for _ in self.history]
        step = 0
        while active and (count == "while" or step < count):
            _require(max_steps is None or step < max_steps, "sequence still active at max_steps")
            if budget[0] is not None:
                _require(budget[0] > 0, "sequence exceeded total step budget")
                budget[0] -= 1
            frames = [
                x.select(d, count - 1 - step if back else step)
                for x, (d, back) in zip(streams, self.streams, strict=True)
            ]
            result = run(self.step, step, *state, *frames, *carry)
            if self.test == "positive":
                v = result.pop()
                _require(v.ndim == 0, "expected scalar condition")
                active = v.item() > 0
            elif self.test == "never":
                active = False
            elif isinstance(self.test, tuple):
                op, n = self.test
                active = {
                    "Less": step < n,
                    "LessOrEqual": step <= n,
                    "Greater": step > n,
                    "GreaterOrEqual": step >= n,
                    "Equal": step == n,
                }[op]
            next_state = result[: self.states]
            for a, b in zip(state, next_state, strict=True):
                _require(
                    a.ndim == b.ndim and (not streams or a.shape == b.shape), "incompatible recurrent state"
                )
            state = next_state
            for series, v, (d, back, spec) in zip(history, result[self.states :], self.history, strict=True):
                _require(
                    v.ndim == len(spec) and (not series or v.shape == series[0].shape),
                    "history shape changed",
                )
                series.append(v)
            step += 1
        for series, (axis, reverse, spec) in zip(history, self.history, strict=True):
            if series:
                state.append(torch.stack(series[::-1] if reverse else series, dim=axis))
            else:
                # ORT keeps literal dimensions and reports zero for unknown ones.
                shape = [k if isinstance(k, int) else 0 for k in spec]
                shape.insert(axis, 0)
                state.append(values[0].new_empty(shape))
        return run(self.after, index, *state, *carry)


def _check_size(path):
    _require(path.stat().st_size <= 256 << 20, "archive too large")
    with path.open("rb") as source:
        header = int.from_bytes(source.read(8), "little")
    _require(0 < header <= 8 << 20, "invalid header size")


def load_graph(path):
    """Read data only. No pickle, dynamic imports or executable graph expressions."""
    path = Path(path)
    _check_size(path)
    with safe_open(str(path), framework="pt", device="cpu") as source:
        metadata = source.metadata() or {}
        _require(len(metadata) <= 4096 and sum(len(k.encode()) + len(v.encode())
                                              for k, v in metadata.items()) <= 4 << 20)
        _require(len(source.keys()) <= _LIMIT, "too many tensors")
        text = metadata.get(_KEY)
        _require(text is not None, "missing XiyiML graph metadata")
        loader = SequenceGraph if text.startswith(("xiyi-seq-v1 ", "xiyi-seq-v2 ")) else Graph
        return loader(text, {key: source.get_tensor(key) for key in source.keys()})


def _pair(value):
    values = tuple(value) if isinstance(value, (list, tuple)) else (value, value)
    _require(len(values) == 2 and all(type(v) is int for v in values),
             "expected one or two explicit spatial integers")
    return values


def _pool_parts(i, layer):
    _require(not layer.ceil_mode, "pool ceil_mode is unsupported")
    config = (*_pair(layer.kernel_size), *_pair(layer.stride), *_pair(layer.padding))
    if type(layer) is nn.MaxPool2d:
        _require(not layer.return_indices and _pair(layer.dilation) == (1, 1))
        return ("max_pool2d", i, *config)
    _require(layer.divisor_override is None)
    return ("avg_pool2d", i, *config, int(layer.count_include_pad))


def _eval_dropout(i, p=0.5, training=True, inplace=False):
    _require(training is False and not inplace and type(p) in (int, float) and 0 <= p <= 1,
             "Dropout must be in evaluation mode and out of place")
    return ("identity", i)


def _static_export_module(program):
    from torch.export.graph_signature import InputKind, OutputKind, TensorArgument

    _require(not program.range_constraints, "xiyi-v1 cannot preserve dynamic range constraints")
    sig = program.graph_signature
    _require(all(s.kind in (InputKind.PARAMETER, InputKind.BUFFER, InputKind.USER_INPUT)
                 and isinstance(s.arg, TensorArgument) for s in sig.input_specs),
             "expected positional tensor inputs and registered weights")
    _require(all(s.kind == OutputKind.USER_OUTPUT and isinstance(s.arg, TensorArgument)
                 for s in sig.output_specs), "mutations, tokens and non-tensor outputs are unsupported")

    # Check the pytree structure without invoking user-defined unflatten code.
    call = program.call_spec
    _require(call.in_spec is not None and call.out_spec is not None
             and call.in_spec.type is tuple and call.in_spec.num_children == 2,
             "missing or unsupported exported call signature")
    args, kwargs = call.in_spec.children()
    _require(kwargs.type is dict and not kwargs.num_children and args.type is tuple
             and args.num_children and all(x.is_leaf() for x in args.children()),
             "expected flat positional inputs")
    result = call.out_spec
    _require(result.is_leaf() or (result.type is tuple and result.num_children >= 2
                                  and all(y.is_leaf() for y in result.children())),
             "expected tensor or flat tuple outputs")

    # Use the unlifted graph so parameters and buffers are get_attr nodes.
    # Guard code is not serialized. Only the original static signature is valid.
    module = program.module(check_guards=False)
    dtype = None
    for node in module.graph.nodes:
        _require(node.op in ("get_attr", "placeholder", "call_function", "output"),
                 f"unsupported exported node: {node}")
        if node.op in ("placeholder", "call_function"):
            value = node.meta.get("val")
            _require(isinstance(value, torch.Tensor) and value.layout == torch.strided
                     and value.dtype in (torch.float32, torch.float64)
                     and all(type(d) is int and d > 0 for d in value.shape),
                     f"expected a statically shaped floating tensor: {node}")
            _require(dtype is None or dtype == value.dtype, "mixed exported dtypes are unsupported")
            dtype = value.dtype
    return module


def _aten_args(node, args):
    """Translate only exact ATen overloads whose defaults match the archive."""
    aten = torch.ops.aten
    target = node.target
    if target in (aten.conv2d.default, aten.batch_norm.default, aten.max_pool2d.default,
                  aten.avg_pool2d.default, aten.adaptive_avg_pool2d.default):
        _require(args[0].meta["val"].ndim == 4, "expected NCHW input")
    if target in (aten.max_pool2d.default, aten.avg_pool2d.default) and len(args) > 2 and args[2] == []:
        args = (*args[:2], None, *args[3:])
    if target in (aten.mean.dim, aten.sum.dim_IntList, aten.amax.default, aten.amin.default, aten.logsumexp.default):
        _require(len(args) >= 2 and isinstance(args[1], (tuple, list)) and len(args[1]) == 1,
                 "only single-axis reductions are supported")
        args = (args[0], args[1][0], *args[2:])
    if target in (aten.softmax.int, aten.log_softmax.int, aten.transpose.int, aten.permute.default, aten.cat.default):
        source = args[0][0] if target == aten.cat.default else args[0]
        rank = source.meta["val"].ndim

        def axis(d):
            _require(type(d) is int and -rank <= d < rank, "expected a static axis")
            return d % rank

        if target == aten.permute.default:
            args = (source, tuple(map(axis, args[1])))
        else:
            args = (args[0], *map(axis, args[1:]))
    return args


def export_graph(model, path):
    """Export a trusted module, FX graph or static torch.export.ExportedProgram.

    Use an exported program only with its original input signature. xiyi-v1
    does not carry PyTorch guards. Unsupported nodes fail before writing.
    """
    if type(model) in (nn.Linear, nn.Conv2d, nn.BatchNorm2d, nn.MaxPool2d, nn.AvgPool2d,
                       nn.AdaptiveAvgPool2d, nn.Dropout, nn.Dropout2d):
        model = nn.Sequential(model)
    exported = isinstance(model, getattr(getattr(torch, "export", None), "ExportedProgram", ()))
    if exported:
        traced = _static_export_module(model)
    else:
        traced = model if isinstance(model, torch.fx.GraphModule) else torch.fx.symbolic_trace(model)
    modules = {nn.ReLU: "relu", nn.Sigmoid: "sigmoid", nn.Tanh: "tanh",
               nn.SiLU: "silu", nn.GELU: "gelu", nn.Identity: "identity"}
    functions = {func: op for op, func in {**_UNARY, **_BINARY}.items()}
    functions.update(
        {
            operator.add: "add",
            operator.sub: "sub",
            operator.mul: "mul",
            operator.truediv: "div",
            operator.matmul: "matmul",
            F.relu: "relu",
            torch.flatten: "flatten",
            torch.reshape: "reshape",
            torch.transpose: "transpose",
            torch.permute: "permute",
            torch.softmax: "softmax",
            torch.cat: "concat",
            operator.neg: "neg",
            torch.log_softmax: "log_softmax",
            torch.cumsum: "cumsum",
            torch.squeeze: "squeeze",
            torch.unsqueeze: "unsqueeze",
            torch.select: "select", torch.tril: "tril", torch.triu: "triu",
        }
    )
    functions.update({fn: op for op, fn in _REDUCTIONS.items()})
    slots, names, weights, lines, constants = {}, {}, {}, [], {}
    inputs = 0

    def static_tensor(ref):
        if isinstance(ref, torch.fx.Node):
            ref = constants.get(ref)
        _require(isinstance(ref, torch.Tensor), "expected a static parameter or buffer")
        return ref

    def projection(op, i, weight, bias, config):
        signature = (op, id(weight), id(bias), config)
        if signature not in names:
            key = names[signature] = f"layer{len(names)}"
            for name, value in (("weight", weight), ("bias", bias)):
                if value is not None:
                    # Distinct layers can share only part of their parameter storage.
                    weights[f"{key}.{name}"] = value.detach().to("cpu", copy=True).contiguous()
        return (op, i, names[signature], *config)

    def linear(i, weight, bias=None):
        w = static_tensor(weight)
        _require(w.ndim == 2, "xiyi-v1 linear requires a matrix weight")
        b = None if bias is None else static_tensor(bias)
        return projection("linear", i, w, b, (w.shape[1], w.shape[0], int(b is not None)))

    def norm(i, normalized_shape, weight, bias, eps, op):
        w = static_tensor(weight)
        shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        _require(shape == w.shape, "normalization scale shape mismatch")
        b = None if bias is None else static_tensor(bias)
        eps = torch.finfo(w.dtype).eps if eps is None else eps
        return projection(op, i, w, b, (int(b is not None), eps))

    def pad(i, pad, mode="constant", value=None):
        _require(isinstance(pad, (tuple, list)) and all(type(d) is int for d in pad))
        _require(mode in ("reflect", "replicate", "constant", "circular"))
        _require(value is None or type(value) in (float, int))
        return ("pad", i, mode, 0 if value is None else value, *pad)

    def resize(i, size=None, scale_factor=None, mode="nearest", align_corners=None,
               recompute_scale_factor=None, antialias=False):
        _require(isinstance(size, (tuple, list)) and scale_factor is None and not antialias
                 and not recompute_scale_factor, "expected a fixed spatial size for interpolation")
        return ("resize", i, mode, int(bool(align_corners)), *size)

    def group_norm(i, num_groups, weight=None, bias=None, eps=1e-5, cudnn_enable=True):
        return projection("group_norm", i, static_tensor(weight), static_tensor(bias), (num_groups, eps))

    def layer_norm(i, normalized_shape, weight=None, bias=None, eps=1e-5, cudnn_enable=True):
        return norm(i, normalized_shape, weight, bias, eps, "layer_norm")

    def rms_norm(i, normalized_shape, weight=None, eps=None):
        return norm(i, normalized_shape, weight, None, eps, "rms_norm")

    def conv2d(i, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        w = static_tensor(weight)
        _require(w.ndim == 4 and type(groups) is int and groups > 0, "invalid convolution")
        b = None if bias is None else static_tensor(bias)
        config = (w.shape[1] * groups, w.shape[0], int(b is not None), groups,
                  *w.shape[2:], *_pair(stride), *_pair(padding), *_pair(dilation))
        return projection("conv2d", i, w, b, config)

    def global_pool(i, output_size):
        _require(_pair(output_size) == (1, 1), "only global adaptive average pooling is supported")
        # Keep both axes so the serialized graph accepts different image sizes.
        lines.append(f"mean {i} -1 1")
        return ("mean", inputs + len(lines) - 1, -2, 1)

    def batch_norm(i, weight, bias, running_mean, running_var, training, momentum, eps, cudnn_enabled):
        _require(training is False, "expected evaluation BatchNorm2d")
        state = tuple(map(static_tensor, (weight, bias, running_mean, running_var)))
        signature = ("batch_norm2d", *map(id, state), eps)
        if signature not in names:
            key = names[signature] = f"layer{len(names)}"
            for name, tensor in zip(("weight", "bias", "running_mean", "running_var"), state):
                weights[f"{key}.{name}"] = tensor.detach().to("cpu", copy=True).contiguous()
        return ("batch_norm2d", i, names[signature], state[0].numel(), eps)

    functional = {
        F.linear: linear, F.conv2d: conv2d, F.pad: pad, F.adaptive_avg_pool2d: global_pool,
        F.layer_norm: layer_norm, F.group_norm: group_norm, F.interpolate: resize,
        F.max_pool2d: lambda i, *a, **kw: _pool_parts(i, nn.MaxPool2d(*a, **kw)),
        F.avg_pool2d: lambda i, *a, **kw: _pool_parts(i, nn.AvgPool2d(*a, **kw)),
        F.dropout: _eval_dropout, F.dropout2d: _eval_dropout,
    }
    if hasattr(F, "rms_norm"):
        functional[F.rms_norm] = rms_norm
    if exported:
        aten = torch.ops.aten
        functional = {
            aten.linear.default: linear, aten.conv2d.default: conv2d, aten.pad.default: pad,
            aten.layer_norm.default: layer_norm, aten.group_norm.default: group_norm,
            aten.batch_norm.default: batch_norm, aten.dropout.default: _eval_dropout,
            aten.max_pool2d.default: functional[F.max_pool2d],
            aten.avg_pool2d.default: functional[F.avg_pool2d],
            aten.adaptive_avg_pool2d.default: global_pool,
        }
        for ndim in (1, 2, 3):
            for prefix, mode in (("upsample_nearest", "nearest"), ("_upsample_nearest_exact", "nearest-exact")):
                op = getattr(aten, f"{prefix}{ndim}d", None)
                if hasattr(op, "vec"):
                    functional[op.vec] = lambda i, size, scales, m=mode: resize(i, size, scales, m)
        for mode, ndim in (("linear", 1), ("bilinear", 2), ("trilinear", 3), ("bicubic", 2)):
            op = getattr(aten, f"upsample_{mode}{ndim}d", None)
            if hasattr(op, "vec"):
                functional[op.vec] = lambda i, size, align, scales, m=mode: resize(i, size, scales, m, align)
        if hasattr(aten, "rms_norm"):
            functional[aten.rms_norm.default] = rms_norm
        functions = {
            **{getattr(aten, name).default: name for name in _MATH},
            aten.minimum.default: "minimum",
            aten.maximum.default: "maximum",
            aten.unsqueeze.default: "unsqueeze",
            aten.squeeze.dim: "squeeze",
            aten.select.int: "select", aten.tril.default: "tril", aten.triu.default: "triu",
            aten.cumsum.default: "cumsum",
            aten.log_softmax.int: "log_softmax",
            aten.amax.default: "amax",
            aten.amin.default: "amin",
            aten.logsumexp.default: "logsumexp",
            aten.relu.default: "relu",
            aten.sigmoid.default: "sigmoid",
            aten.tanh.default: "tanh",
            aten.silu.default: "silu",
            aten.gelu.default: "gelu",
            aten.softmax.int: "softmax",
            aten.add.Tensor: "add",
            aten.sub.Tensor: "sub",
            aten.mul.Tensor: "mul",
            aten.div.Tensor: "div",
            aten.matmul.default: "matmul",
            aten.mm.default: "matmul",
            aten.cat.default: "concat",
            aten.flatten.using_ints: "flatten",
            aten.reshape.default: "reshape",
            aten.view.default: "view",
            aten.transpose.int: "transpose",
            aten.permute.default: "permute",
            aten.mean.dim: "mean",
            aten.sum.dim_IntList: "sum",
        }
    for node in traced.graph.nodes:
        args, kwargs = node.args, dict(node.kwargs)
        if exported and node.op == "call_function":
            _require(node.target in functions or node.target in functional,
                     f"unsupported exported operator: {node.target}")
            args = _aten_args(node, args)
        if node.op == "placeholder":
            _require(not lines and not args, "expected positional tensor arguments")
            slots[node] = inputs
            inputs += 1
            continue
        if node.op == "output":
            result = args[0] if isinstance(args[0], (tuple, list)) else [args[0]]
            _require(all(isinstance(x, torch.fx.Node) and x in slots for x in result),
                     "outputs must reference graph values")
            lines.append("outputs " + " ".join(str(slots[x]) for x in result))
            continue
        if node.op == "get_attr":
            owner, _, name = node.target.rpartition(".")
            module = traced.get_submodule(owner)
            _require(name in module._parameters or name in module._buffers,
                     "expected a registered parameter or buffer")
            constants[node] = getattr(module, name)
            continue
        if node.op == "call_function" and node.target in functional:
            if not args and "input" in kwargs:
                args = (kwargs.pop("input"),)
            _require(args and args[0] in slots, "expected a graph value as input")
            try:
                parts = functional[node.target](slots[args[0]], *args[1:], **kwargs)
            except TypeError as error:
                raise ValueError(f"unsupported arguments for {node.target}") from error
        elif node.op == "call_module":
            m = traced.get_submodule(node.target)
            _require(len(args) == 1 and not kwargs and args[0] in slots)
            i = slots[args[0]]
            if type(m) is nn.Linear:
                parts = linear(i, m.weight, m.bias)
            elif type(m) in (nn.ConstantPad1d, nn.ConstantPad2d, nn.ConstantPad3d,
                             nn.ZeroPad1d, nn.ZeroPad2d, nn.ZeroPad3d):
                parts = pad(i, m.padding, value=m.value)
            elif type(m) in (nn.ReflectionPad1d, nn.ReflectionPad2d, nn.ReflectionPad3d):
                parts = pad(i, m.padding, "reflect")
            elif type(m) in (nn.ReplicationPad1d, nn.ReplicationPad2d, nn.ReplicationPad3d):
                parts = pad(i, m.padding, "replicate")
            elif type(m) in (nn.CircularPad1d, nn.CircularPad2d, nn.CircularPad3d):
                parts = pad(i, m.padding, "circular")
            elif type(m) is nn.Upsample:
                parts = resize(i, m.size, m.scale_factor, m.mode, m.align_corners, m.recompute_scale_factor)
            elif type(m) is nn.GroupNorm:
                parts = group_norm(i, m.num_groups, m.weight, m.bias, m.eps)
            elif type(m) is nn.LayerNorm:
                parts = layer_norm(i, m.normalized_shape, m.weight, m.bias, m.eps)
            elif type(m) is getattr(nn, "RMSNorm", None):
                parts = rms_norm(i, m.normalized_shape, m.weight, m.eps)
            elif type(m) is nn.Conv2d:
                _require(m.padding_mode == "zeros", "expected explicit symmetric zero padding")
                parts = conv2d(i, m.weight, m.bias, m.stride, m.padding, m.dilation, m.groups)
            elif type(m) is nn.BatchNorm2d:
                _require(not m.training and m.track_running_stats and m.affine and m.bias is not None,
                         "expected affine BatchNorm2d in eval mode with running statistics")
                parts = batch_norm(i, m.weight, m.bias, m.running_mean, m.running_var,
                                   m.training, m.momentum, m.eps, False)
            elif type(m) in (nn.MaxPool2d, nn.AvgPool2d):
                parts = _pool_parts(i, m)
            elif type(m) is nn.AdaptiveAvgPool2d:
                parts = global_pool(i, m.output_size)
            elif type(m) in (nn.Dropout, nn.Dropout2d):
                parts = _eval_dropout(i, m.p, m.training, m.inplace)
            elif type(m) is nn.Flatten:
                parts = ("flatten", i, m.start_dim, m.end_dim)
            elif type(m) is nn.Softmax:
                parts = ("softmax", i, m.dim)
            else:
                _require(type(m) in modules and not getattr(m, "inplace", False)
                         and getattr(m, "approximate", "none") == "none", f"unsupported layer: {m}")
                parts = (modules[type(m)], i)
        elif node.op in ("call_method", "call_function"):
            op = node.target if node.op == "call_method" else functions.get(node.target)
            if op == "concat":
                _require(len(args[0]) == 2 and len(args) <= 2)
                _require(all(x in slots for x in args[0]), "expected two graph values")
                parts = (op, *(slots[x] for x in args[0]), kwargs.pop("dim", args[1] if len(args) > 1 else 0))
            else:
                _require(args and args[0] in slots, f"unsupported node: {node}")
                i, rest = slots[args[0]], args[1:]
                if op in _UNARY:
                    _require(not rest and not kwargs.pop("inplace", False))
                    parts = (op, i)
                elif op in _BINARY and len(rest) == 1 and rest[0] in slots:
                    parts = (op, i, slots[rest[0]])
                elif op in ("add", "sub", "mul", "div") and len(rest) == 1 and type(rest[0]) in (float, int):
                    v = rest[0]
                    _require(op != "div" or v != 0, "division by zero is not a finite affine transform")
                    a, b = ((v, 0) if op == "mul" else (1 / v, 0) if op == "div" else
                            (1, v if op == "add" else -v))
                    parts = ("affine", i, a, b)
                elif op in ("reshape", "view", "permute"):
                    dims = rest[0] if len(rest) == 1 and isinstance(rest[0], (tuple, list)) else rest
                    _require(all(type(d) is int for d in dims), "use -1 for the inferred dimension")
                    parts = ("reshape" if op == "view" else op, i, *dims)
                elif op in ("transpose", "softmax", "log_softmax", "select", "unsqueeze", "squeeze", "cumsum"):
                    parts = (op, i, *rest) if rest else (op, i, kwargs.pop("dim", None))
                elif op in ("triu", "tril") and len(rest) <= 1:
                    parts = (op, i, rest[0] if rest else kwargs.pop("diagonal", 0))
                elif op == "flatten" and len(rest) <= 2:
                    parts = (op, i, kwargs.pop("start_dim", rest[0] if rest else 0),
                             kwargs.pop("end_dim", rest[1] if len(rest) == 2 else -1))
                elif op in _REDUCTIONS and len(rest) <= 2:
                    parts = (op, i, kwargs.pop("dim", rest[0] if rest else None),
                             int(kwargs.pop("keepdim", rest[1] if len(rest) == 2 else False)))
                else:
                    raise ValueError(f"unsupported node: {node}")
            _require(not kwargs, f"unsupported keyword arguments: {kwargs}")
        else:
            raise ValueError(f"unsupported node: {node}")
        slots[node] = inputs + len(lines)
        lines.append(" ".join(map(str, parts)))
    program = f"xiyi-v1 {inputs}\n" + "\n".join(lines)
    _write_archive(path, program, weights)


def _write_archive(path, program, weights):
    """Validate graph and weights before atomically replacing the destination."""
    if program.startswith(("xiyi-seq-v1 ", "xiyi-seq-v2 ")):
        SequenceGraph(program, weights)
    else:
        _parse(program, weights)
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        save_file(weights, str(temp), metadata={_KEY: program})
        _check_size(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
