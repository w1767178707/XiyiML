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
_BINARY = {"add": torch.add, "sub": torch.sub, "mul": torch.mul,
           "div": torch.div, "matmul": torch.matmul}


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
        if op in ("linear", "conv2d", "batch_norm2d"):
            _require(args)
            key = args[0]
            if key not in layers:
                layers[key] = op, args, _layer(op, args, tensors, used)
            kind, signature, params = layers[key]
            _require((kind, signature) == (op, args), "inconsistent shared layer signature")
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
        elif op in ("mean", "sum"):
            dim, keep = args
            _require(keep in ("0", "1"))
            params = (_int(dim, -32, 32), keep == "1")
        elif op == "affine":
            params = tuple(map(float, args))
            _require(len(params) == 2 and all(map(math.isfinite, params)))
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
            elif op == "batch_norm2d":
                _require(x.ndim == 4, "BatchNorm2d requires NCHW input")
                y = F.batch_norm(x, *(self.get_buffer(self._names[k]) for k in p[:4]), eps=p[4])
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
            elif op in ("sum", "mean"):
                y = (torch.sum if op == "sum" else torch.mean)(x, dim=p[0], keepdim=p[1])
            else:
                raise ValueError("invalid operation")
            tape.append(y)
        out = tuple(tape[i] for i in self.outputs)
        return out[0] if len(out) == 1 else out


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
        return Graph(text, {key: source.get_tensor(key) for key in source.keys()})


def export_graph(model, path):
    """Trace a trusted, deterministic torch module. Unsupported nodes fail before writing."""
    if type(model) in (nn.Linear, nn.Conv2d, nn.BatchNorm2d, nn.MaxPool2d, nn.AvgPool2d):
        model = nn.Sequential(model)
    traced = torch.fx.symbolic_trace(model)
    modules = {nn.ReLU: "relu", nn.Sigmoid: "sigmoid", nn.Tanh: "tanh",
               nn.SiLU: "silu", nn.GELU: "gelu", nn.Identity: "identity"}
    functions = {func: op for op, func in {**_UNARY, **_BINARY}.items()}
    functions.update({operator.add: "add", operator.sub: "sub", operator.mul: "mul",
                      operator.truediv: "div", operator.matmul: "matmul", F.relu: "relu",
                      torch.flatten: "flatten", torch.reshape: "reshape", torch.transpose: "transpose",
                      torch.permute: "permute", torch.softmax: "softmax", torch.cat: "concat",
                      torch.sum: "sum", torch.mean: "mean"})
    slots, names, weights, lines = {}, {}, {}, []
    inputs = 0
    for node in traced.graph.nodes:
        args, kwargs = node.args, dict(node.kwargs)
        if node.op == "placeholder":
            _require(not lines and not args, "expected positional tensor arguments")
            slots[node] = inputs
            inputs += 1
            continue
        if node.op == "output":
            result = args[0] if isinstance(args[0], (tuple, list)) else [args[0]]
            lines.append("outputs " + " ".join(str(slots[x]) for x in result))
            continue
        if node.op == "call_module":
            m = traced.get_submodule(node.target)
            _require(len(args) == 1 and not kwargs)
            i = slots[args[0]]
            if type(m) in (nn.Linear, nn.Conv2d, nn.BatchNorm2d):
                key = names.setdefault(m, f"layer{len(names)}")
                for name, weight in m.named_parameters():
                    weights[f"{key}.{name}"] = weight.detach().cpu().contiguous()
                if type(m) is nn.Linear:
                    parts = ("linear", i, key, m.in_features, m.out_features, int(m.bias is not None))
                elif type(m) is nn.Conv2d:
                    _require(m.padding_mode == "zeros" and not isinstance(m.padding, str),
                             "expected explicit symmetric zero padding")
                    parts = ("conv2d", i, key, m.in_channels, m.out_channels, int(m.bias is not None),
                             m.groups, *m.kernel_size, *m.stride, *m.padding, *m.dilation)
                else:
                    _require(not m.training and m.track_running_stats and m.affine and m.bias is not None,
                             "expected affine BatchNorm2d in eval mode with running statistics")
                    for name in ("running_mean", "running_var"):
                        weights[f"{key}.{name}"] = getattr(m, name).detach().cpu().contiguous()
                    parts = ("batch_norm2d", i, key, m.num_features, m.eps)
            elif type(m) in (nn.MaxPool2d, nn.AvgPool2d):
                def pair(v):
                    return v if isinstance(v, (list, tuple)) else (v, v)

                _require(not m.ceil_mode, "pool ceil_mode is unsupported")
                config = (*pair(m.kernel_size), *pair(m.stride), *pair(m.padding))
                if type(m) is nn.MaxPool2d:
                    _require(not m.return_indices and pair(m.dilation) == (1, 1))
                    parts = ("max_pool2d", i, *config)
                else:
                    _require(m.divisor_override is None)
                    parts = ("avg_pool2d", i, *config, int(m.count_include_pad))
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
                    a, b = ((v, 0) if op == "mul" else (1 / v, 0) if op == "div" else
                            (1, v if op == "add" else -v))
                    parts = ("affine", i, a, b)
                elif op in ("reshape", "view", "permute"):
                    dims = rest[0] if len(rest) == 1 and isinstance(rest[0], (tuple, list)) else rest
                    _require(all(type(d) is int for d in dims), "use -1 for the inferred dimension")
                    parts = ("reshape" if op == "view" else op, i, *dims)
                elif op in ("transpose", "softmax"):
                    parts = (op, i, *rest) if rest else (op, i, kwargs.pop("dim", None))
                elif op == "flatten" and len(rest) <= 2:
                    parts = (op, i, kwargs.pop("start_dim", rest[0] if rest else 0),
                             kwargs.pop("end_dim", rest[1] if len(rest) == 2 else -1))
                elif op in ("sum", "mean") and len(rest) <= 2:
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
