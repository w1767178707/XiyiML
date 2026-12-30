"""Export supported PyTorch evaluation graphs for XiyiML ExternalAnn."""
import builtins
import inspect
import json
import math
import operator
import struct
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F


def _pair(value):
    result = (value, value) if isinstance(value, int) else tuple(value)
    if len(result) != 2 or any(type(x) is not int or x < 0 for x in result):
        raise ValueError(f"expected two non-negative integers, got {result}")
    return result


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite scalar")
    return struct.unpack("<II", struct.pack("<d", value))


def _select(pred, yes, no):
    # Marker in the symbolic graph. The exporter never executes this function.
    raise RuntimeError("conditional marker is not executable")


class _EvalTracer(torch.fx.Tracer):
    """Keep tensor predicates symbolic even when torch.cond checks their type."""

    def __init__(self):
        self.cond = getattr(torch, "cond", None)
        super().__init__(autowrap_functions=(self.cond,) if self.cond else ())
        # Ask FX to wrap this one function in torch's namespace as well as
        # direct imports. Never patch torch.cond or run an example input here.
        if self.cond and hasattr(self, "_autowrap_search"):
            self._autowrap_search.append(torch)

    def create_proxy(self, kind, target, args, kwargs, *rest, **options):
        if kind == "call_function" and target is self.cond:
            bound = inspect.signature(self.cond).bind(*args, **kwargs)
            bound.apply_defaults()
            pred, yes, no, operands = bound.args
            if not isinstance(pred, torch.fx.Proxy) or not isinstance(operands, (tuple, list)):
                raise ValueError("torch.cond requires a live predicate and tensor operands")
            if not all(isinstance(x, torch.fx.Proxy) for x in operands):
                raise ValueError("unsupported torch.cond operand")
            left, right = yes(*operands), no(*operands)
            if not all(isinstance(x, torch.fx.Proxy) for x in (left, right)):
                raise ValueError("torch.cond branches must each return a tensor")
            return super().create_proxy("call_function", _select, (pred, left, right), {})
        return super().create_proxy(kind, target, args, kwargs, *rest, **options)


def _axis(dim):
    if type(dim) is not int or abs(dim) > 63:
        raise ValueError("expected a static dimension")
    return 2 * abs(dim) + int(dim < 0)


@torch.no_grad()
def export_ann(model: nn.Module, path: str | Path):
    """Trace one trusted, eval-mode module. Never deserialize an executable model."""
    if any(m.training for m in model.modules()):
        raise ValueError("call model.eval() before exporting")
    try:
        graph = _EvalTracer().trace(model)
    except torch.fx.proxy.TraceError as exc:
        raise ValueError("Python control flow on tensor data is unsupported, use torch.cond") from exc
    positions, weights, stages = {}, {}, []
    shapes, sizes, spatial, reductions, predicates = {}, {}, {}, {}, {}
    placeholder = None
    dtype = None

    def emit(node, op, *args):
        if any(type(x) is not int or x < 0 for x in args):
            raise ValueError(f"expected static unsigned attributes at {node.name}")
        stages.append(" ".join(map(str, (op, *args))))
        positions[node] = len(stages)

    def parameters(node, weight, bias, **buffers):
        nonlocal dtype
        for name, value in (("weight", weight), ("bias", bias), *buffers.items()):
            if value is None:
                continue
            if dtype is None:
                dtype = value.dtype
            if dtype not in (torch.float32, torch.float64) or dtype != value.dtype:
                raise ValueError("export requires uniform float32 or float64 parameters")
            value = value.detach().to(device="cpu", copy=True).contiguous()
            if not value.isfinite().all():
                raise ValueError(f"nonfinite {name} at {node.name}")
            weights[f"{positions[node]}.{name}"] = value

    def source(node):
        if not isinstance(node, torch.fx.Node) or node not in positions:
            raise ValueError(f"expected a tensor input, got {node}")
        return positions[node]

    def resize(node, src, size=None, scale_factor=None, mode="nearest", align_corners=None,
               recompute_scale_factor=None, antialias=False):
        if mode not in ("nearest", "bilinear") or antialias or recompute_scale_factor not in (None, False, True):
            raise ValueError("only nearest and bilinear 2-D interpolation are supported")
        if (mode == "nearest" and align_corners is not None) or align_corners not in (None, True, False):
            raise ValueError("invalid align_corners option")
        kind = 0 if mode == "nearest" else 1 + int(bool(align_corners))
        if (size is None) == (scale_factor is None):
            raise ValueError("expected exactly one of size and scale_factor")
        if isinstance(size, torch.fx.Node) and size in spatial:
            emit(node, "resize_like", src, spatial[size], kind)
        elif size is not None:
            emit(node, "resize", src, kind, *_pair(size))
        else:
            factors = (scale_factor,) * 2 if type(scale_factor) in (int, float) else scale_factor
            if len(factors) != 2 or any(type(x) not in (int, float) or x <= 0 or int(x) != x for x in factors):
                raise ValueError("only positive integer 2-D scale factors are supported")
            emit(node, "resize_by", src, kind, *map(int, factors))

    comparisons = (operator.gt, operator.ge, operator.lt, operator.le, operator.eq, operator.ne)
    for node in graph.nodes:
        kind, op, args, kw = node.op, node.target, node.args, node.kwargs
        if kind == "placeholder" and placeholder is None:
            placeholder = node
            positions[node] = 0
            continue
        if kind == "output":
            if len(args) != 1 or not isinstance(args[0], torch.fx.Node) or not stages or source(args[0]) != len(stages):
                raise ValueError("expected a single final output")
            save_file(weights, str(path), metadata={"xiyiml.ann.v1": "\n".join(stages)})
            return
        if kind == "call_function" and op is torch.cat and args and set(kw) <= {"dim"}:
            dim = kw.get("dim", args[1] if len(args) > 1 else 0)
            if type(dim) is int and dim > 0 and len(args[0]) >= 2:
                first, *others = (source(x) for x in args[0])
                emit(node, "cat", first, dim, *others)
                continue
        if not args or not isinstance(args[0], torch.fx.Node):
            raise ValueError(f"unsupported input or constant at {node.name}")
        arg = args[0]
        if kind == "call_function" and op is _select:
            if arg not in predicates:
                raise ValueError("unsupported or frozen conditional predicate")
            predicate_src, *query = predicates[arg]
            emit(node, "cond", predicate_src, source(args[1]), source(args[2]), *query)
            continue
        if kind == "call_function" and op is operator.getitem and arg in shapes:
            dim = args[1]
            if type(dim) is int:
                sizes[node] = (shapes[arg], dim)
            elif dim in (slice(-2, None), slice(2, None)):
                spatial[node] = shapes[arg]
            else:
                raise ValueError("unsupported symbolic shape slice")
            continue
        if kind == "call_function" and op in comparisons and len(args) == 2:
            if arg in reductions:
                query = (*reductions[arg], 0)
            elif arg in sizes and type(args[1]) is int:
                query = (sizes[arg][0], 2, _axis(sizes[arg][1]))
            else:
                raise ValueError("predicate must compare a dimension or whole-tensor mean/sum")
            predicates[node] = (*query, comparisons.index(op), *_number(args[1]))
            continue
        src = source(arg)
        if (kind == "call_function" and op is builtins.getattr and args[1:] == ("shape",)) or (
                kind == "call_method" and op == "size" and len(args) == 1 and not kw):
            shapes[node] = src
            continue
        if kind == "call_method" and op == "size" and len(args) == 2 and not kw:
            sizes[node] = (src, args[1])
            continue
        if kind in ("call_function", "call_method") and op in ("mean", "sum", torch.mean, torch.sum) and len(args) == 1 and not kw:
            reductions[node] = (src, int(op in ("sum", torch.sum)))
            continue
        if kind == "call_module" and len(args) == 1 and not kw:
            m = model.get_submodule(op)
            if type(m) in (nn.Identity, nn.Dropout, nn.Dropout2d):
                positions[node] = src
                continue
            if type(m) is nn.Linear:
                emit(node, "linear", src)
                parameters(node, m.weight, m.bias)
                continue
            if type(m) in (nn.Conv1d, nn.Conv2d, nn.Conv3d):
                mode = ("zeros", "reflect", "replicate", "circular").index(m.padding_mode)
                if m.padding == "same":
                    padding, same = (0,) * len(m.stride), 1
                else:
                    padding, same = (0,) * len(m.stride) if m.padding == "valid" else m.padding, 0
                emit(node, "conv_nd", src, len(m.stride), mode, same, m.groups, *m.stride, *padding, *m.dilation)
                parameters(node, m.weight, m.bias)
                continue
            norms = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
            if type(m) in norms and m.track_running_stats:
                emit(node, "batch_norm", src, 1 + norms.index(type(m)), *_number(m.eps))
                parameters(node, m.weight, m.bias, mean=m.running_mean, var=m.running_var)
                continue
            if type(m) is nn.ChannelShuffle:
                emit(node, "shuffle", src, m.groups)
                continue
            if type(m) is nn.PixelShuffle:
                emit(node, "pixel_shuffle", src, m.upscale_factor)
                continue
            if type(m) is nn.PixelUnshuffle:
                emit(node, "pixel_unshuffle", src, m.downscale_factor)
                continue
            if type(m) is nn.Unflatten and type(m.dim) is int and m.dim > 0:
                emit(node, "unflatten", src, m.dim, *m.unflattened_size)
                continue
            if type(m) is nn.Upsample:
                resize(node, src, m.size, m.scale_factor, m.mode, m.align_corners, m.recompute_scale_factor)
                continue
            if type(m) in (nn.ReLU, nn.ReLU6) and not m.inplace:
                emit(node, "relu" if type(m) is nn.ReLU else "relu6", src)
                continue
            if type(m) is nn.Flatten and m.start_dim > 0 and m.end_dim == -1:
                emit(node, "flatten", src, m.start_dim)
                continue
            avg = (nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d)
            maximum = (nn.AdaptiveMaxPool1d, nn.AdaptiveMaxPool2d, nn.AdaptiveMaxPool3d)
            if type(m) in avg + maximum and not getattr(m, "return_indices", False):
                dims = 1 + (avg + maximum).index(type(m)) % 3
                shape = (m.output_size,) * dims if type(m.output_size) is int else m.output_size
                emit(node, "adaptive", src, int(type(m) in maximum), *shape)
                continue
            if type(m) in (nn.MaxPool2d, nn.AvgPool2d) and not m.ceil_mode:
                pool = (*_pair(m.kernel_size), *_pair(m.stride), *_pair(m.padding))
                if type(m) is nn.MaxPool2d and not m.return_indices and _pair(m.dilation) == (1, 1):
                    emit(node, "maxpool", src, *pool)
                    continue
                if type(m) is nn.AvgPool2d and m.divisor_override is None:
                    emit(node, "avgpool", src, *pool, int(m.count_include_pad))
                    continue
        if kind in ("call_function", "call_method"):
            if op is F.interpolate:
                resize(node, src, *args[1:], **kw)
                continue
            if op in (F.adaptive_avg_pool2d, F.adaptive_max_pool2d) and len(args) == 2 and kw in ({}, {"return_indices": False}):
                emit(node, "adaptive", src, int(op is F.adaptive_max_pool2d), *_pair(args[1]))
                continue
            if op in (operator.add, torch.add, "add", operator.mul, "mul", torch.mul,
                      operator.sub, "sub", torch.sub) and len(args) == 2 and kw in ({}, {"alpha": 1}):
                name = "add" if op in (operator.add, torch.add, "add") else "mul" if op in (operator.mul, torch.mul, "mul") else "sub"
                if isinstance(args[1], torch.fx.Node):
                    emit(node, name, src, source(args[1]))
                else:
                    emit(node, name + "_scalar", src, *_number(args[1]))
                continue
            if op in ("reshape", "view", torch.reshape) and not kw:
                dims = args[1] if len(args)==2 and isinstance(args[1], (list,tuple)) else args[1:]
                if len(dims)==2 and dims[1]==-1 and sizes.get(dims[0]) == (src, 0):
                    emit(node, "flatten", src, 1)
                    continue
            if op in (F.relu, F.relu6, torch.relu, "relu") and len(args) == 1 and kw in ({}, {"inplace": False}):
                emit(node, "relu6" if op is F.relu6 else "relu", src)
                continue
            if op in ("flatten", torch.flatten) and set(kw) <= {"start_dim", "end_dim"}:
                start = kw.get("start_dim", args[1] if len(args) > 1 else 0)
                end = kw.get("end_dim", args[2] if len(args) > 2 else -1)
                if type(start) is int and start > 0 and end == -1:
                    emit(node, "flatten", src, start)
                    continue
        raise ValueError(f"unsupported operation at {node.format_node()}")
    raise ValueError("missing graph output")


def _hf_weights(source):
    """Read an evaluation module or a local SafeTensors directory. Never run remote code."""
    if isinstance(source, nn.Module):
        if any(m.training for m in source.modules()):
            raise ValueError("export requires model.eval()")
        return source.config.to_dict(), dict(source.state_dict())
    directory = Path(source)
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    index = directory / "model.safetensors.index.json"
    if not index.exists():
        return cfg, load_file(directory / "model.safetensors")
    mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    weights = {}
    for filename in sorted(set(mapping.values())):
        if (Path(filename).name != filename or not filename.endswith(".safetensors")
                or "/" in filename or chr(92) in filename or ":" in filename):
            raise ValueError("expected local SafeTensors shard name")
        shard = load_file(directory / filename)
        if any(mapping.get(k) != filename for k in shard):
            raise ValueError("unexpected tensor in shard")
        weights.update(shard)
    if weights.keys() != mapping.keys():
        raise ValueError("incomplete SafeTensors index")
    return cfg, weights


def _hf_dimensions(c):
    values = [c[k] for k in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads")]
    if any(type(v) is not int or v <= 0 for v in values) or values[0] % values[-1]:
        raise ValueError("invalid transformer dimensions")
    if c.get("head_dim", values[0] // values[-1]) != values[0] // values[-1]:
        raise ValueError("custom head dimensions are unsupported")
    return values


def _save_hf(weights, path, key, spec):
    if not weights or any(t.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
                          for t in weights.values()):
        raise ValueError("expected floating point model weights")
    dtype = next(iter(weights.values())).dtype
    if any(t.dtype != dtype for t in weights.values()):
        raise ValueError("expected a uniform floating point dtype")
    tensors = {name: value.detach().cpu().contiguous() for name, value in weights.items()}
    save_file(tensors, str(path), metadata={key: " ".join(map(str, spec))})


def export_qwen2(source, path):
    """Bundle an eval Qwen2ForCausalLM or a local HF SafeTensors directory."""
    c, weights = _hf_weights(source)
    d, mid, n, heads = _hf_dimensions(c)
    kv = c.get("num_key_value_heads", heads)
    rope = c.get("rope_parameters") or {}
    if (c.get("model_type") != "qwen2" or c.get("hidden_act", "silu") != "silu"
            or c.get("use_sliding_window") or c.get("rope_scaling")
            or rope.get("rope_type", "default") != "default"
            or any(kind != "full_attention" for kind in (c.get("layer_types") or []))
            or kv <= 0 or heads % kv or (d // heads) % 2):
        raise ValueError("expected Qwen2 with SiLU, full attention and standard RoPE")
    tied = c.get("tie_word_embeddings", False)
    if tied and "lm_head.weight" in weights:
        if not torch.equal(weights.pop("lm_head.weight"), weights["model.embed_tokens.weight"]):
            raise ValueError("tied LM head differs from embedding weight")
    if len(weights) != 12 * n + 2 + (not tied):
        raise ValueError("expected Qwen2ForCausalLM weights")
    theta = rope.get("rope_theta", c.get("rope_theta", 10000.0))
    spec = [c["vocab_size"], d, mid, n, heads, kv, theta, c.get("rms_norm_eps", 1e-6), str(tied).lower()]
    _save_hf(weights, path, "xiyiml.qwen2.v1", spec)


def export_hf_classifier(source, path):
    """Export ViTForImageClassification or RobertaForSequenceClassification."""
    c, weights = _hf_weights(source)
    d, mid, n, heads = _hf_dimensions(c)
    kind = c["model_type"]
    if c.get("hidden_act", "gelu") != "gelu" or c.get("is_decoder") or c.get("add_cross_attention"):
        raise ValueError("expected a GELU encoder")
    if kind == "vit":
        if not c.get("qkv_bias", True):
            raise ValueError("ViT requires qkv_bias=True")
        image, patch = c["image_size"], c["patch_size"]
        if type(image) is not int or type(patch) is not int or patch <= 0 or image % patch:
            raise ValueError("expected a square image divisible by the square ViT patch size")
        extra = [image, patch, c["num_channels"]]
        classes = weights["classifier.weight"].shape[0]
        count = 8
    elif kind == "roberta":
        if c.get("position_embedding_type", "absolute") != "absolute":
            raise ValueError("expected absolute position embeddings")
        extra = [c["vocab_size"], c["max_position_embeddings"], c["type_vocab_size"], c["pad_token_id"]]
        classes = weights["classifier.out_proj.weight"].shape[0]
        count = 9
    else:
        raise ValueError("expected ViTForImageClassification or RobertaForSequenceClassification")
    if len(weights) != 16 * n + count:
        raise ValueError("unexpected encoder classifier weights")
    spec = [kind, d, mid, n, heads, c["layer_norm_eps"], classes, *extra]
    _save_hf(weights, path, "xiyiml.classifier.v1", spec)
