"""Convert XiyiML's sequential NIR exports to Lynxi or Lava-DL via SpikingJelly."""
import argparse
import importlib
import math
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile


def dependency(name):
    try:
        return importlib.import_module(name)
    except (ImportError, OSError, AttributeError) as exc:
        raise RuntimeError(f"cannot load {name}: {exc}") from exc


def require(condition, message):
    if not condition:
        raise ValueError(message)


def text(value):
    return value.decode("utf8") if isinstance(value, bytes) else str(value)


@dataclass
class Layer:
    name: str
    kind: str
    options: dict


@dataclass
class Network:
    input_shape: tuple
    output_shape: tuple
    layers: list


def ordered_nodes(graph):
    require(text(graph["type"][()]) == "NIRGraph", "expected NIRGraph")
    nodes = graph["nodes"]
    kinds = {name: text(node["type"][()]) for name, node in nodes.items()}
    sources = [key for key, kind in kinds.items() if kind == "Input"]
    require(len(sources) == 1 and list(kinds.values()).count("Output") == 1,
            "need exactly one Input and Output")
    edges = graph["edges"]
    require(edges.shape == (len(nodes)-1, 2), "expected a single chain of edges")
    successor = {}
    targets = set()
    for pair in edges[()]:
        a, b = map(text, pair)
        require(a in nodes and b in nodes and a not in successor and b not in targets,
                "invalid edge, branch or merge")
        successor[a] = b
        targets.add(b)
    key = sources[0]
    seen = set()
    ordered = []
    while key is not None:
        require(key not in seen, "cycle in NIR graph")
        seen.add(key)
        ordered.append((key, kinds[key], nodes[key]))
        key = successor.get(key)
    require(len(ordered) == len(nodes) and ordered[-1][1] == "Output",
            "disconnected graph or misplaced output")
    return ordered


def ints(group, key, size=None):
    value = group[key]
    require(value.dtype.kind in "iu" and value.ndim <= 1 and value.size > 0,
            f"{group.name}: expected integer {key}")
    values = tuple(map(int, value[()].reshape(-1)))
    require(size is None or len(values) == size, f"{group.name}: invalid {key} size")
    return values


def neuron_options(group, shape, kind, dt):
    np = dependency("numpy")

    def scalar(key):
        field = group[key]
        require(field.shape == shape and field.dtype.kind == "f",
                f"{group.name}: invalid {key} shape or type")
        values = field[()]
        v = float(values.flat[0])
        require(math.isfinite(v) and np.all(values == v), f"{group.name}: need uniform finite {key}")
        return v

    threshold = scalar("v_threshold")
    require(threshold > 0 and scalar("v_reset") == 0, f"{group.name}: need positive threshold and zero hard reset")
    options = dict(v_threshold=threshold, v_reset=0., step_mode="m")
    r = scalar("r")
    if kind == "IF":
        require(math.isclose(r, 1. / dt, rel_tol=1e-6), f"{group.name}: IF resistance disagrees with dt")
    else:
        tau = scalar("tau") / dt
        decay = math.isclose(r, 1., rel_tol=1e-6)
        require(math.isfinite(tau) and tau > 1 and scalar("v_leak") == 0 and
                (decay or math.isclose(r, tau, rel_tol=1e-6)),
                f"{group.name}: invalid LIF parameters or dt")
        options.update(tau=tau, decay_input=decay)
    return options


def lower(name, kind, node, shape, dt):
    np = dependency("numpy")
    out = shape
    options = {}
    if kind in ("Linear", "Affine", "Conv2d"):
        def tensor(key):
            field = node[key]
            require(field.dtype.kind == "f" and all(field.shape), f"{name}: invalid {key} dtype or shape")
            data = np.asarray(field[()], dtype=np.float32)
            require(np.isfinite(data).all(), f"{name}: {key} overflows F32 or is nonfinite")
            return data

        w = tensor("weight")
        require(w.ndim == (4 if kind == "Conv2d" else 2) and w.shape[1] == shape[0],
                f"{name}: invalid weight shape")
        require((kind == "Linear") == ("bias" not in node), f"{name}: invalid bias field")
        b = tensor("bias") if "bias" in node else None
        require(b is None or b.shape == (w.shape[0],), f"{name}: invalid bias shape")
        options.update(weight=w, bias=b if b is not None and b.any() else None)
        if kind != "Conv2d":
            require(len(shape) == 1, f"{name}: Linear requires a vector")
            out = (w.shape[0],)
    if kind in ("Conv2d", "AvgPool2d"):
        require(len(shape) == 3, f"{name}: expected CHW input")
        stride, padding = ints(node, "stride", 2), ints(node, "padding", 2)
        if kind == "Conv2d":
            require(ints(node, "groups", 1) == (1,) and ints(node, "input_shape", 2) == shape[1:],
                    f"{name}: require matching ungrouped Conv2d")
            dilation, kernel = ints(node, "dilation", 2), w.shape[2:]
            options["dilation"] = dilation
        else:
            dilation, kernel = (1, 1), ints(node, "kernel_size", 2)
            require(all(2*p <= k for p, k in zip(padding, kernel)), f"{name}: excessive pool padding")
        require(min(stride + dilation + kernel) > 0 and min(padding) >= 0, f"{name}: invalid spatial parameters")
        options.update(stride=stride, padding=padding, kernel_size=kernel)
        spatial = tuple((s + 2*p - d*(k-1) - 1)//a + 1
                        for s, p, d, k, a in zip(shape[1:], padding, dilation, kernel, stride))
        require(min(spatial) > 0, f"{name}: empty output")
        out = (w.shape[0] if kind == "Conv2d" else shape[0], *spatial)
    elif kind == "Flatten":
        start, end = (ints(node, k, 1)[0] for k in ("start_dim", "end_dim"))
        require(ints(node, "input_type") == shape and start in (0, -len(shape)) and end in (-1, len(shape)-1),
                f"{name}: require a full-frame Flatten")
        out = (math.prod(shape),)
    elif kind in ("IF", "LIF"):
        options = neuron_options(node, shape, kind, dt)
    elif kind not in ("Linear", "Affine"):
        raise ValueError(f"{name}: unsupported NIR node {kind}")
    return Layer(name, kind, options), out


def load_nir(path, dt):
    """Validate and read a sequential XiyiML NirGraph::save file."""
    require(math.isfinite(dt) and dt > 0, "dt must be finite and positive")
    h5py = dependency("h5py")
    with h5py.File(path, "r") as f:
        require(text(f["version"][()]).startswith("1.0."), "expected NIR 1.0.x")
        ordered = ordered_nodes(f["node"])
        shape = frame = ints(ordered[0][2], "shape")
        require(min(frame) > 0 and len(frame) <= 3, "expected positive frame dimensions, rank at most three")
        layers = []
        for name, kind, node in ordered[1:-1]:
            layer, shape = lower(name, kind, node, shape, dt)
            layers.append(layer)
        require(shape == ints(ordered[-1][2], "shape"), "output shape mismatch")
        require(any(x.kind in ("IF", "LIF") for x in layers), "expected at least one IF or LIF")
        return Network(frame, shape, layers)


def validate_target(net, target, scale=64):
    if target == "lynxi":
        return
    require(target == "lava", "unknown target")
    require(type(scale) is int and scale > 0, "scale must be a positive integer")
    expect_cell = False
    rank = len(net.input_shape)
    for layer in net.layers:
        name, kind, options = layer.name, layer.kind, layer.options
        if expect_cell:
            require(kind in ("IF", "LIF") and not options.get("decay_input", False),
                    f"{name}: Lava-DL requires IF or LIF without input decay immediately after a synapse")
            mantissa = options["v_threshold"] * scale
            require(math.isfinite(mantissa) and mantissa >= 1,
                    f"{name}: Lava-DL threshold cannot be represented at scale {scale}")
            expect_cell = False
        elif kind == "Flatten":
            require(rank == 3, f"{name}: Slayer Flatten requires a CHW frame")
            rank = 1
        else:
            require(kind in ("Linear", "Affine", "Conv2d") and options["bias"] is None,
                    f"{name}: Lava-DL requires bias-free dense/conv pairs or Flatten")
            expect_cell = True
    require(not expect_cell, "Lava-DL requires a neuron after the final synapse")


def to_spikingjelly(net, scale=64):
    """Build only validated layers. Native Linear operates on flattened T*B."""
    torch = dependency("torch")
    layer = dependency("spikingjelly.activation_based.layer")
    neuron = dependency("spikingjelly.activation_based.neuron")
    modules = []
    for spec in net.layers:
        options = spec.options.copy()
        if spec.kind in ("IF", "LIF"):
            cls = neuron.IFNode if spec.kind == "IF" else neuron.LIFNode
            module = cls(**options)
            # This spelling belongs to SpikingJelly's to_lava_neuron_param_dict.
            module.lava_s_cale = scale
        elif spec.kind in ("AvgPool2d", "Flatten"):
            module = getattr(layer, spec.kind)(**options)
        else:
            w, b = options.pop("weight"), options.pop("bias")
            cls = layer.Conv2d if spec.kind == "Conv2d" else torch.nn.Linear
            module = cls(w.shape[1], w.shape[0], bias=b is not None, **options).float()
            with torch.no_grad():
                module.weight.copy_(torch.from_numpy(w))
                if b is not None:
                    module.bias.copy_(torch.from_numpy(b))
        modules.append(module)
    return modules


def to_lynxi(net, steps):
    """Return the host-side multi-step module accepting [T*B, ...]."""
    require(steps > 0, "steps must be positive")
    torch = dependency("torch")
    exchange = dependency("spikingjelly.activation_based.lynxi_exchange")
    modules = to_spikingjelly(net)
    # torch.nn.Linear already accepts T*B. Avoid the exchange's fallback path.
    for i, module in enumerate(modules):
        if not isinstance(module, torch.nn.Linear):
            modules[i] = exchange.to_lynxi_supported_module(module, steps)
    return torch.nn.Sequential(*modules).eval()


def _lava_thresholds(blocks, mode):
    """Apply the same threshold to Slayer's reset dynamics and spike output."""
    require(mode in ("slayer", "inclusive"), "unknown Lava-DL threshold mode")
    if mode == "inclusive":
        for block in blocks:
            neuron = getattr(block, "neuron", None)
            if neuron is not None:
                require(hasattr(neuron, "threshold_eps"),
                        "this Slayer neuron lacks configurable threshold_eps")
                neuron.threshold_eps = 0.


def to_lava(net, scale=64, *, threshold_mode="slayer"):
    """Set threshold_mode='inclusive' for XiyiML equality in host simulation."""
    validate_target(net, "lava", scale)
    dependency("lava.lib.dl.slayer")
    exchange = dependency("spikingjelly.activation_based.lava_exchange")
    if not hasattr(exchange, "to_lava_blocks"):
        raise RuntimeError("SpikingJelly lacks to_lava_blocks. Check the Lava-DL installation.")
    blocks = exchange.to_lava_blocks(to_spikingjelly(net, scale))
    _lava_thresholds(blocks, threshold_mode)
    return blocks


def reload_lava(path, *, threshold_mode="slayer"):
    """Reopen a bridge export with the same time alignment as to_lava."""
    torch = dependency("torch")
    auto = dependency("lava.lib.dl.slayer.auto")

    class Reader(auto.SequentialNetwork):
        def __init__(self):
            try:
                super().__init__(str(path), persistent_state=True)
            finally:
                if hasattr(self, "handle"):
                    self.handle.close()

        # Slayer 0.6.0 dispatches 'conv' to a missing conv_block method.
        # Limit the fallback to this bridge's bias-free CUBA convolutions.
        def conv_block(self, layer):
            if hasattr(super(), "conv_block"):
                return super().conv_block(layer)
            require(text(layer["neuron/type"][()]) == "CUBA" and
                    "bias" not in layer and "delay" not in layer,
                    "expected a bias-free CUBA convolution without delays")
            neuron, blocks = auto.get_classes("CUBA")
            params = auto.get_neuron_params(layer["neuron"], neuron)
            params["persistent_state"] = self.persistent_state
            block = blocks.Conv(
                params, in_features=int(layer["inChannels"][()]),
                out_features=int(layer["outChannels"][()]),
                kernel_size=ints(layer, "kernelSize", 2), stride=ints(layer, "stride", 2),
                padding=ints(layer, "padding", 2), dilation=ints(layer, "dilation", 2),
                groups=int(layer["groups"][()]), delay_shift=False,
            )
            weight = torch.as_tensor(layer["weight"][()], dtype=torch.float32).unsqueeze(-1)
            require(weight.shape == block.synapse.weight.shape, "invalid Lava-DL conv weights")
            with torch.no_grad():
                block.synapse.weight.copy_(weight / block.neuron.w_scale)
            return block

    model = Reader()
    _lava_thresholds(model.blocks, threshold_mode)
    for block in model.blocks:
        # The file omits this flag. SpikingJelly exports with delay_shift=False,
        # whereas the default Slayer reader adds a step to each dense layer.
        if hasattr(block, "delay_shift"):
            block.delay_shift = False
    return model.eval()


def export(net, target, output, steps, batch, scale):
    require(steps > 0 and batch > 0, "steps and batch must be positive")
    validate_target(net, target, scale)
    require(not output.exists(), f"output already exists: {output}")
    torch = dependency("torch")
    if target == "lynxi":
        dependency("lyngor")
        dependency("lynpy")
        exchange = dependency("spikingjelly.activation_based.lynxi_exchange")
        if not hasattr(exchange, "compile_lynxi_model"):
            raise RuntimeError("SpikingJelly lacks compile_lynxi_model. Check lyngor and lynpy.")
        model = to_lynxi(net, steps)
        shape = torch.Size([steps * batch, *net.input_shape])
        return exchange.compile_lynxi_model(str(output), model, input_shape_dict={"x": shape})
    blocks = to_lava(net, scale)
    # Slayer blocks initialize their output shapes on the first execution.
    with torch.no_grad():
        model = torch.nn.Sequential(*blocks).eval()
        y = model(torch.zeros(batch, *net.input_shape, steps, dtype=torch.float32))
        require(tuple(y.shape) == (batch, *net.output_shape, steps), "Lava-DL output shape mismatch")
    h5py = dependency("h5py")
    # A failed export must not leave a partial file that looks deployable.
    fresh = h5py.File(output, "x")
    try:
        with fresh as f:
            group = f.create_group("layer")
            for index, block in enumerate(blocks):
                block.export_hdf5(group.create_group(str(index)))
    except Exception:
        output.unlink(missing_ok=True)
        raise
    return output


def _capture(path, input_shape, output_shape):
    np = dependency("numpy")
    data = np.load(path, allow_pickle=False)
    require(isinstance(data, np.lib.npyio.NpzFile), "capture must be an NPZ archive")

    def array(key, dims):
        require(data.files.count(key) == 1, f"capture requires one {key} array")
        values = data[key]
        require(values.shape == dims, f"{key} shape {values.shape}, expected {dims}")
        require(values.dtype.kind in "buif" and np.isfinite(values).all(),
                f"{key} must contain finite real values")
        return values

    with data:
        with np.errstate(over="ignore"):
            drive = np.ascontiguousarray(array("inputs", input_shape), dtype=np.float32)
        require(np.isfinite(drive).all() and drive.any(), "need nonzero finite F32 drive")
        return drive, array("outputs", output_shape)


def simulate(net, target, steps, batch, scale=64, *, threshold_mode="slayer", capture=None):
    """Replay a single sequence from reset. A capture match cannot prove device provenance."""
    torch = dependency("torch")
    require(steps > 0 and batch > 0, "steps and batch must be positive")
    validate_target(net, target, scale)

    def shape(frame):
        return (steps * batch, *frame) if target == "lynxi" else (batch, *frame, steps)

    expected = shape(net.output_shape)
    if capture is None:
        x = torch.zeros(shape(net.input_shape), dtype=torch.float32)
    else:
        drive, observed = _capture(capture, shape(net.input_shape), expected)
        x = torch.from_numpy(drive)

    with torch.no_grad():
        if target == "lynxi":
            model = to_lynxi(net, steps)
        else:
            model = torch.nn.Sequential(*to_lava(net, scale, threshold_mode=threshold_mode)).eval()
        y = model(x)
        require(tuple(y.shape) == expected, "unexpected converted output shape")
        require(torch.isfinite(y).all(), "nonfinite CPU simulation output")
    if capture is not None:
        # Compare every sample, including silent frames. Equal spike counts can hide delays.
        np = dependency("numpy")
        reference = y.numpy()
        mismatch = observed != reference
        if mismatch.any():
            at = tuple(int(i) for i in np.unravel_index(mismatch.argmax(), expected))
            raise ValueError(f"{mismatch.sum()} mismatches, first at {at}, "
                             f"observed {observed[at]}, expected {reference[at]}")
        require(reference.any(), "all outputs silent, use a stronger probe to verify firing")
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nir", type=Path)
    parser.add_argument("--dt", type=float, required=True, help="same time increment as in the Rust exporter")
    parser.add_argument("--target", choices=("lynxi", "lava"), required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--scale", type=int, default=64, help="Lava-DL quantization scale")
    parser.add_argument("--threshold-mode", choices=("slayer", "inclusive"), default="slayer",
                        help="Lava-DL host simulation only: use inclusive for firing at equality")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="validate only, without loading SDKs")
    action.add_argument("--simulate", action="store_true", help="run the converted model on CPU")
    action.add_argument("--verify-capture", type=Path, metavar="TRACE.npz",
                        help="compare captured inputs and outputs with a fresh CPU simulation")
    action.add_argument("--output", type=Path, help="new Lynxi output directory or Lava-DL network file")
    args = parser.parse_args()
    try:
        require(min(args.steps, args.batch, args.scale) > 0, "steps, batch and scale must be positive")
        require(args.threshold_mode == "slayer" or (args.target == "lava" and (args.simulate or args.verify_capture)),
                "inclusive threshold mode requires --target lava with --simulate or --verify-capture")
        net = load_nir(args.nir, args.dt)
        validate_target(net, args.target, args.scale)
        print(f"validated {args.target} structure: {net.input_shape} -> {net.output_shape}, {len(net.layers)} layers")
        if args.check:
            return
        if args.output:
            result = export(net, args.target, args.output, args.steps, args.batch, args.scale)
            print(f"SDK output: {result}")
            return
        shape = simulate(net, args.target, args.steps, args.batch, args.scale,
                         threshold_mode=args.threshold_mode, capture=args.verify_capture)
        if args.verify_capture:
            print(f"Offline capture matched exactly {shape}. Hardware provenance unverified.")
        else:
            print(f"CPU simulation output shape: {shape}")
    except (BadZipFile, EOFError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
