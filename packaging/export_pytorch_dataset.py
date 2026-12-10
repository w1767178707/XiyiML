"""Export samples from a locally installed PyTorch domain library for offline XiyiML use."""
import argparse
import importlib
import itertools
import json
import os
from pathlib import Path
import struct
import tempfile

MAGIC = b"XIYIDAT1"


def integer(n):
    return struct.pack("<Q", n)


def blob(out, data):
    out.write(integer(len(data)))
    out.write(data)


def string(out, value):
    blob(out, value.encode("utf-8"))


def array(out, dtype, shape, data):
    string(out, dtype)
    out.write(integer(len(shape)))
    for n in shape:
        out.write(integer(n))
    blob(out, data)


def write_value(out, value, remaining, depth=0):
    import numpy as np
    import torch

    remaining[0] -= 1
    if depth > 64 or remaining[0] < 0:
        raise ValueError("sample exceeds the nesting or node limit")
    if value is None:
        out.write(b"N")
    elif isinstance(value, bool):
        out.write(b"B" + bytes([value]))
    elif isinstance(value, int):
        out.write(b"I" + struct.pack("<q", value))
    elif isinstance(value, float):
        out.write(b"F" + struct.pack("<d", value))
    elif isinstance(value, str):
        out.write(b"S")
        string(out, value)
    elif isinstance(value, bytes):
        out.write(b"Y")
        blob(out, value)
    elif torch.is_tensor(value):
        if type(value) is not torch.Tensor:
            raise TypeError(f"tensor subclass needs an explicit metadata adapter: {type(value).__name__}")
        if value.layout != torch.strided or value.is_quantized:
            raise TypeError(f"unsupported tensor layout or quantization: {value.layout}, {value.dtype}")
        tensor = value.detach().cpu().resolve_conj().resolve_neg().contiguous()
        if tensor.dtype == torch.bfloat16:
            data = tensor.view(torch.int16).numpy().astype("<i2", copy=False)
            out.write(b"A")
            array(out, "bf16", tensor.shape, data.tobytes())
        else:
            remaining[0] += 1
            write_value(out, tensor.numpy(), remaining, depth)
    elif isinstance(value, (np.ndarray, np.generic)):
        if isinstance(value, np.ma.MaskedArray):
            raise TypeError("masked arrays require an explicit mask")
        a = np.asarray(value)
        if a.dtype.name not in {"bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float16", "float32", "float64", "complex64", "complex128"}:
            raise TypeError(f"unsupported array dtype {a.dtype}")
        out.write(b"A")
        array(out, a.dtype.name, a.shape, a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes(order="C"))
    elif isinstance(value, (tuple, list, dict)):
        if isinstance(value, tuple) and hasattr(value, "_fields"):
            raise TypeError("named tuples require an explicit field adapter")
        out.write(b"D" if isinstance(value, dict) else b"T" if isinstance(value, tuple) else b"L")
        out.write(integer(len(value)))
        if isinstance(value, dict):
            for k, v in value.items():
                write_value(out, k, remaining, depth+1)
                write_value(out, v, remaining, depth+1)
        else:
            for item in value:
                write_value(out, item, remaining, depth+1)
    else:
        from PIL import Image
        if not isinstance(value, Image.Image):
            raise TypeError(f"unsupported sample object {type(value).__qualname__}")
        out.write(b"P")
        string(out, value.mode)
        write_value(out, np.asarray(value), remaining, depth+1)
        palette = value.getpalette("RGBA") if value.palette else None
        write_value(out, bytes(palette) if palette is not None else None, remaining, depth+1)
        write_value(out, value.info.get("transparency"), remaining, depth+1)


def export(samples, destination, max_record_bytes=256 * 1024**2):
    """Write one independent, sequentially readable file. Existing files are preserved."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        path = Path(tmp) / "samples"
        count = 0
        with path.open("wb") as f:
            f.write(MAGIC)
            for count, sample in enumerate(samples, 1):
                # Spool each record directly to the seekable output file.
                start = f.tell()
                f.write(integer(0))
                try:
                    write_value(f, sample, [1_000_000])
                    end = f.tell()
                    size = end - start - 8
                    if size > max_record_bytes:
                        raise ValueError("sample exceeds --max-record-bytes")
                except Exception as e:
                    raise ValueError(f"sample {count-1}: {e}") from e
                f.seek(start)
                f.write(integer(size))
                f.seek(end)
            f.write(integer(0))
        os.link(path, destination)
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain", choices=["vision", "audio", "text"])
    p.add_argument("name")
    p.add_argument("destination", type=Path)
    p.add_argument("--kwargs-file", type=Path, required=True, help="UTF-8 JSON constructor arguments for one dataset and one split")
    p.add_argument("--limit", type=int)
    p.add_argument("--max-record-bytes", type=int, default=256 * 1024**2)
    args = p.parse_args()
    if args.limit is not None and args.limit < 0 or args.max_record_bytes <= 0:
        p.error("invalid sample count or record size")
    catalog = Path(__file__).resolve().parents[1] / "datasets/pytorch-catalog.tsv"
    if (args.domain, args.name) not in {tuple(line.split("\t")[:2]) for line in catalog.read_text("utf-8").splitlines()[1:]}:
        p.error("unknown dataset name")
    kwargs = json.loads(args.kwargs_file.read_text("utf-8-sig"))
    dataset = getattr(importlib.import_module("torch"+args.domain+".datasets"), args.name)(**kwargs)
    if isinstance(dataset, tuple):
        p.error("constructor returned multiple datasets; select a single split in --kwargs-file")
    samples = iter(dataset)
    if args.limit is not None:
        samples = itertools.islice(samples, args.limit)
    print(f"{export(samples, args.destination, args.max_record_bytes)} samples -> {args.destination}")


if __name__ == "__main__":
    main()
