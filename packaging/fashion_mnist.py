"""Package all four official Fashion-MNIST IDX files and optionally refresh the offline subset."""
import argparse
import gzip
import hashlib
import os
from pathlib import Path
import struct
import tempfile
from urllib.request import urlopen
import zipfile


ROOT = Path(__file__).resolve().parents[1]
REV = "b2617bb6d3ffa2e429640350f613e3291e10b141"
BASE = f"https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/{REV}/data/fashion/"
CHECKSUMS = {
    "train-images-idx3-ubyte": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte": "bb300cfdad3c16e7a12a480ee83cd310",
}


def load(name, cache):
    path = cache / (name + ".gz") if cache is not None else None
    if path is not None and path.is_file():
        encoded = path.read_bytes()
    else:
        with urlopen(BASE + name + ".gz", timeout=180) as stream:
            encoded = stream.read()
    if hashlib.md5(encoded).hexdigest() != CHECKSUMS[name]:
        raise ValueError(f"checksum differs from the upstream archive for {name}")
    return gzip.decompress(encoded)


def sample(images, labels, per_class):
    magic, count, rows, cols = struct.unpack_from(">4I", images)
    if (magic, rows, cols) != (2051, 28, 28) or struct.unpack_from(">2I", labels) != (2049, count):
        raise ValueError("unexpected IDX headers")
    if len(images) != 16 + count * 784 or len(labels) != 8 + count:
        raise ValueError("incorrect IDX payload sizes")
    classes = [0] * 10
    pixels = bytearray()
    targets = bytearray()
    for i, label in enumerate(labels[8:]):
        if classes[label] < per_class:
            start = 16 + i * 784
            pixels.extend(images[start:start + 784])
            targets.append(label)
            classes[label] += 1
    if classes != [per_class] * 10:
        raise ValueError("missing samples for one or more classes")
    return struct.pack(">4I", 2051, len(targets), 28, 28) + pixels, struct.pack(">2I", 2049, len(targets)) + targets


def build(output, cache, subset_dir):
    files = {name: load(name, cache) for name in CHECKSUMS}
    files["LICENSE"] = (ROOT / "datasets/fashion-mnist/LICENSE").read_bytes()
    files["SOURCE.txt"] = (
        "Fashion-MNIST by Han Xiao, Kashif Rasul and Roland Vollgraf, Zalando SE (2017).\n"
        f"Source: https://github.com/zalandoresearch/fashion-mnist/tree/{REV}/data/fashion\n"
        "The four original IDX payloads are distributed decompressed, without changes.\n"
        "train contains 60000 images; t10k contains 10000 test images.\n"
    ).encode("utf-8")
    output.mkdir(exist_ok=True, parents=True)
    destination = output / "xiyiml-fashion-mnist-idx.zip"
    with tempfile.TemporaryDirectory(dir=output) as staging:
        partial = Path(staging) / destination.name
        with zipfile.ZipFile(partial, "w") as archive:
            for name, data in files.items():
                entry = zipfile.ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)
        os.replace(partial, destination)
    if subset_dir is not None:
        subset_dir.mkdir(parents=True, exist_ok=True)
        for stem, prefix, size in (("train", "train", 100), ("t10k", "test", 20)):
            pixels, targets = sample(files[f"{stem}-images-idx3-ubyte"], files[f"{stem}-labels-idx1-ubyte"], size)
            (subset_dir / f"{prefix}-images.idx3").write_bytes(pixels)
            (subset_dir / f"{prefix}-labels.idx1").write_bytes(targets)
    print(destination, hashlib.sha256(destination.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, help="optional directory containing the four original .gz files")
    parser.add_argument("--subset-dir", type=Path, help="optional destination for the classroom IDX subset")
    args = parser.parse_args()
    build(args.output, args.cache, args.subset_dir)
