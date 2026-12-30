"""Convert extracted Bullying10K packets to SpikingJelly train/test NPZ folders."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np


CATEGORIES = (
    "handshake", "slapping", "punching", "walking", "fingerguess",
    "strangling", "greeting", "pushing", "hairgrabs", "kicking",
)


def recordings(source):
    """Match SpikingJelly 2.1.0 enumeration before any conversion or splitting."""
    def fail(err):
        raise err

    # Deliberately unsorted: changing order changes the held-out samples.
    for name in os.listdir(source):
        if name.startswith(".") or name.endswith(".json"):
            continue
        folder = source / name
        if name not in CATEGORIES or not folder.is_dir() or folder.is_symlink():
            raise ValueError(f"unexpected category: {folder}")

        for directory, dirs, files in os.walk(folder, onerror=fail):
            base = Path(directory)
            if any((base / sub).is_symlink() for sub in dirs):
                raise ValueError(f"unexpected directory link in {base}")
            for filename in files:
                path = base / filename
                if (filename.startswith(".") or path.suffix.lower() != ".npy"
                        or path.is_symlink() or not path.is_file()):
                    raise ValueError(f"expected a regular NPY recording: {path}")
                yield path.relative_to(source).as_posix(), path


def columns(path, trusted_pickle):
    # Reading the NPY header directly also rejects a raw pickle renamed to .npy.
    with path.open("rb") as f:
        try:
            array = np.lib.format.read_array(f, allow_pickle=trusted_pickle)
        except ValueError as exc:
            if not trusted_pickle and "allow_pickle" in str(exc):
                raise ValueError(f"{path}: object array requires --trusted-pickle") from exc
            raise
    if array.dtype.names and len(array.dtype.names) >= 4:
        values = [array[name].reshape(-1) for name in array.dtype.names[:4]]
    elif array.dtype.kind == "O":
        # Original files contain packets of variable length and optional extra fields.
        rows = [event for packet in array for event in packet]
        values = [np.asarray([row[i] for row in rows]) for i in range(4)]
    elif array.ndim >= 2 and array.shape[-1] >= 4:
        values = [array[..., i].reshape(-1) for i in range(4)]
    else:
        raise ValueError(f"{path}: expected packets of (t, x, y, p, ...) events")

    # Match the Rust event decoder's 128 MiB budget at 32 bytes per event.
    if values[0].size > (128 << 20) // 32:
        raise ValueError(f"{path}: too many events for a single XiyiML recording")
    result = {}
    for key, col, limit, dtype in zip("txyp", values, (2**64, 346, 260, 2), ("u8", "u2", "u2", "u1")):
        if (col.ndim != 1 or col.size != values[0].size or col.dtype.kind not in "buif" or
                (col.dtype.kind == "f" and not np.all(np.isfinite(col) & (col == np.floor(col)))) or
                (col.size and (col.min().item() < 0 or col.max().item() >= limit))):
            raise ValueError(f"{path}: invalid {key} column")
        result[key] = col.astype(dtype, copy=False)
    times = result["t"]
    if np.any(times[1:] < times[:-1]):
        raise ValueError(f"{path}: timestamps must be nondecreasing")
    return result


def prepare(source, output, *, trusted_pickle=False, order=None):
    source = Path(source).resolve(strict=True)
    output = Path(output).resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError("choose a new output directory outside the extracted tree")
    files = dict(recordings(source))
    if not files:
        raise ValueError("no Bullying10K recordings found")
    names = list(files) if order is None else json.loads(Path(order).read_text(encoding="utf-8"))
    if (not isinstance(names, list) or not all(isinstance(x, str) for x in names)
            or len(names) != len(files) or set(names) != files.keys()):
        raise ValueError("order manifest must contain every relative recording path exactly once")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        target = Path(staging) / "raw"
        for split in ("train", "test"):
            for label in range(len(CATEGORIES)):
                (target / split / str(label)).mkdir(parents=True)
        for i, name in enumerate(names):
            split = "test" if i % 5 == 0 else "train"
            label = CATEGORIES.index(name.split("/", 1)[0])
            path = files[name]
            dest = target / split / str(label) / f"{path.stem}.npz"
            if dest.exists():
                raise ValueError(f"duplicate output name for {path} in {split}/{label}")
            np.savez(dest, **columns(path, trusted_pickle))
        (target / "order.json").write_text(json.dumps(names, indent=2), encoding="utf-8")
        target.rename(output)
    return len(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="extracted category directories")
    parser.add_argument("output", type=Path, help="new split directory")
    parser.add_argument("--order", type=Path, help="reuse order.json from a previous conversion")
    parser.add_argument("--trusted-pickle", action="store_true",
                        help="allow object arrays ONLY from trusted files, pickle can execute code")
    args = parser.parse_args()
    try:
        count = prepare(**vars(args))
    except (OSError, ValueError, TypeError, IndexError, EOFError) as exc:
        parser.error(str(exc))
    print(f"Converted {count} recordings to {args.output}")


if __name__ == "__main__":
    main()
