"""Reproduce the CPU study. Python handles verified inputs and starts Rust binaries."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess as sp
import sys
import time
import tomllib

import prepare_real
import prepare_sequences
import prepare_spikes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packaging"))
import fashion_mnist


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def inputs(folder, offline):
    folder.mkdir(exist_ok=True, parents=True)
    fashion = folder / "fashion"
    fashion.mkdir(exist_ok=True)
    for name in fashion_mnist.CHECKSUMS:
        target = fashion / name
        if not target.is_file():
            if offline:
                raise FileNotFoundError(target)
            target.write_bytes(fashion_mnist.load(name, None))
        expected = FASHION_SHA[name]
        if sha(target) != expected:
            raise ValueError(f"Fashion-MNIST SHA-256 mismatch for {target}")
    for key in prepare_real.FILES:
        p = folder / (key + ".txt")
        if offline and (not p.is_file() or sha(p) != prepare_real.FILES[key][-1]):
            raise ValueError(f"missing or invalid dataset {p}")
        prepare_real.prepare(folder, None, key)
    if offline:
        for key in prepare_sequences.SOURCES:
            if not (folder / "sequences" / "sources" / key).is_file():
                raise FileNotFoundError(f"missing source for {key}")
        spike = folder / "spikes"
        for file, checksum in [(prepare_spikes.WEATHER, prepare_spikes.WEATHER_SHA)] + [
            (file, pair[1]) for file, pair in prepare_spikes.SHD.items()
        ]:
            if not prepare_spikes.verified(spike / file, checksum):
                raise FileNotFoundError(file)
    for group in ["sequences", "spikes"]:
        sp.run([sys.executable, ROOT / "tools" / f"prepare_{group}.py", folder / group], check=True)


def build():
    command = ["cargo", "build", "--offline", "--locked", "--release", "--message-format=json-render-diagnostics"]
    for name in ("real_sequences", "real_spikes", "real_tabular", "real_vision"):
        command += ["--example", name]
    raw = sp.check_output(command, cwd=ROOT)
    bins = {}
    for line in raw.splitlines():
        msg = json.loads(line)
        if msg.get("executable"):
            bins[msg["target"]["name"]] = Path(msg["executable"])
    return bins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=Path("data"), type=Path)
    parser.add_argument("--out", default=Path("runs/real"), type=Path)
    parser.add_argument("--offline", action="store_true", help="require cached inputs and disable downloads")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--eval", action="store_true", help="evaluate weights previously written to --out")
    args = parser.parse_args()
    data, out = args.data.resolve(), args.out.resolve()
    if not (args.eval or args.prepare_only) and out.exists() and any(out.iterdir()):
        parser.error("choose an empty --out for training, or use --eval to re-evaluate")
    inputs(data, args.offline)
    if args.prepare_only:
        return
    os.environ["XIYIML_NUM_THREADS"] = "1"
    os.environ.setdefault("CARGO_PROFILE_RELEASE_LTO", "false")
    os.environ.setdefault("CARGO_PROFILE_RELEASE_CODEGEN_UNITS", "8")
    bins = build()
    mode = "eval" if args.eval else "train"
    out.mkdir(parents=True, exist_ok=True)
    state = dict(version=tomllib.loads((ROOT/"Cargo.toml").read_text("utf8"))["package"]["version"],
                 rust=sp.check_output(["rustc","-V"],text=True,cwd=ROOT).strip(),
                 os=platform.system(), arch=platform.machine(), threads=1, phase=mode, tasks={})

    def run(program, name, *arguments):
        start = time.perf_counter()
        log = sp.check_output([bins[program], *arguments], text=True, encoding="utf8")
        elapsed = time.perf_counter() - start
        print(log, end="", flush=True)
        state["tasks"][name] = dict(program=program, wall_seconds=round(elapsed, 4), log=log.splitlines())

    for name in ["denoise", "cnn", "plif", "seeds", "airfoil", "skin", "cells"]:
        program = "real_vision" if name in ("denoise", "cnn", "plif") else "real_tabular"
        dest = out / ("cells" if name == "cells" else name + ".safetensors")
        run(program, name, name, mode, data, dest)
    seq = out / "sequences"
    seq.mkdir(exist_ok=True)
    for path in (data / "sequences").glob("*.txt"):
        shutil.copyfile(path, seq / path.name)
    run("real_sequences", "sequences", mode, seq)
    run("real_spikes", "spikes", "all", data / "spikes", out / "spikes", *(["eval"] if args.eval else []))
    state["weights"] = {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*.safetensors"))}
    if len(state["weights"]) != 43:
        raise ValueError("expected 13 model and 30 readout files in the run directory")
    (out / (mode + ".json")).write_text(json.dumps(state, indent=2) + "\n", encoding="utf8")
    print("Checked", len(state["weights"]), "weight files")


FASHION_SHA = {
    "t10k-images-idx3-ubyte": "5b4141f0afbad91edebe8549f8fcffe087ea10ca49f1dbef5c9a5cd8815ce37b",
    "t10k-labels-idx1-ubyte": "0402a96d92fd2663957122ceb108a494c5af83dab82d92729df917d7dec38c34",
    "train-images-idx3-ubyte": "c59f468a2f672dc815687fe0f83887768d799fd8a3f3276145d20f83aa44d888",
    "train-labels-idx1-ubyte": "bad3541b69d912435c50bb6ba87bec294ff4f6a2e1246121d8633921760443d9"
}

if __name__ == "__main__":
    main()
