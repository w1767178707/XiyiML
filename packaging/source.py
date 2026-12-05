"""Build the Cargo library and source distribution with Python 3.11+ and Cargo."""

import argparse
import json
import shutil
import subprocess
import tarfile
import tomllib
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GUIDES = {"README.md", "README.en.md", "LICENSE", "rust-toolchain.toml"}
LIBRARY = {"Cargo.toml", "Cargo.lock", "examples/deploy_weights.rs", "examples/regression.rs"}
SOURCE_TOOLS = {
    "cli/Cargo.toml", "cli/Cargo.lock", "cli/build.rs",
    "packaging/source.py", "packaging/fashion_mnist.py", "packaging/linux/build.sh", "packaging/windows/build.py",
}


def rust_files(directory):
    return {p.relative_to(ROOT).as_posix() for p in (ROOT / directory).rglob("*.rs")}


def tutorial_files():
    return {f"tutorials/{name}/{file}" for name in ("semeion", "fashion-mnist")
            for file in ("Cargo.toml", "Cargo.lock", "model.rs", "README.md")}


def distribution_license():
    notices = bytearray((ROOT / "LICENSE").read_bytes() + b"\n")
    for path in sorted((ROOT / "datasets").rglob("*"), key=lambda p: p.as_posix()):
        if path.name == "LICENSE" or path.suffix in {".md", ".txt"}:
            name = path.relative_to(ROOT).as_posix()
            notices.extend(f"\n{name}\n".encode() + path.read_bytes() + b"\n")
    return bytes(notices)


def build(output):
    package = tomllib.loads((ROOT / "Cargo.toml").read_text("utf-8"))["package"]
    prefix = f"{package['name']}-{package['version']}"
    metadata = subprocess.check_output(
        ["cargo", "metadata", "--no-deps", "--locked", "--offline", "--format-version", "1"], cwd=ROOT
    )
    subprocess.run(["cargo", "package", "--locked", "--offline", "--allow-dirty"], cwd=ROOT, check=True)
    crate = Path(json.loads(metadata)["target_directory"]) / "package" / f"{prefix}.crate"
    datasets = {p.relative_to(ROOT).as_posix() for p in (ROOT / "datasets").rglob("*") if p.is_file()}
    sdk = GUIDES | LIBRARY | rust_files("src") | datasets
    with tarfile.open(crate, "r:gz") as archive:
        files = {member.name.removeprefix(prefix + "/") for member in archive if member.isfile()}
        expected = sdk | {"Cargo.toml.orig"}
        if files - {".cargo_vcs_info.json"} != expected:
            raise ValueError(f"unexpected Cargo package inventory: {sorted(files ^ expected)}")
        for relative in sdk:
            original = "Cargo.toml.orig" if relative == "Cargo.toml" else relative
            if archive.extractfile(f"{prefix}/{original}").read() != (ROOT / relative).read_bytes():
                raise ValueError(f"Cargo package differs from source: {relative}")

    output.mkdir(parents=True, exist_ok=True)
    if (output / crate.name).resolve() != crate.resolve():
        shutil.copyfile(crate, output / crate.name)
    (output / "LICENSE").write_bytes(distribution_license())
    sources = sdk | SOURCE_TOOLS | tutorial_files() | rust_files("cli/src") | rust_files("cli/template")
    destination = output / f"{prefix}-source.zip"
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in sorted(sources):
            entry = zipfile.ZipInfo(f"{prefix}/{relative}")
            entry.create_system = 3
            entry.external_attr = (0o100755 if relative.endswith(".sh") else 0o100644) << 16
            archive.writestr(entry, (ROOT / relative).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    print(f"{destination.name}: {len(sources)} files")
    print(f"{crate.name}: {len(files)} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory for distributable files")
    build(parser.parse_args().output.resolve())
