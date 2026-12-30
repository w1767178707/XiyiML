"""Build the Cargo library and source distribution with Python 3.11+ and Cargo."""

import argparse
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GUIDES = {"README.md", "README.en.md", "LICENSE", "rust-toolchain.toml"}


# Share the manifest's allowlist for guides, examples and Python tools.
# The standalone build handles Rust sources, datasets and fixtures separately.
def library_files():
    includes = tomllib.loads((ROOT / "Cargo.toml").read_text("utf-8"))["package"]["include"]
    return {
        p.relative_to(ROOT).as_posix()
        for pattern in includes
        if pattern.startswith(("/docs/", "/examples/", "/tools/", "/packaging/"))
        for p in ROOT.glob(pattern.lstrip("/").replace("/**", "/**/*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


LIBRARY = library_files()
SOURCE_TOOLS = {
    "docs/native-bf16.md", "tools/build_native_bf16.py",
    "tools/check_training_hardware.py", "tools/test_check_training_hardware.py",
    "tools/compare_snn.py", "tools/rank_snn.py", "tools/test_rank_snn.py",
    "tools/inspect_packed_checkpoint.py", "tools/test_inspect_packed_checkpoint.py",
    "tools/test_prepare_bullying10k.py", "tools/probe_snn_cells.py",
    "cli/Cargo.toml", "cli/build.rs", "packaging/standalone.rs",
    "packaging/source.py", "packaging/fashion_mnist.py", "packaging/linux/build.sh", "packaging/windows/build.py",
    "tools/check_source_quickstart.py", "tools/compare_cpu_models.py", "tools/compare_devices.py",
    "tools/check_distribution.py", "tools/check_packaged_weights.py", "tools/check_weight_interop.py",
}


def rust_files(directory):
    return {p.relative_to(ROOT).as_posix() for p in (ROOT / directory).rglob("*.rs")}


def tutorial_files():
    return {f"tutorials/{name}/{file}" for name in ("semeion", "fashion-mnist")
            for file in ("Cargo.toml", "model.rs", "README.md", "README.en.md")}


def dataset_files():
    return {p.relative_to(ROOT).as_posix() for p in (ROOT / "datasets").rglob("*") if p.is_file()}


def regression_files():
    suffixes = {".rs", ".txt", ".tsv", ".json", ".safetensors", ".py"}
    return {p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").rglob("*")
            if p.is_file() and p.suffix in suffixes}


def standalone_files():
    tests = regression_files() - {"tests/workspace_api.rs"}
    return sdk_sources() | {name: ROOT / name for name in GUIDES | LIBRARY | tests}


def sdk_sources():
    files = rust_files("src") | dataset_files() | {"LICENSE"}
    files -= {"src/cpu_ann.rs", "src/dataset_api.rs"}
    result = {name: ROOT / name for name in files}
    result["src/lib.rs"] = ROOT / "packaging/standalone.rs"
    return result


def source_files():
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--no-deps", "--locked", "--offline", "--format-version", "1"], cwd=ROOT
    ))
    members = set(metadata["workspace_members"])
    files = GUIDES | LIBRARY | SOURCE_TOOLS | {"Cargo.lock"} | tutorial_files() | rust_files("cli/template") | dataset_files()
    files.update(regression_files() | rust_files("examples"))
    # Keep the optional GPU workspace in source archives only.
    gpu = Path("crates/xiyiml-gpu")
    files.update((gpu / name).as_posix() for name in ("Cargo.toml", "Cargo.lock"))
    for directory in ("src", "examples", "tests"):
        files.update(rust_files(gpu / directory))
    for directory, suffixes in [("src", {".wgsl", ".cu", ".cuh"}), ("tests/fixtures", {".tsv", ".py"})]:
        files.update(p.relative_to(ROOT).as_posix() for p in (ROOT / gpu / directory).rglob("*")
                     if p.is_file() and p.suffix in suffixes)
    for package in metadata["packages"]:
        if package["id"] in members:
            manifest = Path(package["manifest_path"]).relative_to(ROOT)
            files.add(manifest.as_posix())
            files.update(rust_files(manifest.parent / "src"))
            files.update(rust_files(manifest.parent / "tests"))
            files.update(Path(target["src_path"]).relative_to(ROOT).as_posix()
                         for target in package["targets"] if target["kind"] == ["custom-build"])
    return files


def standalone_manifest():
    source = (ROOT / "Cargo.toml").read_text("utf-8")
    parsed = tomllib.loads(source)
    if any(not isinstance(dep, dict) or not dep.get("path", "").startswith("crates/xiyiml-")
           for dep in parsed.get("dependencies", {}).values()):
        raise ValueError("check standalone packaging for the new external dependency")
    lines = []
    section = ""
    for line in source.splitlines(keepends=True):
        if line.startswith("[") and line.rstrip().endswith("]"):
            section = line.strip()
        if section not in {"[workspace]", "[dependencies]", "[profile.release.package.xiyiml-cli]"}:
            lines.append(line)
    return ("".join(lines).strip() + "\n\n[workspace]\n").encode("utf-8")


def verify_crate(crate):
    package = tomllib.loads((ROOT / "Cargo.toml").read_text("utf-8"))["package"]
    prefix = f"{package['name']}-{package['version']}"
    sources = standalone_files()
    with tarfile.open(crate, "r:gz") as archive:
        members = {member.name: member for member in archive}
        expected = {f"{prefix}/{name}" for name in sources.keys() | {"Cargo.toml", "Cargo.toml.orig", "Cargo.lock"}}
        if set(members) != expected or not all(m.isfile() for m in members.values()):
            raise ValueError(f"unexpected Cargo package inventory: {set(members) ^ expected}")
        def read(name):
            return archive.extractfile(members[f"{prefix}/{name}"]).read()
        for name, original in sources.items():
            if read(name) != original.read_bytes():
                raise ValueError(f"Cargo package differs from source: {name}")
        normalized = tomllib.loads(read("Cargo.toml").decode())
        if normalized.get("dependencies") or any(normalized["package"][k] != v for k, v in package.items()):
            raise ValueError("standalone Cargo metadata differs")
        if read("Cargo.toml.orig") != standalone_manifest():
            raise ValueError("standalone source manifest differs")
        if tomllib.loads(read("Cargo.lock").decode())["package"] != [
            {"name": package["name"], "version": package["version"]}
        ]:
            raise ValueError("standalone lockfile has unexpected dependencies")
    return len(members)


def distribution_license():
    notices = bytearray((ROOT / "LICENSE").read_bytes() + b"\n")
    for path in sorted((ROOT / "datasets").rglob("*"), key=lambda p: p.as_posix()):
        if path.name == "LICENSE" or path.suffix in {".md", ".txt"}:
            name = path.relative_to(ROOT).as_posix()
            notices.extend(f"\n{name}\n".encode() + path.read_bytes() + b"\n")
    return bytes(notices)


def example_files():
    package = tomllib.loads((ROOT / "Cargo.toml").read_text("utf-8"))["package"]
    files = {name: path.read_bytes() for name, path in sdk_sources().items()}
    for name in LIBRARY | {"rust-toolchain.toml"}:
        if name.startswith(("examples/real_", "tools/prepare_", "docs/real-")) or name in {
                "tools/real_world.py", "packaging/fashion_mnist.py", "rust-toolchain.toml"}:
            files[name] = (ROOT / name).read_bytes()
    files["Cargo.toml"] = standalone_manifest()
    files["Cargo.lock"] = (f'version = 4\n\n[[package]]\nname = "xiyiml"\n'
                           f'version = "{package["version"]}"\n').encode()
    command = "cargo run --release --offline --locked --example real_vision -- denoise train data runs/digits.safetensors"
    for name, switch, intro, guide in [
        ("README.md", "**简体中文** · [English](README.en.md)",
         "在解压目录中训练手写数字去噪模型。训练数据已随包提供，需要先安装 Rust 工具链。",
         "示例工程、数据准备和结果复现"),
        ("README.en.md", "[简体中文](README.md) · **English**",
         "Run the digit denoising example in the extracted directory. The data is included. Install Rust first.",
         "Examples, dataset preparation and reproduction steps"),
    ]:
        files[name] = (f"# XiyiML {package['version']}\n\n{switch}\n\n{intro}\n\n"
                       f"```sh\n{command}\n```\n\n[{guide}](docs/real-world.md)\n").encode()
    return files


def build(output, registry_source=None):
    package = tomllib.loads((ROOT / "Cargo.toml").read_text("utf-8"))["package"]
    prefix = f"{package['name']}-{package['version']}"
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="xiyi-cargo-package-") as temp:
        project = Path(temp) / prefix
        project.mkdir()
        files = standalone_files()
        for name, original in files.items():
            path = project / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, path)
        (project / "Cargo.toml").write_bytes(standalone_manifest())
        target = Path(temp) / "target"
        env = dict(os.environ, CARGO_TARGET_DIR=str(target))
        subprocess.run(["cargo", "generate-lockfile", "--offline"], cwd=project, env=env, check=True)
        subprocess.run(["cargo", "package", "--locked", "--offline"], cwd=project, env=env, check=True)
        crate = target / "package" / f"{prefix}.crate"
        count = verify_crate(crate)
        shutil.copyfile(crate, output / crate.name)
        if registry_source is not None:
            shutil.copytree(project, registry_source)
    (output / "LICENSE").write_bytes(distribution_license())
    with zipfile.ZipFile(output / f"{prefix}-examples.zip", "w") as archive:
        for relative, content in sorted(example_files().items()):
            entry = zipfile.ZipInfo(f"{prefix}-examples/{relative}")
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, content, compress_type=zipfile.ZIP_DEFLATED)
    sources = source_files()
    destination = output / f"{prefix}-source.zip"
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in sorted(sources):
            entry = zipfile.ZipInfo(f"{prefix}/{relative}")
            entry.create_system = 3
            entry.external_attr = (0o100755 if relative.endswith(".sh") else 0o100644) << 16
            archive.writestr(entry, (ROOT / relative).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    print(f"{destination.name}: {len(sources)} files")
    print(f"{crate.name}: {count} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory for distributable files")
    parser.add_argument("--registry-source", type=Path, help="also write the standalone Cargo publish project into a new directory")
    args = parser.parse_args()
    build(args.output.resolve(), args.registry_source)
