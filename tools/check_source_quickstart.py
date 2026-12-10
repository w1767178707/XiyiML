"""Exercise the CLI tutorial from the release ZIP and run the project it generates."""

import argparse
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
import zipfile
from pathlib import Path


def quickstart(directory, full_tests=False):
    root = Path(__file__).resolve().parents[1]
    version = tomllib.loads((root / "Cargo.toml").read_text("utf-8"))["package"]["version"]
    package = f"xiyiml-{version}"
    with tempfile.TemporaryDirectory(prefix="xiyiml-quickstart-") as tmp:
        work = Path(tmp)
        with zipfile.ZipFile(directory / f"{package}-source.zip") as archive:
            archive.extractall(work)
        source = work / package
        env = dict(os.environ, CARGO_TARGET_DIR=str(work / "target"), CARGO_PROFILE_TEST_DEBUG="0", CARGO_INCREMENTAL="0")
        options = {"env": env, "text": True}
        for target in (("--all-targets", "--doc") if full_tests else ("--lib",)):
            subprocess.run(["cargo", "test", "--workspace", "--locked", "--offline", target],
                           cwd=source, check=True, **options)
        cargo = ["cargo", "run", "--release", "--locked", "--offline", "--manifest-path", "cli/Cargo.toml", "--"]
        version_output = subprocess.check_output([*cargo, "--version"], cwd=source, **options)
        if version_output.strip() != f"XiyiML {version}":
            raise ValueError(f"unexpected CLI version: {version_output}")
        cli = work / "target" / "release" / ("xiyiml.exe" if os.name == "nt" else "xiyiml")
        weights = work / "demo.safetensors"
        subprocess.run([cli, "demo", "train", weights], cwd=work, check=True)
        header = subprocess.check_output([cli, "inspect", weights], cwd=work, **options)
        if set(header.splitlines()) != {"NAME\tDTYPE\tSHAPE", '"bias"\tF64\t[1]', '"weight"\tF64\t[1, 1]'}:
            raise ValueError(f"unexpected demo weights: {header}")
        prediction = subprocess.check_output([cli, "demo", "predict", weights], cwd=work, **options)
        app = work / "my-model"
        subprocess.run([cli, "new", app], cwd=work, check=True)
        standalone = subprocess.check_output(["cargo", "run", "--offline"], cwd=app, **options)
        if prediction.strip() != "5.0000" or standalone.strip() != "5.0000" or not (app / "linear.safetensors").is_file():
            raise ValueError(f"inconsistent predictions: CLI={prediction}, project={standalone}")
        guides = [(source / name).read_text("utf-8") for name in ("README.md", "README.en.md")]
        blocks = [re.findall(r"^```([^\n]*)\n(.*?)^```", guide, re.MULTILINE | re.DOTALL) for guide in guides]
        if blocks[0] != blocks[1]:
            raise ValueError("quickstart commands differ between the two READMEs")
        (example,) = [code for language, code in blocks[0] if language == "rust"]
        (app / "examples").mkdir()
        (app / "examples/predict.rs").write_text(example, encoding="utf-8")
        shutil.copyfile(weights, app / "demo.safetensors")
        custom = subprocess.check_output(["cargo", "run", "--offline", "--example", "predict"], cwd=app, **options)
        if custom.strip() != "5.0000":
            raise ValueError(f"unexpected README prediction: {custom}")
        env["XIYIML_CACHE_DIR"] = str(work / "cache")
        model = work / "models" / "custom regressor"
        subprocess.run([cli, "init-model", model], cwd=work, check=True, **options)
        trained = work / "outputs" / "custom.safetensors"
        subprocess.run([cli, "train", model, trained], cwd=work, check=True, **options)
        prediction = subprocess.check_output([cli, "predict", model, trained], cwd=work, **options)
        if prediction.strip() != "5.0000" or trained.read_bytes() != weights.read_bytes():
            raise ValueError("workspace CLI and standalone SDK disagree on the regression model")
        print(f"{package}: workspace CLI, generated projects and cached standalone model all predicted 5.0000")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing the release source ZIP")
    parser.add_argument("--full-tests", action="store_true", help="run all tests and doctests shipped in the workspace ZIP")
    args = parser.parse_args()
    quickstart(args.directory, args.full_tests)
