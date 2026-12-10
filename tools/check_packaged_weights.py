"""Build a downstream app from a Cargo package and round-trip its SafeTensors weights."""
import argparse
import json
import math
import os
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="archive produced by cargo package")
    parser.add_argument("--tests", action="store_true", help="run the regression suite shipped in the crate")
    args = parser.parse_args()
    package = args.package
    with tempfile.TemporaryDirectory(prefix="xiyiml-package-") as temp:
        workspace = Path(temp)
        with tarfile.open(package, "r:gz") as archive:
            archive.extractall(workspace, filter="data")
        framework = workspace / package.stem
        if args.tests:
            env = {**os.environ, "CARGO_PROFILE_TEST_DEBUG": "0", "CARGO_INCREMENTAL": "0"}
            for target in ("--all-targets", "--doc"):
                subprocess.run(["cargo", "test", "--locked", "--offline", target],
                               cwd=framework, env=env, check=True)
        metadata = tomllib.loads((framework / "Cargo.toml").read_text("utf-8"))["package"]
        app = workspace / "consumer"
        (app / "src").mkdir(parents=True)
        manifest = app / "Cargo.toml"
        manifest.write_text(
            '[workspace]\n[package]\nname = "xiyiml-consumer"\nversion = "0.0.0"\nedition = "2024"\n'
            f'[dependencies]\nxiyiml = {{ path = "../{framework.name}", version = "={metadata["version"]}" }}\n',
            encoding="utf-8",
        )
        shutil.copyfile(framework / "examples/deploy_weights.rs", app / "src/main.rs")
        weights = app / "model.safetensors"
        command = ["cargo", "run", "--quiet", "--offline", "--manifest-path", str(manifest), "--"]

        def predictions(action):
            output = subprocess.check_output(command + [action, str(weights)], cwd=framework, text=True)
            return json.loads(output)

        trained = predictions("export")
        loaded = predictions("predict")
        if len(trained) != 4 or not all(map(math.isfinite, trained)) or trained != loaded:
            raise ValueError(f"inconsistent predictions: export={trained}, predict={loaded}")
        with weights.open("rb") as stream:
            header_size = int.from_bytes(stream.read(8), "little")
            header = json.loads(stream.read(header_size))
        for name, shape in [("weight", [2, 3]), ("bias", [2])]:
            if header[name]["shape"] != shape or header[name]["dtype"] != "F32":
                raise ValueError(f"unexpected {name} tensor: {header[name]}")
        print(f'{metadata["name"]} {metadata["version"]}: SafeTensors predictions match {loaded}')


if __name__ == "__main__":
    main()
