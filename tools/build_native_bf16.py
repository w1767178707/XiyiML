"""Compile the optional XiyiML BF16 CUDA worker without changing Cargo settings."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = "xiyi-bf16-worker" + (".exe" if os.name == "nt" else "")


def compiler():
    if os.name != "nt":
        return []
    extra = ["-Xcompiler", "/utf-8"]
    if shutil.which("cl"):
        return extra
    finder = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    args = [finder, "-products", "*", "-latest", "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"]
    vs = subprocess.check_output(args, text=True).strip()
    if not vs:
        raise SystemExit("MSVC x64 build tools are required")
    paths = (Path(vs) / "VC/Tools/MSVC").glob("*/bin/Hostx64/x64/cl.exe")
    host = max(paths, default=None)
    if host is None:
        raise SystemExit("No x64 MSVC compiler found")
    return extra + ["-ccbin", host.parent]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "target" / DEFAULT)
    parser.add_argument("--sm", type=int, default=80, help="CUDA target, e.g. 86 for an RTX 3050 Ti")
    parser.add_argument("--sass", type=Path, help="also check compiled BF16 HMMA instructions with cuobjdump")
    args = parser.parse_args()
    if not 80 <= args.sm <= 999:
        parser.error("BF16 WMMA needs SM 80 or later")
    if args.sass and args.sass.resolve() == args.output.resolve():
        parser.error("use separate files for executable and SASS")
    if not shutil.which("nvcc"):
        parser.error("install CUDA Toolkit with nvcc on PATH")
    src = ROOT / "crates/xiyiml-gpu/src/native_bf16/worker.cu"
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        shutil.copyfile(src, folder / "worker.cu")
        for header in src.parent.glob("*.cuh"):
            shutil.copyfile(header, folder / header.name)
        exe = folder / DEFAULT
        subprocess.run(["nvcc", "-std=c++17", "-O3", "--default-stream", "per-thread", f"-arch=sm_{args.sm}",
                        *compiler(), "worker.cu", "-o", exe.name], check=True, cwd=folder)
        if args.sass:
            asm = subprocess.check_output(["cuobjdump", "--dump-sass", exe], text=True, cwd=folder)
            functions = {}
            name = ""
            for line in asm.splitlines():
                if "Function :" in line:
                    name = line.split("Function :", 1)[1].strip()
                if "linear_tile" in name and re.search(r"\bHMMA\.\d+\.F32\.BF16\b", line):
                    functions.setdefault(name, []).append(line.strip())
            if len(functions) != 3:
                raise SystemExit("Could not confirm BF16 HMMA in all three kernels")
            args.sass.parent.mkdir(parents=True, exist_ok=True)
            args.sass.write_text("".join(f"{name}\n" + "\n".join(lines) + "\n"
                                         for name, lines in functions.items()), encoding="utf-8")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exe, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
