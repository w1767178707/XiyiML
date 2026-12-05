"""Build the x64 Windows distribution with CPython 3.11 or 3.12 for Windows."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import tomllib
import uuid
import zipfile

import msilib as m
from msilib import schema, sequence


ROOT = Path(__file__).resolve().parents[2]
UPGRADE_CODE = "{945C4413-4158-4167-927B-3958DDDBF136}"
COMPONENT_CODE = "{14C2AC01-4FF5-44E4-86FE-661C147D1CC2}"
TARGET = "x86_64-pc-windows-msvc"


def build_cli():
    env = os.environ.copy()
    command = ["cargo", "build", "--release", "--locked", "--offline", "--message-format=json",
               "--target", TARGET, "--manifest-path", str(ROOT / "cli/Cargo.toml"), "--bin", "xiyiml"]
    crt_flag = "-Ctarget-feature=+crt-static"
    for key, separator in [("CARGO_ENCODED_RUSTFLAGS", "\x1f"), ("RUSTFLAGS", " "),
                           ("CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS", " ")]:
        if key in env:
            env[key] = env[key] + separator + crt_flag if env[key] else crt_flag
            break
    else:
        command.extend(["--config", f'target.{TARGET}.rustflags=["{crt_flag}"]'])
    messages = subprocess.check_output(command, cwd=ROOT, env=env, encoding="utf-8")
    for line in messages.splitlines():
        event = json.loads(line)
        if event.get("executable") and event["target"]["name"] == "xiyiml":
            return Path(event["executable"])
    raise RuntimeError("Cargo did not report the XiyiML executable")


def verify_pe(exe):
    with exe.open("rb") as stream:
        stream.seek(0x3C)
        stream.seek(struct.unpack("<I", stream.read(4))[0])
        if stream.read(6) != b"PE\0\0\x64\x86":
            raise ValueError("expected a Windows x86_64 binary")
    dumpbin = shutil.which("dumpbin.exe")
    if not dumpbin:
        vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
        candidates = subprocess.check_output([
            str(vswhere), "-utf8", "-latest", "-products", "*", "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-find",
            r"VC\Tools\MSVC\**\bin\Hostx64\x64\dumpbin.exe",
        ], encoding="utf-8-sig").splitlines()
        if not candidates:
            raise RuntimeError("MSVC dumpbin.exe is required to check DLL dependencies")
        dumpbin = candidates[0]
    report = subprocess.check_output([dumpbin, "/nologo", "/dependents", str(exe)])
    imports = {line.strip().lower() for line in report.splitlines() if line.strip().lower().endswith(b".dll")}
    system = {b"kernel32.dll", b"ntdll.dll", b"bcryptprimitives.dll", b"api-ms-win-core-synch-l1-2-0.dll"}
    if not imports or imports - system:
        raise ValueError(f"unexpected Windows DLL dependencies: {sorted(imports - system)}")


def windows_version(version):
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:-(alpha|beta|rc)(?:\.(\d+))?)?", version)
    if not match:
        raise ValueError(f"unsupported Windows Installer version: {version}")
    major, minor, patch = map(int, match.groups()[:3])
    prerelease = int(match[5] or 0)
    # Windows Installer compares three integers. Reserve ordered slots within each patch.
    slot = {"alpha": 0, "beta": 25, "rc": 50, None: 99}[match[4]]
    build = patch * 100 + slot + prerelease
    if major > 255 or minor > 255 or build > 65535 or prerelease > 24:
        raise ValueError(f"version exceeds Windows Installer numbering: {version}")
    return f"{major}.{minor}.{build}"


def create_msi(directory, output, version):
    product_code = "{" + str(uuid.uuid5(uuid.UUID(UPGRADE_CODE), version)).upper() + "}"
    numeric = windows_version(version)
    db = m.init_database(str(output), schema, f"XiyiML {version}", product_code, numeric, "XiyiML")
    summary = db.GetSummaryInformation(4)
    summary.SetProperty(m.PID_WORDCOUNT, 10)  # compressed, per-user package
    summary.Persist()
    m.add_data(db, "Property", [
        ("UpgradeCode", UPGRADE_CODE), ("SecureCustomProperties", "PREVIOUS;NEWER"),
        ("ARPNOMODIFY", "1"),
    ])
    m.add_data(db, "Upgrade", [
        (UPGRADE_CODE, None, numeric, None, 0, None, "PREVIOUS"),
        (UPGRADE_CODE, numeric, None, None, 2, None, "NEWER"),
    ])
    m.add_data(db, "LaunchCondition", [
        ("Installed OR NOT NEWER", "A newer version of XiyiML is already installed."),
    ])
    m.add_data(db, "Directory", [
        ("TARGETDIR", None, "SourceDir"), ("LocalAppDataFolder", "TARGETDIR", "."),
        ("Programs", "LocalAppDataFolder", "Programs"), ("INSTALLFOLDER", "Programs", "XiyiML"),
    ])
    m.add_data(db, "Feature", [("Framework", None, "XiyiML", None, 1, 1, "INSTALLFOLDER", 0)])
    m.add_data(db, "Component", [
        ("FrameworkFiles", COMPONENT_CODE, "INSTALLFOLDER", 256 | 4, None, "AppPath"),
    ])
    m.add_data(db, "FeatureComponents", [("Framework", "FrameworkFiles")])
    m.add_data(db, "Registry", [
        ("AppPath", 1, r"Software\Microsoft\Windows\CurrentVersion\App Paths\xiyiml.exe",
         None, "[#XiyiCLI]", "FrameworkFiles"),
        ("InstallPath", 1, r"Software\XiyiML", "InstallDir", "[INSTALLFOLDER]", "FrameworkFiles"),
    ])
    m.add_data(db, "RegLocator", [("SavedPath", 1, r"Software\XiyiML", "InstallDir", 2 | 16)])
    m.add_data(db, "AppSearch", [("INSTALLFOLDER", "SavedPath")])
    m.add_data(db, "RemoveFile", [("RemoveFolder", "FrameworkFiles", None, "INSTALLFOLDER", 2)])
    files = [("XiyiCLI", "xiyiml.exe"), ("License", "LICENSE")]
    cab = m.CAB("payload.cab")
    for file_id, name in files:
        path = directory / name
        index, _ = cab.append(str(path), name, file_id)
        m.add_data(db, "File", [(file_id, "FrameworkFiles", name, path.stat().st_size,
                                 None, None, 512, index)])
    actions = [
        ("FindRelatedProducts", None, 200), ("AppSearch", None, 250), ("LaunchConditions", None, 300),
        ("CostInitialize", None, 800), ("FileCost", None, 900), ("CostFinalize", None, 1000),
        ("InstallValidate", None, 1400), ("InstallInitialize", None, 1500),
        ("RemoveExistingProducts", "PREVIOUS", 1501), ("ProcessComponents", None, 1600),
        ("UnpublishFeatures", None, 1800), ("RemoveRegistryValues", None, 2600),
        ("RemoveFiles", None, 3500), ("RemoveFolders", None, 3600), ("InstallFiles", None, 4000),
        ("WriteRegistryValues", None, 5000), ("RegisterUser", None, 6000),
        ("RegisterProduct", None, 6100), ("PublishFeatures", None, 6300),
        ("PublishProduct", None, 6400), ("InstallFinalize", None, 6600),
    ]
    m.add_data(db, "InstallExecuteSequence", actions)
    m.add_data(db, "InstallUISequence", [
        ("FindRelatedProducts", None, 200), ("AppSearch", None, 250), ("LaunchConditions", None, 300),
        ("CostInitialize", None, 800), ("FileCost", None, 900), ("CostFinalize", None, 1000),
        ("ExecuteAction", None, 1300),
    ])
    m.add_data(db, "AdminExecuteSequence", sequence.AdminExecuteSequence)
    cab.commit(db)
    db.Close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    opt = parser.parse_args()
    if not m.AMD64:
        parser.error("use x64 CPython on Windows")
    version = tomllib.loads((ROOT / "Cargo.toml").read_text("utf-8"))["package"]["version"]
    exe = build_cli()
    verify_pe(exe)
    if subprocess.check_output([str(exe), "--version"], text=True).strip() != f"XiyiML {version}":
        raise ValueError("CLI version differs from the framework version")

    output = opt.output or ROOT / "artifacts/distribution" / version
    output.mkdir(parents=True, exist_ok=True)
    stem = f"xiyiml-{version}-windows-x86_64"
    with tempfile.TemporaryDirectory(prefix="xiyiml-msi-") as tmp:
        stage = Path(tmp)
        shutil.copyfile(exe, stage / "xiyiml.exe")
        (stage / "LICENSE").write_bytes(subprocess.check_output([str(exe), "--license"]))
        create_msi(stage, stage / f"{stem}.msi", version)
        with zipfile.ZipFile(stage / f"{stem}-portable.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for name in ("xiyiml.exe", "LICENSE"):
                z.write(stage / name, name)
        for name in (f"{stem}.msi", f"{stem}-portable.zip"):
            shutil.copyfile(stage / name, output / name)
        shutil.copyfile(stage / "xiyiml.exe", output / f"{stem}.exe")


if __name__ == "__main__":
    main()
