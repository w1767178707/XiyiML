"""Download and verify SHD and daily Melbourne temperatures. Python 3.10+ stdlib."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request
import zipfile

WEATHER = "daily-min-temperatures.csv"
WEATHER_SHA = "8b9de63ed6789492bf497625e7f9beb96a63d367b4b0a21754006f749fa5e5da"
SHD = {
    "shd_train.h5": (
        "d21bf17b71bededa52cc9134717b2bfee25dc4a99a94c1807be9a3c4f9697dc4",
        "2bddb4bd46732f09982b7d1631b7c29c19853c73d3d240e3eb32bba909bdd6c1",
    ),
    "shd_test.h5": (
        "f50b1d1f614ed84ff92f34aa771c33b237944722455b52ce1ccd2eac7903812c",
        "47d8621a092cb483bea9448a93c0a3375a6726d370045090c2f7a77f70f95df3",
    ),
}


def verified(path, expected):
    if not path.is_file():
        return False
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}. Check the source and move the file aside.")
    print(f"{path.name} {expected}", flush=True)
    return True


def receive(src, path, expected, limit):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / path.name
        with target.open("xb") as stream:
            while chunk := src.read(1 << 20):
                limit -= len(chunk)
                if limit < 0:
                    raise ValueError(f"Size limit exceeded for {path.name}")
                stream.write(chunk)
        verified(target, expected)
        os.replace(target, path)


def download(url, path, expected, limit):
    if not verified(path, expected):
        print(f"Downloading {url}", flush=True)
        with urllib.request.urlopen(url, timeout=120) as src:
            receive(src, path, expected, limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--only", choices=["weather", "shd"])
    args = parser.parse_args()
    root = args.directory
    root.mkdir(exist_ok=True, parents=True)
    if args.only != "shd":
        download(f"https://raw.githubusercontent.com/jbrownlee/Datasets/master/{WEATHER}",
                 root / WEATHER, WEATHER_SHA, 1 << 20)
    if args.only != "weather":
        for name, (zip_sha, h5_sha) in SHD.items():
            if verified(root / name, h5_sha):
                continue
            archive = root / f"{name}.zip"
            download(f"https://zenkelab.org/datasets/shd/{archive.name}",
                     archive, zip_sha, 150 << 20)
            with zipfile.ZipFile(archive) as source, source.open(name) as data:
                receive(data, root / name, h5_sha, 300 << 20)


if __name__ == "__main__":
    main()
