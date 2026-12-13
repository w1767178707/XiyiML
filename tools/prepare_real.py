"""Fetch complete UCI corpora, or read their original ZIPs from a local cache."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile
import time
from urllib.request import urlopen
from zipfile import ZipFile

FILES = {
    "airfoil": ("291/airfoil+self+noise", "airfoil_self_noise.dat", 1503,
                "74c75fd71783f1e6b71f8a622b993dc592897a97cd689c5090a07147a1b097b3"),
    "seeds": ("236/seeds", "seeds_dataset.txt", 210,
              "1f3f83c0d8485ae9148061389d19628607e3f5660e3d6f40ec9102fb398bb12f"),
    "skin": ("229/skin+segmentation", "Skin_NonSkin.txt", 245057,
             "e30c0a845385dcc95a45c45ed263465674a49638e98ef740afd520769c7714a4"),
}


def prepare(data, cache, key):
    resource, member, rows, checksum = FILES[key]
    source = f"https://archive.ics.uci.edu/static/public/{resource}.zip"
    dest = data / (key + ".txt")
    if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == checksum:
        print("verified", dest, rows, checksum)
        return
    with tempfile.TemporaryDirectory(dir=data) as stage:
        archive = (cache or Path(stage)) / (key + ".zip")
        if cache is None:
            for attempt in range(4):
                try:
                    with urlopen(source, timeout=90) as response:
                        archive.write_bytes(response.read(8 << 20))
                    break
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(2 ** attempt)
        with ZipFile(archive) as z:
            if z.getinfo(member).file_size > 8 << 20:
                raise ValueError(f"unexpected size for {member}")
            content = z.read(member)
        if len(content.splitlines()) != rows or hashlib.sha256(content).hexdigest() != checksum:
            raise ValueError(f"wrong record count or SHA-256 for {member}")
        tmp = Path(stage) / "verified"
        tmp.write_bytes(content)
        os.replace(tmp, dest)
        print("verified", dest, rows, checksum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--cache", type=Path, help="offline directory with airfoil.zip, seeds.zip, skin.zip")
    parser.add_argument("--only", choices=FILES)
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    for name in [args.only] if args.only else FILES:
        prepare(args.data, args.cache, name)
