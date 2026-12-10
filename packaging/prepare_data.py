"""Prepare the optional YESNO and AG_NEWS tutorials outside the source tree."""
import argparse
import hashlib
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
from urllib.request import urlopen


BASE = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/"
FILES = {
    "yesno": [("waves_yesno.tar.gz", "https://www.openslr.org/resources/1/waves_yesno.tar.gz",
               "c3f49e0cca421f96b75b41640749167b52118f232498667ca7a5f9416aef8e73")],
    "ag-news": [("train.csv", BASE+"train.csv", "76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e"),
                ("test.csv", BASE+"test.csv", "521465c2428ed7f02f8d6db6ffdd4b5447c1c701962353eb2c40d548c3c85699")],
}


def prepare(name, destination, cache=None):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        work = Path(work)
        data = work / "dataset"
        data.mkdir()
        for file, url, checksum in FILES[name]:
            target = (work if name == "yesno" else data) / file
            with (Path(cache, file).open("rb") if cache else urlopen(url, timeout=60)) as src, target.open("xb") as out:
                shutil.copyfileobj(src, out)
            with target.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                    raise ValueError(f"{file}: SHA-256 mismatch")
            if name == "yesno":
                with tarfile.open(target, "r:gz") as archive:
                    for entry in archive:
                        if entry.isfile() and re.fullmatch(r"waves_yesno/(?:[01]_){7}[01]\.wav", entry.name):
                            with (data / Path(entry.name).name).open("xb") as wav, archive.extractfile(entry) as src:
                                shutil.copyfileobj(src, wav)
                if len(list(data.iterdir())) != 60:
                    raise ValueError("incomplete YESNO corpus")
        # Stage beside the destination so publication stays on the same volume.
        if destination.exists():
            raise FileExistsError(destination)
        data.rename(destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=FILES)
    p.add_argument("destination", type=Path, help="new directory")
    p.add_argument("--cache", type=Path, help="read original download files from this directory")
    args = p.parse_args()
    prepare(args.name, args.destination, args.cache)
