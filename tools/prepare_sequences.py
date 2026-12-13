"""Fetch, authenticate and split four complete datasets for examples/real_sequences.rs."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import urllib.request
from zipfile import ZipFile

SOURCES = {
    "air": (
        "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/AirPassengers.csv",
        "bdb98adbd418a6de6842a742e0602f363c3b841c26677e7e61a1e055e9509bd8",
    ),
    "power": (
        "https://www.timeseriesclassification.com/aeon-toolkit/ItalyPowerDemand.zip",
        "4b68635dc79855fbdb7787d5dff5bac978fd0448afaa8eb7811dae52d43e5e46",
    ),
    "sms": (
        "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
        "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3",
    ),
    "alice": (
        "https://raw.githubusercontent.com/GITenberg/Alice-s-Adventures-in-Wonderland_11/master/11.txt",
        "0f9ea0b148d553177962a25edd2f56d36342c22576a3253a127b4fbeffa5687d",
    ),
}


def source(root, name):
    url, expected = SOURCES[name]
    dest = root / "sources" / name
    if dest.exists():
        data = dest.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=90) as stream:
            data = stream.read(2_000_000)
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"{name}: SHA-256 mismatch, expected {expected} from {url}")
    if not dest.exists():
        dest.write_bytes(data)
    return data


def write(root, name, data):
    (root / name).write_bytes(data)
    print(name, len(data), "bytes", sha256(data).hexdigest())


def air(root, raw):
    rows = list(csv.DictReader(raw.decode("ascii").splitlines()))
    if [int(row["rownames"]) for row in rows] != list(range(1, 145)):
        raise ValueError("Unexpected monthly series")
    write(root, "air.txt", "".join(f"{row['value']}\n" for row in rows).encode("ascii"))


def power(root, raw):
    with ZipFile(BytesIO(raw)) as z:
        for split, size in [("TRAIN", 67), ("TEST", 1029)]:
            data = z.read(f"ItalyPowerDemand_{split}.txt")
            if len(data.splitlines()) != size:
                raise ValueError("Unexpected power split")
            write(root, f"power-{split.lower()}.txt", data)


def encode_sms(message):
    # Stable, vocabulary-free word IDs. Reserve 0 for the blank suffix.
    words = re.findall("[a-z0-9]+", message.lower(), flags=re.ASCII)[:24]
    ids = [int.from_bytes(sha256(w.encode()).digest()[:4], "big") % 4095 + 1 for w in words]
    return " ".join(map(str, ids + [0] * (24 - len(words))))


def sms(root, raw):
    with ZipFile(BytesIO(raw)) as z:
        rows = z.read("SMSSpamCollection").decode("utf8").splitlines()
    if len(rows) != 5574:
        raise ValueError("Unexpected SMS corpus")
    parts = {"train": [], "test": []}
    for row in rows:
        label, message = row.split("\t", 1)
        ids = encode_sms(message)
        part = "test" if sha256(ids.encode()).digest()[0] < 51 else "train"
        parts[part].append(f"{dict(ham=0, spam=1)[label]} {ids}\n")
    for part, samples in parts.items():
        print(part, len(samples), "SMS", sum(s.startswith("1 ") for s in samples), "spam")
        write(root, f"sms-{part}.txt", "".join(samples).encode("ascii"))


def alice(root, raw):
    book = raw.replace(b"\r\n", b"\n")
    start = book.index(b"CHAPTER I.")
    split = book.index(b"CHAPTER XII.")
    end = book.index(b"THE END", split) + len(b"THE END")
    write(root, "alice-train.txt", book[start:split])
    write(root, "alice-test.txt", book[split:end])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("task", nargs="?", choices=SOURCES)
    args = parser.parse_args()
    (args.directory / "sources").mkdir(parents=True, exist_ok=True)
    for name, prepare in [("air", air), ("power", power), ("sms", sms), ("alice", alice)]:
        if args.task in (None, name):
            prepare(args.directory, source(args.directory, name))


if __name__ == "__main__":
    main()
