"""Create tiny ZIP archives with Python's standard library as an independent reader fixture."""
from io import BytesIO
from hashlib import md5
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def archive(names, zip64=False, symlink=False):
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        z.comment = b"fixture"
        for i, name in enumerate(names):
            info = ZipInfo(name)
            if symlink:
                info.create_system = 3
                info.external_attr = 0o120777 << 16
            if i % 2:
                info.compress_type = ZIP_DEFLATED
            with z.open(info, "w", force_zip64=zip64) as out:
                out.write(bytes([2, 3, 128, 0, 1, 1, 6, 0, 0, 2]))
    return buf.getvalue()


cases = {
    "digits": archive(["Train/3/00003.bin", "Train/7/00007.bin"]),
    "test": archive(["Test/3/00013.bin"], zip64=True),
    "dot": archive(["../outside.bin"]),
    "backslash": archive([r"x\..\outside.bin"]),
    "path": archive(["C:/outside.bin"]),
    "link": archive(["link"], symlink=True),
}
corrupt = bytearray(cases["digits"])
corrupt[30 + len("Train/3/00003.bin")] ^= 1
cases["corrupt"] = bytes(corrupt)
dest = Path(__file__).resolve().parents[1] / "tests/fixtures/snn_events_resources.tsv"
with dest.open("w", encoding="ascii", newline="\n") as f:
    for key, raw in cases.items():
        print(key, raw.hex(), sep="\t", file=f)
        print(key + ".md5", md5(raw).hexdigest(), sep="\t", file=f)
    print("long.md5", md5(b"0" * 65597).hexdigest(), sep="\t", file=f)
