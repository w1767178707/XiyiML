"""Check the CPU neural operator inventory against the pinned PyTorch documentation."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "https://raw.githubusercontent.com/pytorch/pytorch/v2.15.0/docs/source/"
MAPPED = {
    ("nn", "LinearCrossEntropyOptions"): "nn::LinearCrossEntropyConfig",
}


def inventory(section, text):
    group = ""
    for line in text.splitlines():
        if line.startswith("## "):
            group = line[3:]
        entry = re.fullmatch(r"    ([A-Za-z_][\w.]*)", line)
        if entry:
            name = entry[1].split(".")[-1]
            if section == "nn" and not (
                entry[1].startswith("nn.")
                and (group not in {"Utilities", "Lazy Modules Initialization"} or name in {"Flatten", "Unflatten"})
            ):
                continue
            yield group, name


def exports(directory, kinds):
    page = (directory / "index.html").read_text("utf8")
    items = {name for kind, name in re.findall(r'<dt><a class="(\w+)" href="\w+\.([\w]+)\.html"', page)
             if kind in kinds}
    for name, body in re.findall(r'<dt id="reexport\.([^"]+)">(.*?)</dt>', page):
        targets = re.findall(r'<a class="([^"]+)"', body)
        if targets and targets[-1] in kinds:
            items.add(name)
    return {item.lower(): item for item in items}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, help="offline directory containing nn.md and nn.functional.md")
    parser.add_argument("--doc-dir", type=Path, help="existing rustdoc directory for xiyiml_cpu_ann")
    parser.add_argument("--check", action="store_true", help="compare the generated tables with docs/ann-operators.md")
    args = parser.parse_args()
    docs = args.doc_dir
    if docs is None:
        metadata = json.loads(subprocess.check_output(
            ["cargo", "metadata", "--locked", "--offline", "--no-deps", "--format-version", "1"], cwd=ROOT
        ))
        package = "xiyiml-cpu-ann" if any(p["name"] == "xiyiml-cpu-ann" for p in metadata["packages"]) else "xiyiml"
        subprocess.run(["cargo", "doc", "--locked", "--offline", "--no-deps", "-p", package], cwd=ROOT, check=True)
        docs = Path(metadata["target_directory"]) / "doc" / package.replace("-", "_")
    result = []
    for section in ["nn","nn.functional"]:
        path = section.replace(".", "/")
        names = exports(docs / path, {"fn", "enum"} if section == "nn.functional" else {"struct", "enum", "trait", "type"})
        source = args.sources.joinpath(section+".md").read_text("utf8") if args.sources else urllib.request.urlopen(UPSTREAM+section+".md",timeout=45).read().decode("utf8")
        rows = []
        for group, name in inventory(section,source):
            local = names.get(name.lower())
            mapped = MAPPED.get((section,name))
            if local:
                dest = "`"+path.replace("/","::")+"::"+local+"`"
            elif mapped:
                assert mapped.split("::")[-1].lower() in names
                dest = "`"+mapped+"`"
            else:
                raise ValueError(f"Missing public API for torch.{section}.{name}")
            rows.append(f"| {group} | `{name}` | {dest} |")
        result.extend([f"## torch.{section}", "",
            f"核对 {len(rows)} 项，均可从 Rust 公共 API 访问。", "",
            "| 官方类别 | PyTorch 入口 | 希夷入口 |","| --- | --- | --- |",*rows,""])
    tables = "\n".join(result).rstrip()
    if args.check:
        document = (ROOT / "docs/ann-operators.md").read_text("utf8").rstrip()
        _, marker, existing = document.partition("## torch.nn\n")
        if marker + existing != tables:
            raise ValueError("docs/ann-operators.md differs from the public API inventory")
    else:
        print(tables)


if __name__ == "__main__":
    main()
