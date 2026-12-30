"""Pool raw timings from compare_snn runs on one machine, keeping correctness failures."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def read_run(path, device):
    report = json.loads((path / f"{device}.json").read_text(encoding="utf8"))
    with (path / f"{device}.csv").open(encoding="utf8", newline="") as source:
        cases = {}
        for row in csv.DictReader(source):
            name = row["name"]
            if name in cases:
                raise ValueError(f"{path}: duplicate benchmark case {name}")
            cases[name] = row
    if not cases:
        raise ValueError(f"{path}: empty {device} benchmark")
    if cases.keys() != report["measurements"].keys():
        raise ValueError(f"{path}: CSV and JSON case lists differ")
    meta = report["metadata"].copy()
    meta.pop("first", None)
    meta.setdefault("torch_rounding", False)
    return meta, cases, report["measurements"]


def ranking(paths, device):
    runs = [read_run(p, device) for p in paths]
    meta, cases, _ = runs[0]
    for other, rows, _ in runs[1:]:
        if meta != other or cases.keys() != rows.keys():
            raise ValueError(f"{device}: different inputs, sample counts, versions or hardware")
    for name, case in cases.items():
        if any(rows[name]["reference"] != case["reference"] for _, rows, _ in runs):
            raise ValueError(f"{name}: reference backend changed")
        data = [measures[name] for _, _, measures in runs]

        def pooled(key):
            series = [m[key] for m in data]
            if any(len(s) != meta["samples"] for s in series):
                raise ValueError(f"{name}: wrong number of {key} samples")
            if any(type(t) is not int or t <= 0 for s in series for t in s):
                raise ValueError(f"{name}: invalid {key} timing")
            # Nearest-rank tail over the same raw samples as the median.
            # Do not average per-run percentiles or interpolate past the max.
            samples = sorted(t for s in series for t in s)
            return median(samples), samples[-1 - len(samples) // 20]

        # Three GPU representations use the same dense baseline. Only count packed once.
        variant = name.rsplit("_", 2)[1]
        dtype = variant if variant.startswith("f") else "f32"
        primary = variant not in ("event", "compact")
        xiyi, p95 = pooled("xiyi_ns")
        row = dict(device=device, name=name, dtype=dtype, primary=int(primary),
                   reference=case["reference"], xiyi_us=xiyi/1000, xiyi_p95_us=p95/1000)
        for label, prefix in (("jelly", ""), ("torch", "torch_")):
            states = {rows[name].get(prefix+"status", "skipped") for _, rows, _ in runs}
            state = next(iter(states)) if len(states) == 1 else "inconsistent"
            row[label+"_status"] = state
            key = label+"_ns"
            passed = state == "pass"
            if passed and any(key not in m for m in data):
                raise ValueError(f"{name}: missing {key} timing for a passing result")
            if all(key in m for m in data):
                typical, tail = pooled(key)
                row[label+"_us"] = typical/1000
                row[label+"_p95_us"] = tail/1000
            else:
                row[label+"_us"] = row[label+"_p95_us"] = ""
            row[label+"_speedup"] = row[label+"_us"]/row["xiyi_us"] if passed else ""
            row[label+"_wins"] = (sum(median(m["xiyi_ns"]) < median(m[key]) for m in data)
                                  if passed else "")
        if row["jelly_status"] == row["torch_status"] == "pass":
            row["order"] = ">".join(sorted(("xiyi", "jelly", "torch"), key=lambda k: row[k+"_us"]))
        else:
            row["order"] = ""
        # Use pooled raw timings for the tail, and per-run medians for
        # reproducibility. Failed or missing references have no speed ratio.
        for label in ("jelly", "torch"):
            passed = row[label+"_status"] == "pass"
            row[label+"_p95_speedup"] = row[label+"_p95_us"]/row["xiyi_p95_us"] if passed else ""
            key = label+"_ns"
            row[label+"_slow20_runs"] = (
                sum(5 * median(m["xiyi_ns"]) > 6 * median(m[key]) for m in data)
                if passed else ""
            )
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "gpu"), help="compare only this device")
    args = parser.parse_args()
    if len({run.resolve() for run in args.runs}) != len(args.runs):
        parser.error("supply each benchmark run only once")
    rows = []
    for device in ((args.device,) if args.device else ("cpu", "gpu")):
        series = list(ranking(args.runs, device))
        rows.extend(series)
        for label in ("jelly", "torch"):
            eligible = [r for r in series if r["primary"] and r[label+"_status"] != "skipped"]
            checked = [r for r in eligible if r[label+"_status"] == "pass"]
            ratios = [r[label+"_speedup"] for r in checked]
            wins = sum(x > 1 for x in ratios)
            if eligible:
                all_wins = sum(r[label+"_wins"] == len(args.runs) for r in eligible)
                tail_wins = sum(r[label+"_p95_speedup"] > 1 for r in checked)
                slow = sum(r[label+"_slow20_runs"] == len(args.runs) for r in checked)
                rate = median(ratios) if ratios else float("nan")
                print(f"{device} vs {label}: {wins}/{len(eligible)} faster, "
                      f"{all_wins}/{len(eligible)} faster in all {len(args.runs)} runs, "
                      f"{len(ratios)} passed, median {rate:.3f}x, "
                      f"{tail_wins} lower P95, {slow} over 20% slower in every run")
    with args.out.open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
