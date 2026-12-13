"""Run the regression tests for the public API entries in the v0.1.2-alpha audit."""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "tests/fixtures/public_api_contracts.tsv"
LOCATION = ("rustdoc_path", "kind", "source", "line")
BASELINE_SHA256 = "d911374f32cbbe4ca557237c9fba016cf6c1d98ae4f3450ffcfda975495970c6"
CONTRACT_COUNT = 1666
TRAIT_COUNT = 1017
TRAIT_METHODS = {"clone", "cmp", "default", "eq", "fmt", "partial_cmp"}
NUMERICAL_REGRESSIONS = {
    "batch_norm_without_momentum_accumulates_batches",
    "configured_convolution_preserves_groups_bias_stride_and_circular_padding",
    "fractional_pool_samples_select_expected_spatial_windows",
    "lazy_initialization_uses_restored_rng_for_weights",
    "lazy_normalization_constructors_apply_epsilon_and_default_registration",
    "optimizer_groups_match_separately_stepped_optimizers",
    "recurrent_dropout_replays_outputs_after_rng_restore",
}
PASSED_TEST = re.compile(r"^test ([\w:]+) \.\.\. ok$", re.MULTILINE)


def read_rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != list(required):
            raise ValueError(f"{path}: expected columns {', '.join(required)}")
        for line, row in enumerate(reader, 2):
            if None in row or None in row.values():
                raise ValueError(f"{path}:{line}: incomplete or extra TSV fields")
            yield row


def locations(rows):
    return sorted(tuple(row[field] for field in LOCATION) for row in rows)


def verify_inventory(rows, baseline):
    original = locations(rows)
    if len(rows) != CONTRACT_COUNT or len({key[0] for key in original}) != CONTRACT_COUNT:
        raise ValueError(f"expected {CONTRACT_COUNT} distinct API paths")
    fingerprint = hashlib.sha256(
        "".join("\t".join(key) + "\n" for key in original).encode("utf-8")
    ).hexdigest()
    if fingerprint != BASELINE_SHA256:
        raise ValueError(f"API paths or historical locations changed (SHA-256 {fingerprint})")
    if baseline is not None:
        historical = read_rows(baseline, (*LOCATION, "entry_line"))
        if locations(row for row in historical if row["entry_line"] == "unmapped") != original:
            raise ValueError(f"{baseline}: unmapped paths or locations differ from the fixed inventory")


def run_target(target, trace):
    env = os.environ.copy()
    env.pop("XIYIML_API_TRACE", None)
    if trace is not None:
        env["XIYIML_API_TRACE"] = str(trace)
    command = ["cargo", "test", "--package", "xiyiml", "--locked", "--offline",
               "--test", target, "--", "--format", "pretty", "--color", "never"]
    print(f"Running {target}", flush=True)
    result = subprocess.run(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise ValueError(f"{target} failed (exit {result.returncode})\n{result.stdout}")
    return set(PASSED_TEST.findall(result.stdout))


def verify_trace(path, expected):
    observed = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for line, fields in enumerate(csv.reader(stream, delimiter="\t"), 1):
            if len(fields) != 2 or fields[0] in observed:
                raise ValueError(f"invalid or duplicate runtime trace entry at line {line}")
            observed[fields[0]] = fields[1]
    if observed != expected:
        missing = sorted(expected.items() - observed.items())
        extra = sorted(observed.items() - expected.items())
        raise ValueError(f"trait trace differs: missing {missing[:5]}, unexpected {extra[:5]}")


def verify(baseline):
    rows = list(read_rows(MATRIX, (*LOCATION, "target", "test")))
    verify_inventory(rows, baseline)
    targets = defaultdict(set)
    traits = {}
    for row in rows:
        path, target, test = row["rustdoc_path"], row["target"], row["test"]
        if not re.fullmatch(r"[A-Za-z0-9_]+", target) or not re.fullmatch(r"[\w:]+", test):
            raise ValueError(f"{path}: invalid integration test name")
        is_trait = path.rsplit("::", 1)[-1] in TRAIT_METHODS
        if is_trait != (target == "unmapped_traits"):
            raise ValueError(f"{path}: incorrect runtime trace target {target}")
        if is_trait:
            traits[path] = test
        targets[target].add(test)
    if len(traits) != TRAIT_COUNT:
        raise ValueError(f"expected {TRAIT_COUNT} trait paths, found {len(traits)}")
    mapped_tests = sum(map(len, targets.values()))
    targets["unmapped_numeric_audit"].update(NUMERICAL_REGRESSIONS)
    passed = {}
    with tempfile.TemporaryDirectory(prefix="xiyiml-api-") as temp:
        trace = Path(temp) / "trait-calls.tsv"
        for target, required in sorted(targets.items()):
            observed = run_target(target, trace if target == "unmapped_traits" else None)
            if missing := required - observed:
                raise ValueError(f"{target}: required tests did not pass: {', '.join(sorted(missing))}")
            passed[target] = sorted(observed)
        verify_trace(trace, traits)
    return {"verified_paths": len(rows), "traced_trait_paths": len(traits),
            "functional_paths": len(rows) - len(traits), "mapped_tests": mapped_tests,
            "baseline_sha256": BASELINE_SHA256, "passed_tests": passed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="compare to the original public-api.tsv")
    parser.add_argument("--output", type=Path, help="write the verification summary as JSON")
    args = parser.parse_args()
    if args.output and args.output.resolve() in {MATRIX, args.baseline and args.baseline.resolve()}:
        parser.error("choose a report path separate from the input inventories")
    try:
        report = verify(args.baseline)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, csv.Error) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Verified {report['verified_paths']} API paths, including {report['traced_trait_paths']} "
          "runtime trait calls.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
