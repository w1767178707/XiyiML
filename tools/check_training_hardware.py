"""Check real Vulkan training paths. No remote connections without rank arguments."""
import argparse
from datetime import datetime, timezone
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from uuid import UUID
import xml.etree.ElementTree as ET


GPU = Path(__file__).resolve().parents[1] / "crates" / "xiyiml-gpu"
SCHEMA = "xiyiml.training-hardware.v1"
SHARDED = "two_process_two_adapters_offloaded_adamw"


def reject_device_loss(log, result):
    # A Vulkan queue failure may surface only at teardown after an apparent pass.
    for marker in ("VK_ERROR_DEVICE_LOST", "GPU device lost on "):
        if marker in log:
            result["reason"] = marker.strip()
            raise RuntimeError("Vulkan device lost, discarding the result")


def inventory(report):
    """List driver declarations independently of the executable training tests."""
    report["unverified"].append("same_model_training")
    try:
        run = subprocess.run(["vulkaninfo", "--text"], capture_output=True, timeout=45,
                             encoding="utf-8", errors="replace")
    except FileNotFoundError:
        report["reason"] = "vulkaninfo is unavailable"
        print("UNVERIFIED", report["reason"])
        return False
    reject_device_loss(run.stdout + "\n" + (run.stderr or ""), report)
    if run.returncode:
        raise RuntimeError(f"vulkaninfo exited {run.returncode}: {run.stderr.strip()}")
    sections = re.split(r"(?m)^GPU(\d+):[ \t]*\r?$", run.stdout)
    if len(sections) == 1:
        raise ValueError("no GPU sections in vulkaninfo output")
    devices = report["adapters"] = []
    groups = {}
    indices = set()
    for number, section in zip(sections[1::2], sections[2::2]):
        fields = dict(re.findall(r"(?m)^\s*(deviceName|deviceType|deviceID|vendorID|deviceUUID|driverVersion|driverName|apiVersion|subgroupSize|minSubgroupSize|maxSubgroupSize)"
                                 r"[ \t]*=[ \t]*(.+?)\s*$", section))
        if int(number) in indices or not {"deviceName", "deviceType", "deviceID", "vendorID"} <= fields.keys():
            raise ValueError(f"invalid or repeated vulkaninfo GPU{number}")
        indices.add(int(number))
        if not fields["deviceType"].endswith(("_DISCRETE_GPU", "_INTEGRATED_GPU")):
            continue
        # UUIDs distinguish repeat enumeration of the same adapter. Do not store
        # persistent device identifiers in portable reports.
        raw = fields.pop("deviceUUID", None)
        identity = UUID(raw).int if raw else 0
        if identity:
            key = (fields["vendorID"], fields["deviceID"], fields["deviceType"], fields["deviceName"])
            groups.setdefault(key, {}).setdefault(identity, int(number))
        features = {key: value == "true" for key, value in re.findall(
            r"(?m)^\s*(shaderFloat16|shader(?:BFloat16|Float8)\w*|cooperativeMatrix|vulkanMemoryModel|"
            r"storageBuffer(?:8|16)BitAccess|computeFullSubgroups|subgroupSizeControl|"
            r"robustBufferAccess2?|shaderUntypedPointers|deviceFault\w*)"
            r"\s*=\s*(true|false)\s*$", section)}
        fields["diagnostic_extensions"] = sorted(set(re.findall(
            r"(?m)^\s*(VK_(?:(?:KHR|EXT)_device_fault|NV_device_diagnostic(?:_checkpoints|s_config)))\s*:",
            section)))
        matrix_extensions = sorted(set(re.findall(
            r"(?m)^\s*(VK_(?:KHR|EXT|NV)_(?:cooperative_matrix2?|shader_bfloat16|shader_float8))\s*:",
            section)))
        stages = re.search(r"cooperativeMatrixSupportedStages:\s*count\s*=\s*(\d+)"
                           r"((?:\s+(?:VK_)?SHADER_STAGE_\w+)*)", section)
        if stages and len(names := stages[2].split()) == int(stages[1]):
            fields["cooperative_matrix_stages"] = names
        devices.append(dict(vulkaninfo_index=int(number), **fields, declared_features=features,
                            matrix_extensions=matrix_extensions))
        print(f"GPU{number}", fields["deviceName"], json.dumps(features, sort_keys=True))
    report["same_model_candidates"] = [list(ids.values()) for ids in groups.values() if len(ids) > 1]
    print("Vulkan candidate groups", report["same_model_candidates"])
    print("UNVERIFIED training and native matrix instructions. Driver declarations only.")
    return bool(devices)


def utc_time(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise argparse.ArgumentTypeError("include Z or an explicit UTC offset")
    return stamp.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def windows_events(report, start, end):
    """Read machine-wide GPU events. Never infer the culprit process or read a dump."""
    report.update(start_utc=start, end_utc=end, events=[])
    report["unverified"].extend(["process_attribution", "device_loss_root_cause"])
    interval = f"TimeCreated[@SystemTime >= '{start}' and @SystemTime < '{end}']"
    queries = {
        "System": f"*[System[{interval} and ((Provider[@Name='nvlddmkm'] and EventID=153)"
                  " or (Provider[@Name='Display'] and EventID=4101))]]",
        "Application": f"*[System[{interval} and Provider[@Name='Windows Error Reporting']"
                       " and EventID=1001] and EventData[Data[@Name='EventName']='LiveKernelEvent'"
                       " and Data[@Name='P1']='141']]",
    }
    reports = {}
    for channel, xpath in queries.items():
        try:
            run = subprocess.run(["wevtutil.exe", "qe", channel, "/q:" + xpath, "/f:xml",
                                  "/e:Events", "/uni:true"], capture_output=True, timeout=30)
        except FileNotFoundError:
            report["reason"] = "Windows event log reader wevtutil.exe is unavailable"
            print("UNVERIFIED", report["reason"])
            return False
        if run.returncode:
            raise RuntimeError(f"wevtutil {channel} exited {run.returncode}")
        try:
            events = ET.fromstring(run.stdout)
        except ET.ParseError as exc:
            raise ValueError(f"invalid {channel} event XML") from exc
        if events.tag != "Events":
            raise ValueError(f"unexpected {channel} event XML root")
        for event in events:
            system = event.find("{*}System")
            stamp = event.find("{*}System/{*}TimeCreated")
            provider = event.find("{*}System/{*}Provider")
            if stamp is None or not stamp.get("SystemTime") or provider is None:
                raise ValueError(f"missing {channel} event metadata")
            row = dict(time_utc=utc_time(stamp.get("SystemTime")), provider=provider.get("Name"),
                       event_id=int(system.findtext("{*}EventID", "")))
            if channel == "Application":
                # WER may log the same report twice. Do not persist its UUID, paths or addresses.
                data = {d.get("Name"): d.text for d in event.findall("{*}EventData/{*}Data")}
                if data.get("EventName") != "LiveKernelEvent" or data.get("P1") != "141":
                    continue
                row["live_kernel_code"] = "0x141"
                identity = UUID(data["ReportId"]).int if data.get("ReportId") else 0
                if identity:
                    row["report_group"] = reports.setdefault(identity, len(reports) + 1)
                if "IMAGE_nvlddmkm.sys" in (data.get("Bucket") or ""):
                    row["image"] = "nvlddmkm.sys"
            report["events"].append(row)
    report["events"].sort(key=lambda e: e["time_utc"])
    for event in report["events"]:
        print(json.dumps(event))
    if not report["events"]:
        print("No matching records in the requested time window.")
    print("UNVERIFIED process attribution and root cause. Several records can describe one incident.")
    return bool(report["events"])


def coordinator(value):
    host, sep, port = value.rpartition(":")
    if not sep or not port.isdecimal() or not 0 < int(port) < 65536:
        raise argparse.ArgumentTypeError("expected a numeric IP and port from 1 to 65535")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    ip = ipaddress.ip_address(host)
    if ip.is_unspecified or ip.is_multicast or getattr(ip, "ipv4_mapped", None):
        raise argparse.ArgumentTypeError("use a specific IPv4 or IPv6 coordinator")
    return (f"[{ip}]:{int(port)}" if ip.version == 6 else f"{ip}:{int(port)}", ip.is_loopback)


def check(report, directory, suite, case, marker="", **settings):
    # Never inherit a previous launch's choice of peer, rank or trust boundary.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("XIYIML_VERIFY_") and k not in ("XIYIML_TEST_SHARDED_GPU", "XIYIML_SAME_GPU")}
    env.update(settings)
    if directory:
        cmd = [directory / (suite + (".exe" if os.name == "nt" else ""))]
    else:
        cmd = ["cargo", "test", "--locked", "--test", suite, "--"]
    result = dict(suite=suite, case=case, status="failed")
    report["checks"].append(result)
    run = subprocess.run([*cmd, case, "--exact", "--ignored", "--nocapture"],
                         env=env, cwd=GPU, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         encoding="utf-8", errors="replace")
    log = run.stdout
    result["exit_code"] = run.returncode
    reject_device_loss(log, result)
    if run.returncode:
        for line in log.splitlines():
            if any(s in line for s in ("need 2 matching Vulkan GPUs", "no matching Vulkan GPU",
                                       "no Vulkan GPU at index", "Vulkan unavailable on this platform")):
                result.update(status="unverified", reason=line)
                print("UNVERIFIED", suite, line, flush=True)
                return False
    if run.returncode or "test result: ok. 1 passed; 0 failed;" not in log:
        raise RuntimeError(f"{suite}/{case} failed or did not execute\n{log}")
    if suite == "amp":
        flags = re.findall(r"(?m)\bSHADER_F16=(true|false)\s*$", log)
        if flags == ["false"]:
            result.update(status="unverified", reason="SHADER_F16=false")
            print("UNVERIFIED native FP16, selected Vulkan device lacks SHADER_F16", flush=True)
            return False
        if flags != ["true"]:
            raise RuntimeError("missing or conflicting SHADER_F16 evidence")
    if marker not in log:
        raise RuntimeError(f"{suite}/{case} missing confirmation")
    # With RUST_TEST_THREADS=1 libtest can prefix the first line of test output.
    log = log.replace(f"test {case} ... ", "")
    evidence = next((s.strip() for s in log.splitlines() if marker and marker in s), case)
    if report["mode"] in ("rank", "loopback"):
        # One explicit rank logs one confirmation. The loopback test starts a
        # child and logs both adapters, but neither process emits a confirmation.
        single = report["mode"] == "rank"
        expected = [str(report["rank"])] if single else ["0", "1"]
        adapters = sorted(re.findall(r"(?m)^rank (\d+) runs on (.*)$", log))
        if [rank for rank, _ in adapters] != expected or any(not name.strip() for _, name in adapters):
            raise RuntimeError("expected exactly one adapter per requested rank")
        confirmations = [line.strip() for line in log.splitlines() if "verified rank=" in line]
        if confirmations != ([marker] if single else []):
            raise RuntimeError("missing or conflicting rank confirmation")
        if single:
            result["adapter"] = adapters[0][1].strip()
        else:
            result["adapters"] = [name.strip() for _, name in adapters]
    elif report["mode"] == "pair":
        names = re.fullmatch(r"Vulkan replicas: (.+) and \1", evidence)
        if not names or settings["XIYIML_SAME_GPU"].lower() not in names[1].lower():
            raise RuntimeError(f"unexpected adapter pair: {evidence}")
        result["adapter"] = names[1]
    result.update(status="passed", evidence=evidence)
    print("PASS", suite, evidence, flush=True)
    return True


def unique_fields(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate JSON field")
    return out


def reject_number(value):
    raise ValueError(f"unexpected non-integer value {value}")


def read_rank(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_fields,
                      parse_constant=reject_number, parse_float=reject_number)
    if (not isinstance(data, dict) or data.get("schema") != SCHEMA
            or data.get("mode") != "rank" or data.get("status") != "passed"
            or "error" in data or "reason" in data):
        raise ValueError(f"{path}: expected a successful {SCHEMA} rank report")
    for key in ("host", "run_id", "coordinator"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"{path}: missing {key}")
    for key in ("rank", "device", "started_ns", "finished_ns"):
        if type(data.get(key)) is not int or data[key] < 0:
            raise ValueError(f"{path}: invalid {key}")
    rank, device = data["rank"], data["device"]
    if rank not in (0, 1) or not 0 < data["started_ns"] < data["finished_ns"]:
        raise ValueError(f"{path}: invalid rank or time interval")
    address, local = coordinator(data["coordinator"])
    if local or data.get("trusted") is not True or address != data["coordinator"]:
        raise ValueError(f"{path}: expected a trusted non-loopback coordinator")
    checks = data.get("checks")
    if not isinstance(checks, list) or len(checks) != 1 or not isinstance(checks[0], dict):
        raise ValueError(f"{path}: expected exactly one rank check")
    result = checks[0]
    if (result.get("suite") != "sharded_training" or result.get("case") != SHARDED
            or "reason" in result or "error" in result
            or result.get("status") != "passed" or type(result.get("exit_code")) is not int
            or result["exit_code"] != 0 or not isinstance(result.get("adapter"), str)
            or not result["adapter"].strip()
            or result.get("evidence") != f"verified rank={rank} device={device}"):
        raise ValueError(f"{path}: missing or inconsistent rank confirmation")
    return data


def rank_host(host):
    """Normalize local observations without resolving names or contacting a peer."""
    host = host.strip().casefold().rstrip(".")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        short = host.partition(".")[0]
        if not short or short in {"localhost", "localhost6", "ip6-localhost", "ip6-loopback"} or host.endswith(".localhost"):
            raise ValueError("expected a non-localhost rank hostname")
        return short
    # A numeric hostname must keep all octets. Treating 10.0.0.1 and 10.0.0.2
    # as short hostnames would collapse both to '10'.
    ip = getattr(ip, "ipv4_mapped", None) or ip
    if ip.is_loopback or ip.is_unspecified or ip.is_multicast:
        raise ValueError("expected a non-loopback rank hostname")
    return str(ip)


def compare_ranks(report, paths):
    # This compares local observations only. No peer lookup, connection or attestation.
    ranks = sorted(map(read_rank, paths), key=lambda r: r["rank"])
    a, b = ranks
    if a["rank"] != 0 or b["rank"] != 1:
        raise ValueError("expected ranks 0 and 1")
    for key in ("run_id", "coordinator"):
        if a[key] != b[key]:
            raise ValueError(f"ranks disagree on {key}")
    if rank_host(a["host"]) == rank_host(b["host"]):
        raise ValueError("expected two different hostnames")
    if max(r["started_ns"] for r in ranks) >= min(r["finished_ns"] for r in ranks):
        raise ValueError("rank execution intervals do not overlap. Check clock synchronization")
    report.update(status="consistent", run_id=a["run_id"], coordinator=a["coordinator"], ranks=ranks)
    print("CONSISTENT rank reports. Physical host separation requires independent confirmation.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, help="directory of prebuilt test binaries named by suite")
    parser.add_argument("--report", type=Path, help="write a JSON report, including failed checks")
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("inventory", help="list Vulkan driver declarations and possible adapter groups")
    events = modes.add_parser("windows-events", help="read local GPU errors and 0x141 reports without running GPU work")
    events.add_argument("start", type=utc_time, help="inclusive ISO 8601 time with UTC offset")
    events.add_argument("end", type=utc_time, help="exclusive ISO 8601 time with UTC offset")
    pair = modes.add_parser("pair", help="two distinct adapters of the same model")
    pair.add_argument("--model", default="", help="case-insensitive adapter name substring")
    modes.add_parser("precision", help="FP16 shader arithmetic and packed low-precision checks")
    modes.add_parser("loopback", help="two local GPU ranks using devices 0 and 1")
    rank = modes.add_parser("rank", help="one of two explicit GPU ranks")
    rank.add_argument("--coordinator", required=True, type=coordinator, metavar="IP:PORT")
    rank.add_argument("--rank", required=True, type=int, choices=(0, 1))
    rank.add_argument("--device", type=int, default=0, help="Vulkan adapter index on this host")
    rank.add_argument("--trusted", action="store_true", help="allow isolated trusted plaintext TCP")
    rank.add_argument("--run-id", help="shared unique session label, required for offline comparison")
    compare = modes.add_parser("compare-ranks", help="check two rank reports offline, in either order")
    compare.add_argument("reports", type=Path, nargs=2)
    args = parser.parse_args(argv)
    report = dict(schema=SCHEMA, mode=args.mode, started_ns=time.time_ns(),
                  status="failed", checks=[], unverified=[])
    if args.mode == "windows-events" and args.start >= args.end:
        parser.error("expected start before end")
    if args.mode in ("rank", "loopback", "compare-ranks"):
        report["unverified"].append("distinct_physical_hosts")
    if args.mode == "compare-ranks" and args.report:
        for source in args.reports:
            if args.report.resolve() == source.resolve() or (
                    args.report.exists() and source.exists() and args.report.samefile(source)):
                parser.error("output must differ from both inputs")
    if args.mode == "rank":
        address, local = args.coordinator
        if args.device < 0:
            parser.error("--device must be nonnegative")
        if not local and not args.trusted:
            parser.error("non-loopback requires --trusted on an isolated trusted network")
        if args.run_id is not None and not args.run_id.strip():
            parser.error("--run-id must not be empty")
        report.update(host=socket.gethostname(), run_id=args.run_id, coordinator=address,
                      rank=args.rank, device=args.device, trusted=args.trusted)
    try:
        if args.mode == "compare-ranks":
            compare_ranks(report, args.reports)
        elif args.mode == "inventory":
            report["status"] = "observed" if inventory(report) else "unverified"
        elif args.mode == "windows-events":
            report["status"] = "observed" if windows_events(report, args.start, args.end) else "unverified"
        else:
            report["status"] = "passed" if run_checks(args, report) else "unverified"
    except (RuntimeError, OSError, ValueError, argparse.ArgumentTypeError, subprocess.TimeoutExpired) as exc:
        report["error"] = str(exc)
        print("FAILED", exc, file=sys.stderr)
    if args.mode in ("inventory", "precision"):
        # Packed BF16/FP8 tests say nothing about native matrix instructions.
        half = next((c["status"] for c in report["checks"] if c["suite"] == "amp"), "not_tested")
        execution = dict(shader_f16=half, native_bf16_matrix="not_tested", native_fp8_matrix="not_tested")
        report["precision_execution"] = execution
        report["unverified"].extend(k for k, v in execution.items() if v in ("not_tested", "unverified"))
    report["finished_ns"] = time.time_ns()
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"failed": 1, "unverified": 2, "passed": 0, "consistent": 0, "observed": 0}[report["status"]]


def run_checks(args, report):
    bins = args.bin_dir.resolve() if args.bin_dir else None
    if args.mode == "pair":
        report["model"] = args.model
        return check(report, bins, "data_parallel", "synchronous_training_on_two_adapters",
                     "Vulkan replicas:", XIYIML_SAME_GPU=args.model)
    if args.mode == "precision":
        half = check(report, bins, "amp", "genuine_half_products_and_float_accumulation", "SHADER_F16=true")
        packed = check(report, bins, "packed16", "storage_round_trips_and_odd_row_products")
        backward = check(report, bins, "packed16",
                         "odd_tiled_linear_preserves_bias_and_both_transposed_gradients")
        fp8 = check(report, bins, "quantization", "device_fp8_products_and_packing_match_cpu_and_pytorch")
        print("UNVERIFIED native BF16/FP8 matrix instructions. Packed-format checks verify numerical behavior.")
        return half and packed and backward and fp8
    settings = {}
    marker = ""
    if args.mode == "rank":
        address, local = args.coordinator
        if not local:
            print("Using unauthenticated plaintext TCP. Each physical host must verify its own result.", flush=True)
        settings.update(XIYIML_VERIFY_COORDINATOR=address, XIYIML_VERIFY_RANK=str(args.rank),
                        XIYIML_VERIFY_DEVICE=str(args.device), XIYIML_VERIFY_TRUSTED=str(int(args.trusted)))
        marker = f"verified rank={args.rank} device={args.device}"
    return check(report, bins, "sharded_training", SHARDED, marker, **settings)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError) as exc:
        print("FAILED", exc, file=sys.stderr)
        sys.exit(1)
