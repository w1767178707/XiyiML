"""Offline fixtures for the hardware reporter. Never launch Cargo or a peer."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import check_training_hardware as hw
else:
    import check_training_hardware as hw


PASS = "test result: ok. 1 passed; 0 failed; 0 ignored;"


class HardwareReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        runner = patch.object(hw.subprocess, "run")
        self.run_test = runner.start()
        self.addCleanup(runner.stop)
        self.run_test.side_effect = AssertionError("unexpected test launch")

    def invoke(self, status, *args, name="report.json"):
        path = self.folder / name
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            code = hw.main(["--report", str(path), *map(str, args)])
        self.assertEqual(code, status, output.getvalue())
        return json.loads(path.read_text(encoding="utf-8"))

    def logs(self, *logs):
        self.run_test.side_effect = [subprocess.CompletedProcess([], int(PASS not in log), log)
                                     for log in logs]

    def rank(self, rank, host=None):
        self.logs(f"rank {rank} runs on GPU {rank}\nverified rank={rank} device=0\n{PASS}")
        with patch.object(hw.socket, "gethostname", return_value=host or f"worker{rank}"), \
                patch.object(hw.time, "time_ns", side_effect=[1000 + rank, 2000 + rank]):
            return self.invoke(0, "rank", "--run-id", "fixture", "--coordinator", "192.0.2.1:1000",
                               "--rank", rank, "--trusted", name=f"{rank}.json")

    def test_consistent_only(self):
        self.rank(0)
        self.rank(1)
        result = self.invoke(0, "compare-ranks", self.folder / "1.json", self.folder / "0.json")
        self.assertEqual(result["status"], "consistent")
        self.assertIn("distinct_physical_hosts", result["unverified"])
        self.assertEqual([r["rank"] for r in result["ranks"]], [0, 1])
        self.assertEqual(self.run_test.call_count, 2)

    def test_reject_missing_or_mismatched_evidence(self):
        self.rank(0)
        rank = self.rank(1)
        path = self.folder / "1.json"
        for values in [
            dict(mode="loopback"), dict(status="unverified"), dict(rank=True), dict(rank=0),
            dict(coordinator="127.0.0.1:1000"), dict(coordinator="[::1]:1000"),
            dict(coordinator="192.0.2.1:1001"), dict(trusted=False),
            dict(run_id=None), dict(run_id="previous"), dict(host="WORKER0.example"),
            dict(host="127.0.0.2"), dict(host="::1"), dict(host="::ffff:127.0.0.1"),
            dict(host="worker.localhost."), dict(error="peer failed"), dict(reason="device lost"),
            dict(started_ns=2000), dict(device=1), dict(checks=[]),
            dict(checks=[dict(rank["checks"][0], exit_code=False)]),
            dict(checks=[dict(rank["checks"][0], reason="VK_ERROR_DEVICE_LOST")]),
        ]:
            with self.subTest(values=values):
                path.write_text(json.dumps(dict(rank, **values)), encoding="utf-8")
                result = self.invoke(1, "compare-ranks", self.folder / "0.json", path)
                self.assertEqual(result["status"], "failed")

    def test_numeric_hostnames_keep_all_octets_without_dns(self):
        with patch.object(hw.socket, "getaddrinfo", side_effect=AssertionError("unexpected DNS")):
            self.rank(0, "10.0.0.1")
            self.rank(1, "10.0.0.2")
            result = self.invoke(0, "compare-ranks", self.folder / "0.json", self.folder / "1.json")
            self.assertEqual(result["status"], "consistent")
            self.assertIn("distinct_physical_hosts", result["unverified"])
            self.assertEqual(hw.rank_host("::ffff:10.0.0.1"), hw.rank_host("10.0.0.1"))

    def test_compare_ranks_protects_hardlinked_input(self):
        self.rank(0)
        self.rank(1)
        first = self.folder / "0.json"
        original = first.read_bytes()
        alias = self.folder / "comparison.json"
        try:
            os.link(first, alias)
        except OSError as exc:
            self.skipTest(f"filesystem lacks hard links: {exc}")
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            hw.main(["--report", str(alias), "compare-ranks", str(first), str(self.folder / "1.json")])
        self.assertEqual(first.read_bytes(), original)

    def test_conflicting_or_duplicate_rank_logs_do_not_pass(self):
        valid = "rank 0 runs on GPU\nverified rank=0 device=0\n"
        for extra in ["rank 0 runs on other GPU", "rank 1 runs on GPU",
                      "verified rank=0 device=10", "verified rank=1 device=0", "verified rank=0 device=0"]:
            with self.subTest(extra=extra):
                self.logs(valid + extra + "\n" + PASS)
                result = self.invoke(1, "rank", "--coordinator", "127.0.0.1:1000", "--rank", 0)
                self.assertEqual(result["checks"][0]["status"], "failed")
        for bad in ["rank 1 runs on   ", "rank 1 runs on GPU\nrank 2 runs on GPU",
                    "rank 1 runs on GPU\nverified rank=1 device=0"]:
            self.logs("rank 0 runs on GPU\n" + bad + "\n" + PASS)
            self.invoke(1, "loopback")

    def test_loopback_alone_and_same_model_unavailable(self):
        self.logs(f"test {hw.SHARDED} ... rank 0 runs on A\nrank 1 runs on B\n{PASS}",
                  'Error: need 2 matching Vulkan GPUs for "A"')
        local = self.invoke(0, "loopback")
        self.assertEqual(local["checks"][0]["adapters"], ["A", "B"])
        self.assertIn("distinct_physical_hosts", local["unverified"])
        pair = self.invoke(2, "pair", "--model", "A")
        self.assertEqual(pair["status"], "unverified")
        self.assertEqual(pair["checks"][0]["status"], "unverified")

    def test_noop_or_invalid_json_fails(self):
        self.logs(PASS)
        self.invoke(1, "loopback")
        path = self.folder / "broken.json"
        for text in ('{"schema":1,"schema":2}', '{"exit_code":NaN}', '[]', '{'):
            path.write_text(text, encoding="utf-8")
            self.invoke(1, "compare-ranks", path, path)

    def test_same_model_names_required(self):
        self.logs("Vulkan replicas: A and B\n" + PASS, "Vulkan replicas: A and A\n" + PASS)
        self.invoke(1, "pair")
        self.assertEqual(self.invoke(0, "pair", "--model", "a")["checks"][0]["adapter"], "A")

    def test_device_loss_invalidates_success_even_at_teardown(self):
        for reason in ("VK_ERROR_DEVICE_LOST", "GPU device lost on A (simulated)"):
            self.logs("Vulkan replicas: A and A\n" + PASS + "\n" + reason)
            report = self.invoke(1, "pair", "--model", "A")
            self.assertIn(report["checks"][0]["reason"], reason)
            self.assertEqual(report["status"], "failed")

    def test_inventory_observes_features_without_claiming_training(self):
        def adapter(index, identity, device=1, kind="DISCRETE_GPU"):
            return (f"GPU{index}:\n vendorID = 0x10de\n deviceID = {device}\n deviceName = Test GPU\n"
                    f" deviceType = PHYSICAL_DEVICE_TYPE_{kind}\n deviceUUID = {identity:032x}\n"
                    " driverVersion = 1.2.3\n subgroupSize = 32\n VK_KHR_cooperative_matrix : extension revision 2\n"
                    " shaderBFloat16DotProduct = false\n shaderBFloat16CooperativeMatrix = true\n")
        log = (adapter(0, 1) + adapter(1, 1) + adapter(2, 2) + adapter(3, 3, 2)
               + adapter(4, 4, kind="CPU") + adapter(5, 0))
        self.run_test.side_effect = [subprocess.CompletedProcess([], 0, log)]
        report = self.invoke(0, "inventory")
        self.assertEqual(report["status"], "observed")
        self.assertEqual(report["checks"], [])
        self.assertEqual(report["same_model_candidates"], [[0, 2]])
        self.assertEqual(len(report["adapters"]), 5)
        self.assertNotIn("deviceUUID", json.dumps(report))
        self.assertIn("native_bf16_matrix", report["unverified"])
        self.assertEqual(report["adapters"][0]["driverVersion"], "1.2.3")
        self.assertEqual(report["adapters"][0]["matrix_extensions"], ["VK_KHR_cooperative_matrix"])
        self.assertEqual(report["adapters"][0]["declared_features"], {
            "shaderBFloat16DotProduct": False, "shaderBFloat16CooperativeMatrix": True,
        })

    def test_inventory_unavailable_or_invalid(self):
        self.run_test.side_effect = [FileNotFoundError(), subprocess.CompletedProcess([], 0, "GPU0:\n")]
        self.assertEqual(self.invoke(2, "inventory")["status"], "unverified")
        self.assertEqual(self.invoke(1, "inventory")["status"], "failed")

    def test_inventory_separates_declarations_and_execution(self):
        raw = ("GPU0:\r\n vendorID = 1\r\n deviceID = 2\r\n deviceName = A\r\n"
               " deviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\r\n"
               " cooperativeMatrixSupportedStages: count = 1\r\n  SHADER_STAGE_COMPUTE_BIT\r\n"
               " storageBuffer16BitAccess = true\r\n storageBuffer8BitAccess = true\r\n"
               " robustBufferAccess = true\r\n robustBufferAccess2 = false\r\n"
               " computeFullSubgroups = true\r\n subgroupSizeControl = false\r\n"
               " shaderFloat16 = true\r\n shaderBFloat16DotProduct = false\r\n"
               " shaderBFloat16CooperativeMatrix = true\r\n shaderFloat8Type = false\r\n"
               " deviceFault = true\r\n deviceFaultVendorBinary = false\r\n"
               " VK_EXT_device_fault : extension revision 2\r\n"
               " VK_NV_device_diagnostics_config : extension revision 2\r\n"
               " VK_NV_cooperative_matrix2 : extension revision 1\r\n")
        self.run_test.side_effect = [subprocess.CompletedProcess([], 0, raw, ""),
                                     subprocess.CompletedProcess([], 0, raw, "VK_ERROR_DEVICE_LOST")]
        report = self.invoke(0, "inventory")
        card = report["adapters"][0]
        self.assertEqual(card["cooperative_matrix_stages"], ["SHADER_STAGE_COMPUTE_BIT"])
        self.assertEqual(card["matrix_extensions"], ["VK_NV_cooperative_matrix2"])
        self.assertEqual(card["diagnostic_extensions"], ["VK_EXT_device_fault", "VK_NV_device_diagnostics_config"])
        for feature in ("storageBuffer16BitAccess", "storageBuffer8BitAccess",
                        "robustBufferAccess", "computeFullSubgroups"):
            self.assertIs(card["declared_features"][feature], True)
        for feature in ("robustBufferAccess2", "subgroupSizeControl"):
            self.assertIs(card["declared_features"][feature], False)
        self.assertNotIn("shaderUntypedPointers", card["declared_features"])
        self.assertIs(card["declared_features"]["deviceFault"], True)
        self.assertIs(card["declared_features"]["deviceFaultVendorBinary"], False)
        self.assertIs(card["declared_features"]["shaderBFloat16DotProduct"], False)
        self.assertIs(card["declared_features"]["shaderBFloat16CooperativeMatrix"], True)
        self.assertIs(card["declared_features"]["shaderFloat8Type"], False)
        self.assertNotIn("shaderFloat8CooperativeMatrix", card["declared_features"])
        self.assertEqual(set(report["precision_execution"].values()), {"not_tested"})
        self.assertEqual(self.invoke(1, "inventory")["reason"], "VK_ERROR_DEVICE_LOST")

    def test_windows_events_group_and_redact_reports(self):
        def event(provider, number, minute, data=""):
            return (f'<Event xmlns="urn:windows"><System><Provider Name="{provider}"/>'
                    f'<EventID>{number}</EventID><TimeCreated SystemTime="2026-12-29T10:{minute}:00.1234567Z"/>'
                    f'<Computer>private</Computer></System><EventData>{data}</EventData></Event>')

        def xml(body):
            return subprocess.CompletedProcess([], 0, f"<Events>{body}</Events>".encode("utf-16"))

        uid = "00000000-0000-0000-0000-000000000001"
        data = ('<Data Name="EventName">LiveKernelEvent</Data><Data Name="P1">141</Data>'
                f'<Data Name="ReportId">{uid}</Data><Data Name="AttachedFiles">private</Data>')
        bucket = '<Data Name="Bucket">LKD_0x141_Tdr:6_IMAGE_nvlddmkm.sys_Ampere</Data>'
        wer = "Windows Error Reporting"
        self.run_test.side_effect = [
            xml(event("nvlddmkm", 153, "04")),
            xml(event(wer, 1001, "06", data + bucket) + event(wer, 1001, "05", data)
                + event(wer, 1001, "07", data.replace(">141<", ">123<")))]
        r = self.invoke(0, "windows-events", "2026-12-29T18:03+08:00", "2026-12-29T10:08Z")
        self.assertEqual(r["status"], "observed")
        self.assertEqual(r["checks"], [])
        self.assertIn("device_loss_root_cause", r["unverified"])
        self.assertNotIn(uid, json.dumps(r))
        self.assertNotIn("private", json.dumps(r))
        self.assertEqual([e.get("report_group") for e in r["events"]], [None, 1, 1])
        self.assertEqual(r["events"][0]["provider"], "nvlddmkm")
        self.assertEqual(r["events"][2]["image"], "nvlddmkm.sys")
        for call in self.run_test.call_args_list:
            cmd = call.args[0]
            self.assertEqual(cmd[:2], ["wevtutil.exe", "qe"])
            self.assertIn(">= '2026-12-29T10:03:00.000000Z'", cmd[3])
            self.assertIn("< '2026-12-29T10:08:00.000000Z'", cmd[3])

    def test_windows_events_no_evidence_and_errors(self):
        args = "windows-events", "2026-12-29T10:03Z", "2026-12-29T10:08Z"
        empty = subprocess.CompletedProcess([], 0, b"<Events/>")
        self.run_test.side_effect = [FileNotFoundError(), empty, empty,
                                     subprocess.CompletedProcess([], 1, b""), subprocess.CompletedProcess([], 0, b"<")]
        self.assertEqual(self.invoke(2, *args)["status"], "unverified")
        self.assertEqual(self.invoke(2, *args)["events"], [])
        self.assertEqual(self.invoke(1, *args)["status"], "failed")
        self.assertEqual(self.invoke(1, *args)["status"], "failed")

    def test_windows_events_reject_ambiguous_intervals(self):
        for start in ["2026-12-29T10:03", "2026-12-29T18:08+08:00", "2026-12-29T10:09Z"]:
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                hw.main(["windows-events", start, "2026-12-29T10:08Z"])
        self.run_test.assert_not_called()

    def test_native_half_and_packed_checks_are_distinct(self):
        for available in (True, False):
            self.logs(f"GPU SHADER_F16={str(available).lower()}\n{PASS}", PASS, PASS, PASS)
            report = self.invoke(0 if available else 2, "precision")
            self.assertEqual(len(report["checks"]), 4)
            self.assertEqual(report["precision_execution"], dict(
                shader_f16="passed" if available else "unverified",
                native_bf16_matrix="not_tested", native_fp8_matrix="not_tested"))
            self.assertEqual("shader_f16" in report["unverified"], not available)

    def test_failed_half_does_not_start_later_checks(self):
        for log in ("GPU SHADER_F16=true\nGPU SHADER_F16=false\n" + PASS,
                    "GPU SHADER_F16=trueish\n" + PASS,
                    "GPU SHADER_F16=true\n" + PASS + "\nVK_ERROR_DEVICE_LOST"):
            self.logs(log)
            report = self.invoke(1, "precision")
            self.assertEqual(len(report["checks"]), 1)
            self.assertEqual(report["precision_execution"]["shader_f16"], "failed")
            self.assertEqual(report["precision_execution"]["native_bf16_matrix"], "not_tested")

    def test_reject_wrong_adapter_number(self):
        self.logs("rank 0 runs on GPU\nverified rank=0 device=10\n" + PASS)
        self.invoke(1, "rank", "--coordinator", "127.0.0.1:1000", "--rank", 0, "--device", 1)

    def test_non_loopback_requires_explicit_trust(self):
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            hw.main(["rank", "--coordinator", "192.0.2.1:1000", "--rank", "0"])
        self.run_test.assert_not_called()


if __name__ == "__main__":
    unittest.main()
