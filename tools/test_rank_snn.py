"""Regression tests for aggregating independent SNN measurements."""
import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .rank_snn import ranking
else:
    from rank_snn import ranking


class RankingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = [Path(tmp.name) / name for name in ("first", "second")]
        for path in self.runs:
            path.mkdir()
            self.write_run(path)

    def write_run(self, path, *, ns=(3, 4), reference=(5, 6), status="pass", rounded=False):
        name = "if_4x8x16_f16_infer"
        meta = dict(first=path.name, samples=2, torch_rounding=rounded)
        times = dict(xiyi_ns=ns, jelly_ns=reference)
        report = dict(metadata=meta, measurements={name: times})
        (path / "gpu.json").write_text(json.dumps(report), encoding="utf8")
        (path / "gpu.csv").write_text(
            f"name,reference,status\n{name},sj_cuda,{status}\n", encoding="utf8"
        )

    def test_stability_is_stricter_than_pooled_speed(self):
        self.write_run(self.runs[1], ns=(6, 7))
        row, = ranking(self.runs, "gpu")
        self.assertGreater(row["jelly_speedup"], 1)
        self.assertEqual(row["jelly_wins"], 1)
        self.write_run(self.runs[1], status="mismatch")
        row, = ranking(self.runs, "gpu")
        self.assertEqual(row["jelly_status"], "inconsistent")
        self.assertEqual(row["jelly_wins"], "")
        self.assertEqual(row["jelly_slow20_runs"], "")
        self.assertEqual(row["jelly_p95_speedup"], "")

    def test_strict_twenty_percent_boundary_per_run(self):
        for i, path in enumerate(self.runs):
            self.write_run(path, ns=(66+i, 66+i), reference=(50, 60))
        row, = ranking(self.runs, "gpu")
        self.assertEqual(row["jelly_slow20_runs"], 1)
        self.assertEqual(row["torch_slow20_runs"], "")
        self.assertAlmostEqual(row["jelly_p95_speedup"], 60/67)
        self.assertEqual(row["torch_p95_speedup"], "")

    def test_tail_uses_raw_samples_and_omits_unmeasured_reference(self):
        # 20 pooled samples: nearest-rank P95 is the 19th, not the maximum.
        for i in range(8):
            path = self.runs[0].parent / str(i)
            path.mkdir()
            self.write_run(path)
            self.runs.append(path)
        self.write_run(self.runs[-1], ns=(31, 90))
        row, = ranking(self.runs, "gpu")
        self.assertEqual(row["xiyi_us"], 0.004)
        self.assertEqual(row["xiyi_p95_us"], 0.031)
        self.assertEqual(row["jelly_p95_us"], 0.006)
        self.assertEqual(row["torch_p95_us"], "")

    def test_reject_invalid_or_incomparable_runs(self):
        for options in (dict(ns=[4]), dict(ns=[0, 2]), dict(rounded=True)):
            self.write_run(self.runs[1], **options)
            with self.subTest(options=options), self.assertRaises(ValueError):
                list(ranking(self.runs, "gpu"))
        self.write_run(self.runs[1])
        path = self.runs[1] / "gpu.csv"
        with path.open("a", encoding="utf8") as out:
            out.write("if_4x8x16_f16_infer,sj_cuda,pass\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            list(ranking(self.runs, "gpu"))
