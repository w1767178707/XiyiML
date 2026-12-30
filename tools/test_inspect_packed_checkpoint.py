"""No GPU, project build, external fixtures or third-party modules required."""
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
import unittest
from unittest.mock import patch

if __package__:
    from . import inspect_packed_checkpoint as inspector
else:
    import inspect_packed_checkpoint as inspector


def fixture(version=1, step=2, history=None, replay=False, extra=False, schema=b"([foo], [])",
            weight=0, precision=1, unexpected=None, ams=False, progress=False):
    fields, payload = {}, bytearray()

    def add(key, dtype, shape, data):
        start = len(payload)
        payload.extend(data)
        fields[key] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(payload)])

    def ints(key, *values):
        add(key, "I64", [len(values)], struct.pack(f"<{len(values)}q", *values))

    ints("gpu/version", 2 if extra else 1, 1, progress, progress, 0, 1, 4)
    if progress:
        ints("gpu/rng", 1, 0, 0)
        ints("gpu/scaler", *struct.pack("<8sB4dQQq", b"NFAMP001", 1, 256., 2., .5, 512.,
                                        1000, 12, -8276845800038992181))
        add("packed/running/0", "F32", [1], struct.pack("<f", 1.))
        schedule = struct.pack("<BQBQQdQdQdd", 0, 2, 0, 0, 1, .01, 1, .01, 2, 5., .1)
        padded = struct.pack("<q", len(schedule)) + schedule + bytes(-len(schedule) % 8)
        add("packed/schedule", "I64", [len(padded) // 8], padded)
    ints("packed/meta", version, precision, 1, 2, 0, 0, progress)
    ints("packed/slots", 0, step, -1, 0)
    ints("packed/schema", *schema)
    if replay:
        ints("packed/frame_v1", 1)
    if extra:
        ints("gpu/extras", 1, -5330774580137112225)
        ints("extra/dont_print_this", 4)
    if unexpected:
        ints(unexpected, 0)
    add("packed/groups", "F64", [1, 7], struct.pack("<7d", .01, 0, .9, .99, 1e-6, 0, ams))
    dtype = history or ("F32", "BF16", "F16")[version - 1]
    add("packed/history/0", dtype, [1, 2 + ams], bytes((2 + ams) * inspector.WIDTH[dtype]))
    for i in range(2):
        add(f"packed/weight/{i}", ("F16", "BF16")[precision - 1], [], bytes([weight, 0]))
    header = json.dumps(fields).encode()
    return struct.pack("<Q", len(header)) + header + payload


def edit(sample, key, fmt, *values):
    size, = struct.unpack_from("<Q", sample)
    offset = json.loads(sample[8:8 + size])[key]["data_offsets"][0]
    changed = bytearray(sample)
    struct.pack_into("<" + fmt, changed, 8 + size + offset, *values)
    return bytes(changed)


class Inspect(unittest.TestCase):
    def check(self, *samples, code=0, verify=False):
        with TemporaryDirectory() as tmp:
            args = [sys.executable, "-B", str(Path(__file__).with_name("inspect_packed_checkpoint.py"))]
            if verify:
                args.append("--verify-values")
            paths = []
            for i, sample in enumerate(samples):
                path = Path(tmp, f"private_{i}")
                path.write_bytes(sample)
                paths.append(path)
                if i:
                    args.append("--compare")
                args.append(str(path))
            out = subprocess.run(args, text=True, capture_output=True, check=False)
            self.assertEqual(out.returncode, code, out.stderr)
            self.assertNotIn("dont_print_this", out.stderr + out.stdout)
            self.assertNotIn(tmp, out.stderr + out.stdout)
            self.assertEqual([p.read_bytes() for p in paths], list(samples))
            if out.stdout:
                return json.loads(out.stdout)

    def test_migration_with_extras(self):
        old = b"FrameNorm(BatchNorm { framewise: true, dimensions: 2 })"
        current = old.replace(b"dimensions:", b"local_training: true, dimensions:")
        out = self.check(fixture(schema=old, extra=True),
                         fixture(schema=current, replay=True, extra=True))
        self.assertEqual(out["source"]["replay_option"], "load_checkpoint_with_extras_frame_v1")
        self.assertTrue(out["target"]["replay_saved"])
        self.assertEqual(out["comparison"]["different_records"], 0)

    def test_frozen_and_moment_precision(self):
        for version, precision in ((2, 2), (3, 1)):
            state = self.check(fixture(version, precision=precision))["source"]
            self.assertEqual(state["trainable"], 1)
            self.assertEqual(state["requires_shader_f16"], version == 3)

    def test_broken_records(self):
        for sample in (fixture()[:-1], fixture() + b"x", fixture(3, precision=2), fixture(step=3),
                       fixture(history="BF16"), fixture(replay=True), b"short"):
            self.check(sample, code=2)

    def test_exact_keys(self):
        for key in ("packed/meta/foo", "packed/stream", "packed/weight/01", "extra/", "extra"):
            self.check(fixture(unexpected=key), code=2)

    def test_native_scan_across_chunks(self):
        prefix = b" " * ((1 << 20) // 8 - 12) + b"action: Spikes(NativeScan { "
        for suffix in (b"params: [] })", b"gpu: Gpu(Context {}, Shared), params: [] })"):
            out = self.check(fixture(schema=prefix + suffix))
            self.assertTrue(out["source"]["requires_shader_f16"])
        self.check(fixture(schema=prefix + b"params: [] })", precision=2), code=2)

    def test_quoted_marker_is_not_a_kernel(self):
        # The chunk ends on the backslash of an escaped quote.
        label = b'"' + b"x" * ((1 << 20) // 8 - 2) + b'\\"action: Spikes(NativeScan { params: [] })"'
        self.assertFalse(self.check(fixture(schema=label))["source"]["requires_shader_f16"])

    def test_diff(self):
        diff = self.check(fixture(), fixture(weight=1), code=1)["comparison"]
        self.assertEqual(diff["different_records"], 2)
        self.assertEqual(diff["differing_categories"], ["weight"])

    def test_verify_cli_and_extra_checksum(self):
        sample = fixture(extra=True, progress=True)
        out = self.check(sample, sample, verify=True)
        self.assertTrue(out["source"]["values_verified"] and out["target"]["values_verified"])
        changed = edit(sample, "extra/dont_print_this", "q", 5)
        self.check(changed)  # The default only checks layout.
        self.check(sample, changed, code=2, verify=True)

    @staticmethod
    def verify(sample):
        with TemporaryFile() as f:
            f.write(sample)
            f.seek(0)
            return inspector.Archive(f).inspect(verify_values=True)

    def test_history_bits(self):
        key = "packed/history/0"
        for version, fmt, inf, sign in ((1, "III", 0x7f800000, 1 << 31),
                                        (2, "HHH", 0x7f80, 1 << 15),
                                        (3, "HHH", 0x7c00, 1 << 15)):
            data = fixture(version, ams=True, precision=2 if version == 2 else 1)
            self.verify(edit(data, key, fmt, sign + 1, sign, 0))
            for row in ((inf + 1, 0, 0), (0, sign + 1, 1), (0, 2, 1), (0, 0, inf)):
                with self.assertRaises(ValueError):
                    self.verify(edit(data, key, fmt, *row))
            with self.assertRaises(ValueError):
                self.verify(edit(fixture(version, step=0, ams=True), key, fmt, 1, 0, 0))

    def test_invalid_values(self):
        data = fixture(progress=True)
        for sample in (edit(data, "packed/weight/1", "H", 0x7c00),
                       edit(fixture(2, precision=2), "packed/weight/0", "H", 0xff81),
                       edit(data, "packed/groups", "ddd", .01, 0, 1 - 1e-12),
                       edit(data, "packed/groups", "d", 1e-40),
                       edit(data, "packed/groups", "d", .02),
                       edit(data, "packed/schedule", "q", 99),
                       edit(data, "gpu/rng", "qqq", 1, 0, 1),
                       edit(data, "gpu/scaler", "q", 0),
                       edit(data, "packed/running/0", "f", float("nan"))):
            with self.assertRaises(ValueError):
                self.verify(sample)

    def test_aligned_nested_streams(self):
        # Force multiple slot reads while weights and histories seek elsewhere.
        with patch.object(inspector, "CHUNK", 16):
            self.verify(fixture(3, ams=True, progress=True, extra=True))


if __name__ == "__main__":
    unittest.main()
