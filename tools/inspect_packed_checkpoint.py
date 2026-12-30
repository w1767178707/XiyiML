"""Read-only checks and migration diffs for XiyiML packed Adam (stdlib only)."""
import argparse
import codecs
from itertools import chain, islice
import json
import math
import os
import re
import struct

WIDTH = {"I64": 8, "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "BOOL": 1}
FLOAT = {"F16": ("H", 0x7c00), "BF16": ("H", 0x7f80),
         "F32": ("I", 0x7f800000), "F64": ("Q", 0x7ff0000000000000)}
CHUNK = 1 << 20


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate header key")
    return obj


def fnv(data, value=0xcbf29ce484222325):
    # Same checksum as GPU application records and GradScaler::to_bytes.
    for byte in data:
        value = (value ^ byte) * 0x100000001b3 & 0xffffffffffffffff
    return value


def f32(value):
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def check_group(row):
    rate, decay, beta1, beta2, eps, _, _ = row
    # Mirror packed16/adam.rs after rounding to the actual device scalar type.
    require(all(map(math.isfinite, row)) and decay >= 0
            and (rate == 0 or f32(rate) >= 2**-126)
            and 2**-126 <= f32(eps) < math.inf
            and all(x >= 0 and f32(x) < 1 for x in (beta1, beta2))
            and math.isfinite(f32(f32(rate) * f32(decay))), "invalid Adam hyperparameters")


def check_values(data, dtype, name, lanes=1, zero_step=False):
    if dtype == "BOOL":
        require(max(data, default=0) <= 1, "invalid boolean in extra state")
    if dtype not in FLOAT:
        return
    fmt, exponent = FLOAT[dtype]
    rows = struct.iter_unpack(f"<{lanes}{fmt}", data)
    if lanes == 1:
        require(all(x & exponent != exponent for x, in rows), "nonfinite " + name)
        return
    # All supported positive floating encodings are monotonic. Accept signed
    # zero, even in the v3 sqrt(v) and sqrt(max_v) columns.
    sign = 1 << (WIDTH[dtype] * 8 - 1)
    if zero_step:
        require(all(x == 0 or x == sign for row in rows for x in row), "nonzero initial " + name)
    elif lanes == 2:
        require(all(m & exponent != exponent and (v < exponent or v == sign) for m, v in rows),
                "invalid Adam moments in " + name)
    else:
        require(all(m & exponent != exponent
                    and (0 if v == sign else v) <= (0 if vmax == sign else vmax) < exponent
                    for m, v, vmax in rows), "invalid AMSGrad moments in " + name)


class Archive:
    def __init__(self, file):
        self.file = file
        self.checked = set()
        size, = struct.unpack("<Q", file.read(8))
        total = os.fstat(file.fileno()).st_size
        require(0 < size <= min(total - 8, 100_000_000), "invalid header length")
        self.base = 8 + size
        self.fields = json.loads(file.read(size).decode("utf8"), object_pairs_hook=unique)
        require(isinstance(self.fields, dict), "invalid header")
        self.fields.pop("__metadata__", None)
        intervals = []
        for record in self.fields.values():
            require(isinstance(record, dict) and record.keys() == {"dtype", "shape", "data_offsets"},
                    "unexpected tensor descriptor")
            dtype, shape = record["dtype"], record["shape"]
            start, end = record["data_offsets"]
            require(dtype in WIDTH and isinstance(shape, list) and
                    all(type(n) is int and 0 <= n <= total for n in (start, end, *shape)),
                    "unsupported dtype or invalid record dimensions")
            require(end - start == math.prod(shape) * WIDTH[dtype], "wrong tensor length")
            intervals.append((start, end))
        cursor = 0
        for start, end in sorted(intervals):
            require(start == cursor, "overlapping records or gap")
            cursor = end
        require(self.base + cursor == total, "truncated checkpoint or trailing data")

    def check(self, name, dtype, shape=None):
        require(name in self.fields, "missing " + name)
        field = self.fields[name]
        require(field["dtype"] == dtype and (shape is None or field["shape"] == shape),
                "wrong type or shape for " + name)
        self.checked.add(name)
        return field["shape"]

    def chunks(self, name, alignment=1):
        start, end = self.fields[name]["data_offsets"]
        limit = max(alignment, CHUNK - CHUNK % alignment)
        while start < end:
            # A streamed slots table can trigger nested reads from other tensors.
            self.file.seek(self.base + start)
            size = min(limit, end - start)
            data = self.file.read(size)
            require(len(data) == size, "short read")
            yield data
            start += len(data)

    def verify_tensor(self, name, lanes=1, zero_step=False):
        dtype = self.fields[name]["dtype"]
        for data in self.chunks(name, lanes * WIDTH[dtype]):
            check_values(data, dtype, name, lanes, zero_step)

    def rows(self, name, fmt):
        row = struct.Struct(fmt)
        for data in self.chunks(name, row.size):
            yield from row.iter_unpack(data)

    def verify_extras(self, extras, expected):
        # GPU checksums cover a sorted standalone SafeTensors dictionary,
        # without the outer "extra/" namespace. Never print application keys.
        header, offset = {}, 0
        for key in sorted(extras):
            item = self.fields[key]
            start, end = item["data_offsets"]
            next_offset = offset + end - start
            name = key.removeprefix("extra/")
            require(name != "__metadata__", "reserved extra tensor name")
            header[name] = dict(dtype=item["dtype"], shape=item["shape"],
                                data_offsets=[offset, next_offset])
            offset = next_offset
        raw = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        value = fnv(raw, fnv(struct.pack("<Q", len(raw))))
        for name in header:
            for data in self.chunks("extra/" + name):
                check_values(data, header[name]["dtype"], "extra state")
                value = fnv(data, value)
        require(value == expected % 2**64, "extra state checksum mismatch")

    def verify_progress(self, rng, scaler):
        if rng:
            _, cached, bits = self.integers("gpu/rng", 3)
            spare, = struct.unpack("<d", struct.pack("<q", bits))
            require((cached == 0 and bits == 0) or (cached == 1 and math.isfinite(spare)),
                    "invalid cached RNG variate")
        if scaler:
            raw = bytes(self.integers("gpu/scaler", 65))
            magic, enabled, initial, growth, backoff, scale, interval, tracker, digest = (
                struct.unpack("<8sB4d3Q", raw))
            require(magic == b"NFAMP001" and enabled <= 1 and fnv(raw[:-8]) == digest
                    and 0 < f32(initial) < math.inf and 1 < growth < math.inf and 0 < backoff < 1
                    and 0 < scale < math.inf and scale == f32(scale) and tracker < interval,
                    "invalid GradScaler state or checksum")

    def verify_schedule(self, groups):
        # SchedulerState is a length-prefixed byte blob padded to whole I64s.
        stream = chain.from_iterable(self.chunks("packed/schedule"))

        def take(fmt):
            return struct.unpack(fmt, bytes(islice(stream, struct.calcsize(fmt))))

        size, kind, _, best = take("<qBQB")
        require(size > 0 and kind <= 15 and best <= 1, "invalid scheduler header")
        if best:
            require(math.isfinite(take("<d")[0]), "invalid scheduler metric")
        _, count = take("<QQ")
        require(count == groups, "scheduler group count mismatch")
        for _ in range(groups):
            require(0 <= take("<d")[0] < math.inf, "invalid base learning rate")
        require(take("<Q")[0] == groups, "scheduler rate count mismatch")
        for row in self.rows("packed/groups", "<7d"):
            require(take("<d")[0] == row[0], "scheduler and Adam learning rates differ")
        config, = take("<Q")
        expected_size = 42 + 8 * (best + 2 * groups + config)
        require(size == expected_size, "invalid scheduler byte count")
        for _ in range(config):
            require(math.isfinite(take("<d")[0]), "nonfinite scheduler configuration")
        padding = -size % 8
        require(bytes(islice(stream, padding + 1)) == bytes(padding), "invalid scheduler padding")

    def integers(self, name, n):
        self.check(name, "I64", [n])
        return struct.unpack(f"<{n}q", b"".join(self.chunks(name)))

    def schema_features(self):
        # Old graphs can contain hundreds of MB of encoded device debug state.
        shape = self.check("packed/schema", "I64")
        require(len(shape) == 1 and shape[0] > 0, "invalid packed/schema")
        frame = b"FrameNorm(BatchNorm { framewise: true, "
        old_frame = frame + b"dimensions:"
        current_frame = frame + b"local_training: true,"
        # Both v1 (gpu: Gpu(...)) and canonical (params: [...]) use this prefix.
        spike = b"action: Spikes(NativeScan { "
        overlap = max(len(old_frame), len(current_frame), len(spike)) - 1
        decoder = codecs.getincrementaldecoder("utf8")()
        legacy = current = native = quoted = False
        tail = escape = b""
        for raw in self.chunks("packed/schema"):
            low = raw[::8]
            require(raw.count(0) == len(low) * 7 + low.count(0), "invalid schema encoding")
            decoder.decode(low)
            # Debug-quoted parameter names and device labels are never graph nodes.
            # Preserve an incomplete escape and a partial marker between chunks.
            plain = re.sub(rb"\\.", b"\0", escape + low)
            escape = b"\\" if plain.endswith(b"\\") else b""
            parts = plain.split(b'"')
            text = tail + b"\0".join(parts[int(quoted)::2])
            quoted ^= len(parts) % 2 == 0
            legacy |= old_frame in text
            current |= current_frame in text
            native |= spike in text
            tail = b"" if quoted else text[-overlap:]
        decoder.decode(b"", final=True)
        require(not quoted and not escape, "incomplete schema string")
        return legacy, current, native

    def inspect(self, verify_values=False):
        fields = self.fields
        self.checked.clear()
        v, precision, groups, steps, half, rounding, schedule = self.integers("packed/meta", 7)
        gv, adam, rng, scaler, ema, _, _ = self.integers("gpu/version", 7)
        require(v in (1, 2, 3) and precision in (1, 2), "unsupported packed Adam format")
        require(gv in (1, 2) and adam == 1 and ema == 0, "unsupported training state")
        extras = {k for k in fields if k.startswith("extra/") and k != "extra/"}
        self.checked.update(extras)
        extra = len(extras)
        require((gv == 2) == bool(extra) == ("gpu/extras" in fields), "invalid extra records")
        if extra:
            count, digest = self.integers("gpu/extras", 2)
            require(count == extra, "wrong extra count")
            if verify_values:
                self.verify_extras(extras, digest)
        modes = self.integers("packed/arithmetic", 2) if "packed/arithmetic" in fields else (0, 0)
        require(all(x in (0, 1) for x in (half, rounding, *modes)), "invalid arithmetic flags")
        hint, current_frame, native_scan = self.schema_features()
        native = native_scan or v == 3 or any((half, *modes))
        require(not native or precision == 1, "F16 arithmetic requires F16 weights")
        for key, flag in (("gpu/rng", rng), ("gpu/scaler", scaler), ("packed/schedule", schedule)):
            require(flag == int(key in fields), "inconsistent " + key)
        if rng:
            self.check("gpu/rng", "I64", [3])
        for key in ("gpu/scaler", "packed/schedule"):
            if key in fields:
                require(len(self.check(key, "I64")) == 1, "invalid " + key)
        if verify_values:
            self.verify_progress(rng, scaler)
        replay = "packed/frame_v1" in fields
        if replay:
            require(self.integers("packed/frame_v1", 1) == (1,) and current_frame,
                    "invalid replay flag or missing frame normalization")
        for kind, dtype in (("running", "F32"), ("stream", "I64")):
            count = sum(k.startswith(f"packed/{kind}/") for k in fields)
            for i in range(count):
                key = f"packed/{kind}/{i}"
                self.check(key, dtype, [1] if kind == "stream" else None)
                if verify_values and kind == "running":
                    self.verify_tensor(key)

        n = sum(name.startswith("packed/weight/") for name in fields)
        require(0 < groups <= n, "invalid optimizer group count")
        self.check("packed/groups", "F64", [groups, 7])
        flags = None
        for row in self.rows("packed/groups", "<7d"):
            if verify_values:
                check_group(row)
            require(flags in (None, row[5:]) and all(x in (0, 1) for x in row[5:]),
                    "invalid Adam variant")
            flags = row[5:]
        lanes = 2 + int(flags[1])
        if verify_values and schedule:
            self.verify_schedule(groups)
        self.check("packed/slots", "I64", [n * 2])
        steps %= 2**64
        weights, history = ("F16", "BF16")[precision - 1], ("F32", "BF16", "F16")[v - 1]
        used, active = set(), 0
        for i, (group, step) in enumerate(self.rows("packed/slots", "<qq")):
            key = f"packed/weight/{i}"
            shape = self.check(key, weights)
            if verify_values:
                self.verify_tensor(key)
            if group == -1 and step == 0:
                continue
            require(0 <= group < groups and step % 2**64 <= steps, f"invalid optimizer slot {i}")
            used.add(group)
            active += 1
            key = f"packed/history/{i}"
            self.check(key, history, [math.prod(shape), lanes])
            if verify_values:
                self.verify_tensor(key, lanes, step == 0)
        require(len(used) == groups, "unused optimizer group")
        require(self.checked == fields.keys(), "unexpected checkpoint record")
        restore = "load_checkpoint_with_extras" if extra else "resume_adam"
        return dict(version=v, weights=weights, moments=history, steps=steps, groups=groups,
                    values_verified=verify_values,
                    parameters=n, trainable=active, rng=bool(rng), scaler=bool(scaler),
                    scheduler=bool(schedule), extra_records=extra, requires_shader_f16=native,
                    legacy_frame_hint=hint, replay_saved=replay,
                    restore=restore, replay_option=restore + "_frame_v1" if hint and v == 1 else None)


def compare(left, right):
    # The graph serializer and explicit replay flag can change on migration.
    state = (left.fields.keys() | right.fields.keys()) - {"packed/schema", "packed/frame_v1"}
    changed = set()
    equal = 0
    for key in state:
        a, b = left.fields.get(key), right.fields.get(key)
        if (a and b and a["dtype"] == b["dtype"] and a["shape"] == b["shape"] and
                all(x == y for x, y in zip(left.chunks(key), right.chunks(key), strict=True))):
            equal += 1
        else:
            namespace, _, suffix = key.partition("/")
            changed.add("extra" if namespace == "extra" else suffix.partition("/")[0])
    return dict(equal_records=equal, different_records=len(state) - equal,
                differing_categories=sorted(changed))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint")
    cli.add_argument("--verify-values", action="store_true",
                     help="scan weights, moments, buffers, groups, scheduler rates, RNG, scaler and extras")
    cli.add_argument("--compare", help="compare training records except graph schema and replay flag")
    args = cli.parse_args()
    stage = "source"
    try:
        with open(args.checkpoint, "rb") as file:
            left = Archive(file)
            result = {"source": left.inspect(args.verify_values)}
            if args.compare:
                stage = "target"
                with open(args.compare, "rb") as other:
                    right = Archive(other)
                    result["target"] = right.inspect(args.verify_values)
                    stage = "comparison"
                    result["comparison"] = compare(left, right)
    except (OSError, KeyError, TypeError, OverflowError, struct.error, UnicodeError, json.JSONDecodeError,
            RecursionError) as exc:
        cli.exit(2, f"{stage}: unreadable or malformed checkpoint ({type(exc).__name__})\n")
    except ValueError as exc:
        cli.exit(2, f"{stage}: invalid checkpoint: {exc}\n")
    print(json.dumps(result, indent=2))
    return int(bool(result.get("comparison", {}).get("different_records")))


if __name__ == "__main__":
    raise SystemExit(main())
