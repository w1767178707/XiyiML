"""Generate CPU event checks from SpikingJelly 2.1.0 source without loading its plotting stack."""
import ast
from importlib.util import find_spec
import math
from pathlib import Path
from struct import unpack
from tempfile import TemporaryDirectory
from typing import Optional, Union

import numpy as np
import torch
import tqdm
from spikingjelly.logger import logger

root = Path(find_spec("spikingjelly").origin).parent / "datasets"


def load(module, *functions):
    path = root / (module + ".py")
    tree = ast.parse(path.read_text(encoding="utf8"))
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in functions]
    assert len(tree.body) == len(functions)
    exec(compile(tree, str(path), "exec"), globals())


load("utils", "load_ATIS_bin", "integrate_events_segment_to_frame",
     "cal_fixed_frames_number_segment_index", "integrate_events_by_fixed_frames_number",
     "integrate_events_by_fixed_duration", "_class_index", "_split_class_indices",
     "split_to_train_test_set", "pad_sequence_collate", "padded_sequence_mask")
load("nav_gesture", "_readATIS_tddat")
load("transform", "random_temporal_delete")

rows = []


def record(key, values):
    numbers = np.array(values).astype(np.int64).reshape(-1).tolist()
    rows.append(f"{key}\t" + ",".join(map(str, numbers)))


with TemporaryDirectory() as tmp:
    path = Path(tmp) / "sample.bin"
    path.write_bytes(bytes.fromhex("00 00 80 00 0a 01 00 00 00 0a 00 01 00 00 0e "
                                   "00 01 00 00 0e 01 01 80 00 11 01 00 80 00 16"))
    events = load_ATIS_bin(path)
    record("atis", np.stack([events[key] for key in ("t", "x", "y", "p")], axis=1))
    for duration in (3, 5):
        record(f"duration{duration}", integrate_events_by_fixed_duration(events, duration, 2, 2))
    for split in ("number", "time"):
        record(split, integrate_events_by_fixed_frames_number(events, split, 4, 2, 2))
        record(f"range_{split}", np.stack(
            cal_fixed_frames_number_segment_index(events["t"], split, 4), axis=1))
    record("segment", integrate_events_segment_to_frame(events["x"], events["y"], events["p"],
                                                        2, 2, 2, 5))
    words = [(43, 303, 239, 1), (59, 5, 7, 0), (59, 3, 1, 1)]
    payload = b"".join((t | x << 32 | y << 41 | p << 49).to_bytes(8, "little")
                       for t, x, y, p in words)
    path.write_bytes(b"% Data\n\x00\x08" + payload)
    t, xy, pol, _ = _readATIS_tddat(path)
    record("nav", np.stack([t, xy[:, 0], 239 - xy[:, 1], pol], axis=1))

labels = [1, 0, 2, 1, 2, 1, 0, 0, 2, 2]
train, test = split_to_train_test_set(.6, list(enumerate(labels)), 4)
record("train", train.indices)
record("test", test.indices)
seq = [(torch.arange(t * 2).reshape(t, 2) + 10 * i, i) for i, t in enumerate((2, 4, 1, 3))]
x, y, lengths = pad_sequence_collate(seq)
record("padded", x.numpy())
record("lengths", lengths.numpy())
record("mask", padded_sequence_mask(lengths).numpy())
record("extended", padded_sequence_mask(lengths, 6).numpy())
torch.set_num_threads(1)
np.random.seed(7)
x = torch.arange(24., dtype=torch.float64).reshape(2, 6, 2).requires_grad_()
kept = random_temporal_delete(x, 3, True)
record("kept", kept.detach().numpy())
record("adjoint", torch.autograd.grad(kept.square().sum(), x)[0].numpy())
out = Path(__file__).resolve().parents[1] / 'tests/fixtures/snn_event_tools.tsv'
out.write_text("\n".join(rows) + "\n", encoding="utf8")
print(len(rows))
