"""Generate numeric NumPy archives and independent SpikingJelly 2.1.0 CPU expectations."""
import ast
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from typing import Union
import numpy as np

src = Path(find_spec("spikingjelly").origin).parent / "datasets"
for module, name in [("utils", "load_npz_frames"), ("es_imagenet", "_load_events")]:
    p = src / (module + ".py")
    tree = ast.parse(p.read_text(encoding="utf8"))
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name]
    exec(compile(tree, str(p), "exec"), globals())

rows = []


def record(key, value):
    rows.append(f"{key}\t{value}")


def archive(key, compress=True, **arrays):
    stream = BytesIO()
    (np.savez_compressed if compress else np.savez)(stream, **arrays)
    record(key, stream.getvalue().hex())
    stream.seek(0)
    return stream


data = dict(t=np.array([1, 2, 2, 4], dtype=">u4"), x=np.array([2, 6, 1, 2], dtype="u1"),
            y=np.array([1, 9, 3, 3], dtype="<i2"), p=np.array([1, 1, 0, 1], dtype=bool))
archive("stored", False, **data)
archive("compressed", True, **data)
stream = BytesIO()
np.save(stream, np.rec.fromarrays(list(data.values()), names="t,x,y,p"), allow_pickle=False)
record("structured", stream.getvalue().hex())
es = archive("es", pos=np.array([[8, 9, 50], [2, 3, 21]]), neg=np.array([[3, 5, 11]]))
events = _load_events(es)
record("es_values", ",".join(str(int(v)) for v in np.stack([events[k] for k in "txyp"], axis=1).flat))
frames = np.asfortranarray((np.arange(48).reshape(3, 2, 2, 4)/7).astype(">f8"))
sample = archive("frames", frames=frames)
record("values", ",".join(map(str, load_npz_frames(sample).flatten().tolist())))
archive("dynamic", frames=np.arange(4096, dtype=np.int16).reshape(32, 2, 8, 8))
archive("object", frames=np.array([None], dtype=object))
archive("shape", t=np.array([2]), x=np.arange(4), y=np.arange(4), p=np.arange(4))
archive("traversal", **{"../frames": frames})
out = Path(__file__).resolve().parents[1] / "tests/fixtures/snn_npz.tsv"
out.write_text("\n".join(rows) + "\n", encoding="utf8")
print(len(rows))
