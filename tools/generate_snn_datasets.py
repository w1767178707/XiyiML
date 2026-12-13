"""SpikingJelly 2.1.0, h5py and SciPy CPU references for local recordings."""
import ast
import io
import math
from pathlib import Path
from importlib.util import find_spec
import logging
from types import SimpleNamespace
import tempfile

import h5py
import numpy as np
import scipy.io

root = Path(__file__).resolve().parents[1]
source = Path(find_spec('spikingjelly').origin).parent / 'datasets'
lines = []


def functions(stem, names):
    tree = ast.parse((source / (stem + '.py')).read_text(encoding='utf8'))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    context = dict(np=np, math=math, scipy=scipy, utils=SimpleNamespace(np_savez=np.savez),
                   logger=logging.getLogger('fixtures'))
    exec("from __future__ import annotations\n" + "\n".join(map(ast.unparse, nodes)), context)
    return context


def add(key, payload):
    lines.append(key + "\t" + payload)


def blob(key, payload):
    add(key, payload.hex())


def sparse(key, values):
    nonzero = np.flatnonzero(values)
    add(key, str(values.shape[0]) + " " + " ".join(f"{i}:{int(values.flat[i])}" for i in nonzero))


shd = functions('shd', [
    '_integrate_events_segment_to_frame', '_cal_fixed_frames_number_segment_index',
    '_integrate_events_by_fixed_frames_number', '_integrate_events_by_fixed_duration',
])
times = [[0., 0.001, 0.001, 0.002, 0.006], [0., 0.009], [0.002, 0.002], []]
units = [[699, 0, 0, 60, 61], [41, 12], [3, 3], []]
for tag, dtype, chunk in [('shd', 'f8', False), ('ssc', 'f4', True)]:
    buf = io.BytesIO()
    kwargs = {'compression': 'gzip', 'chunks': (2,)} if chunk else {}
    with h5py.File(buf, 'w') as f:
        f.create_dataset('labels', data=np.array([4, 12, 34 if chunk else 19, 0], dtype=np.uint8), **kwargs)
        for field, values, typ in [('times', times, dtype), ('units', units, 'i4')]:
            ds = f.create_dataset('spikes/' + field, (4,), dtype=h5py.vlen_dtype(np.dtype(typ)), **kwargs)
            for i, v in enumerate(values):
                ds[i] = np.array(v, dtype=typ)
        f.create_dataset('extra/keys', data=[1, 2])
    blob(tag, buf.getvalue())
    with h5py.File(buf, 'r') as f:
        for i in range(3):
            e = {'t': f['spikes/times'][i], 'x': f['spikes/units'][i]}
            for split in ['number', 'time']:
                sparse(f'{tag}.{i}.{split}', shd['_integrate_events_by_fixed_frames_number'](e, split, 4, 700))
            if i != 2:
                sparse(f'{tag}.{i}.ms', shd['_integrate_events_by_fixed_duration'](e, 2, 700))

mat = dict(ts=np.array([1, 120, 120, 135], dtype='u4'), x=np.array([1, 2, 5, 239], dtype='u1'),
           y=np.array([2, 3, 6, 179], dtype='u2'), pol=np.array([1., 1., 0., 1.]))
with tempfile.TemporaryDirectory() as tmp:
    src, dst = Path(tmp) / 'a.mat', Path(tmp) / 'a.npz'
    for compressed in [False, True]:
        scipy.io.savemat(src, mat, do_compression=compressed, oned_as='column')
        blob('mat' + str(int(compressed)), src.read_bytes()[:19] + b' ' * 97 + src.read_bytes()[116:])
    functions('asl_dvs', ['_read_mat_save_to_np'])['_read_mat_save_to_np'](src, dst)
    blob('asl', dst.read_bytes())

b = io.BytesIO()
np.save(b, np.array([[[10, 345, 259, 0, 7], [11, 12, 8, 1, 0]]], dtype='i4'))
blob('bullying', b.getvalue())
(root / 'tests/fixtures/snn_datasets.tsv').write_text("\n".join(lines) + "\n", encoding="utf8")
