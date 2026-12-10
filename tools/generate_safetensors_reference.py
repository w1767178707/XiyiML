"""CPU SafeTensors interchange oracle. Development-only safetensors + torch.

Generate: python tools/generate_safetensors_reference.py
Validate Rust output: python tools/generate_safetensors_reference.py --verify PATH
"""
from pathlib import Path
import argparse
import json
import safetensors
from safetensors import safe_open
from safetensors.torch import save_file, load_file
import torch

torch.set_num_threads(1)
metadata = {"format": "pt", "来源": "希夷（XiyiML）v0.1.0-alpha 🦀", "escaped\"\\\n": "\x00\b\f\t\r"}

def values():
    return {
        "f16.bits": torch.tensor([0, 0x8000, 1, 0x3c00, 0x7c00, 0xfc00, 0x7d01, 0xfe01], dtype=torch.int32).to(torch.uint16).view(torch.float16),
        "bf16.bits": torch.tensor([0, 0x8000, 1, 0x3f80, 0x7f80, 0xff80, 0x7f81, 0xffc1], dtype=torch.int32).to(torch.uint16).view(torch.bfloat16),
        "f32.bits": torch.tensor([0, 0x80000000, 1, 0x3f800000, 0x7f800000, 0xff800000, 0x7f800001, 0xffc00001], dtype=torch.int64).to(torch.uint32).view(torch.float32),
        "f64.bits": torch.tensor([0, -(1<<63), 1, 0x3ff0000000000000, 0x7ff0000000000000, -0x10000000000000, 0x7ff0000000000001, -0x7ffffffffffff], dtype=torch.int64).view(torch.float64),
        "i64.exact": torch.tensor([-(1<<63), (1<<63)-1, (1<<53)+1, -((1<<53)+1), 0], dtype=torch.int64),
        "bool": torch.tensor([[True, False], [False, True]], dtype=torch.bool),
        "scalar": torch.tensor(-3.25, dtype=torch.float64),
        "empty.f32": torch.empty(4, 0, dtype=torch.float32),
        "empty.i64": torch.empty(0, 2, dtype=torch.int64),
        "view": torch.arange(12, dtype=torch.float32).reshape(3, 4).t().contiguous(),
        "unicode.层\"\\\n🦀": torch.tensor([2.5, -0.0], dtype=torch.float32),
    }

def raw(t):
    return t.reshape(-1).view(torch.uint8).tolist()

def verify(path):
    loaded = load_file(str(path), device="cpu")
    expected = values()
    assert loaded.keys() == expected.keys(), (loaded.keys(), expected.keys())
    for name, tensor in expected.items():
        actual = loaded[name]
        assert actual.dtype == tensor.dtype and actual.shape == tensor.shape, name
        assert raw(actual) == raw(tensor), name
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        assert handle.metadata() == metadata
    print(f"Verified {len(loaded)} tensors, storage bytes and metadata.")

parser = argparse.ArgumentParser()
parser.add_argument("--verify", type=Path)
args = parser.parse_args()
if args.verify:
    verify(args.verify)
else:
    target = Path(__file__).resolve().parents[1] / "tests/fixtures/safetensors_cpu.safetensors"
    save_file(values(), str(target), metadata=metadata)
    verify(target)
    record = {"torch": torch.__version__, "safetensors": safetensors.__version__, "device": "cpu", "tensors": len(values()), "notes": "Static binary fixture; all dtype storage bytes including signaling NaN and I64 extremes verified."}
    target.with_suffix(".json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
