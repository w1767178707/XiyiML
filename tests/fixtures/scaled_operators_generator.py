"""Regenerate with a CPU PyTorch build providing torch.nn.functional.scaled_mm."""
from pathlib import Path

import torch
from torch.nn import functional as F


def repeat_bytes(pattern, shape, dtype):
    count = shape.numel()
    return (torch.tensor(pattern, dtype=torch.uint8)
            .repeat((count + len(pattern) - 1) // len(pattern))[:count]
            .reshape(shape).view(dtype))


def pack_scales(table, rocm):
    # PyTorch v2.15 torch/testing/_internal/common_quantized.py::to_blocked
    rows, cols = table.shape
    tile_h, tile_w = (32, 8) if rocm else (128, 4)
    h = (rows + tile_h - 1) // tile_h
    w = (cols + tile_w - 1) // tile_w
    padded = torch.zeros((h * tile_h, w * tile_w), dtype=table.dtype)
    padded[:rows, :cols] = table
    if rocm:
        return padded.reshape(h, 2, 16, w, 2, 4).permute(0, 3, 5, 2, 4, 1).flatten()
    return (padded.reshape(h, 128, w, 4).permute(0, 2, 1, 3)
            .reshape(-1, 4, 32, 4).transpose(1, 2).flatten())


def generate():
    a = repeat_bytes([0x38, 0x40, 0x30, 0xb8, 0xc0, 0xa8],
                     torch.Size((16, 32)), torch.float8_e4m3fn)
    b = repeat_bytes([0x3c, 0xc0, 0x40, 0x38, 0xbc],
                     torch.Size((16, 32)), torch.float8_e5m2).T
    recipe = F.ScalingType.TensorWise
    native = F.scaled_mm(a, b, torch.tensor([0.5]), recipe,
                         torch.tensor([2.]), recipe, output_dtype=torch.float32)
    product = (a.float() * 0.5) @ (b.float() * 2)
    torch.testing.assert_close(native, product, atol=0, rtol=0)
    yield "native_fp8", native
    addend = torch.full_like(product, 0.375, dtype=torch.float16)
    yield "scaled_addmm", torch.addmm(addend.float(), a.float() * 0.5,
                                     b.float() * 2, beta=-2, alpha=0.25).half()
    yield "grouped_k", torch.stack([
        (a.float()[:, lo:hi] * 0.5) @ (b.float()[lo:hi] * 2)
        for lo, hi in [(0, 7), (7, 7), (7, 32)]
    ])
    groups = [(0, 7), (7, 7), (7, 32)]
    row_scales = (torch.arange(48) % 7 + 1).float().reshape(3, 16)
    block_tables = [torch.arange(16).reshape(16, 1).byte() % 5 + 125,
                    torch.arange(32).reshape(16, 2).byte() % 4 + 126]
    yield "grouped_blocks", torch.cat([pack_scales(t, False) for t in block_tables])
    outputs = []
    for group, (lo, hi) in enumerate(groups):
        if lo == hi:
            outputs.append(torch.zeros(16, 16))
            continue
        block = block_tables[int(group != 0)].view(torch.float8_e8m0fnu).float()
        factors = block.repeat_interleave(16, dim=1)[:, :hi-lo].T
        outputs.append((a.float()[:, lo:hi] * row_scales[group, :, None])
                       @ (b.float()[lo:hi] * factors))
    yield "grouped_local_scales", torch.stack(outputs)
    for name, dtype in [("e4m3", torch.float8_e4m3fn), ("e5m2", torch.float8_e5m2)]:
        yield name, torch.arange(256, dtype=torch.uint8).view(dtype).float()
    rows, k = 135, 160
    raw = repeat_bytes([56, 192, 40, 48, 72], torch.Size((rows, k)), torch.float8_e4m3fn)
    exponents = ((torch.arange(rows * 10) * 13 % 9) + 123).to(torch.uint8).reshape(rows, 10)
    scales = exponents.view(torch.float8_e8m0fnu).float().repeat_interleave(16, dim=-1)
    yield "swizzled_product", (raw.float() * scales) @ torch.ones(k, 1)
    yield "swizzle_32_4_4", pack_scales(exponents, False)
    yield "swizzle_32_8", pack_scales(exponents, True)


if __name__ == "__main__":
    lines = [f"# PyTorch {torch.__version__}; CPU"]
    for name, tensor in generate():
        lines.append(name + "=" + ",".join(str(x) for x in tensor.flatten().tolist()))
    Path(__file__).with_name("scaled_operators_cpu.txt").write_text("\n".join(lines) + "\n",
                                                                 encoding="utf-8")
