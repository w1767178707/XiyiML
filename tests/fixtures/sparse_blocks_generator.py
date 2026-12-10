"""BSR/BSC CPU forward oracle plus fixed-support differentiable reference.

Native compressed block AD is not available for every operation/configuration.
We compare native to_dense for canonical forward, and obtain gradients/HVP from
an independent index_add assembly of the same stored block cells. This supports
rectangular blocks and has no derivative through the discrete support choice.
"""
from pathlib import Path
import torch

torch.set_num_threads(1)
rows = [f'# PyTorch {torch.__version__}; CPU; threads=1; F32/F64',
        '# Forward checked native BSR/BSC to_dense; derivatives use independent fixed-support index_add',
        '# Half VJP: native dense matmul on fixed support; native CPU block matmul is unavailable']

def emit(name, x):
    rows.append(name + '|' + ','.join(format(v, '.17g') for v in x.detach().reshape(-1).tolist()))

def parameter(shape, shift, dtype):
    n = 1
    for size in shape: n *= size
    return torch.tensor([(i % 7) * .17 - .4 + shift for i in range(n)], dtype=dtype).reshape(shape).requires_grad_()

def check(name, y, inputs):
    emit(name + '.out', y)
    gs = torch.autograd.grad(y.tanh().square().sum(), inputs, create_graph=True)
    dot = 0
    for i, g in enumerate(gs):
        emit(name + f'.g{i}', g)
        v = torch.arange(g.numel(), dtype=g.dtype).reshape(g.shape) * .031 + .17
        dot = dot + (g * v).sum()
    hs = torch.autograd.grad(dot, inputs, allow_unused=True, retain_graph=True)
    for i, (h, x) in enumerate(zip(hs, inputs)):
        emit(name + f'.h{i}', torch.zeros_like(x) if h is None else h)

def assembled(values, block_coordinates, shape):
    br, bc = values.shape[1:]
    indices = [((r * br + i) * shape[1] + c * bc + j)
               for r, c in block_coordinates for i in range(br) for j in range(bc)]
    return torch.zeros(shape[0] * shape[1], dtype=values.dtype).index_add(
        0, torch.tensor(indices, dtype=torch.int64), values.reshape(-1)).reshape(shape)

for dtype, suffix in [(torch.float64, '64'), (torch.float32, '32')]:
    for name, ptr, ind, coords in [
        ('bsr', [0, 2, 3], [0, 1, 1], [(0, 0), (0, 1), (1, 1)]),
        ('bsc', [0, 2, 3], [0, 1, 1], [(0, 0), (1, 0), (1, 1)]),
        ('duplicate', [0, 3, 4], [1, 0, 1, 1], [(0, 1), (0, 0), (0, 1), (1, 1)])]:
        v = parameter([len(ind), 3, 2], .1, dtype)
        b = parameter([3, 6], .3, dtype)
        values = v.transpose(1, 2)
        dense = assembled(values, coords, (4, 6))
        if name != 'duplicate':
            constructor = torch.sparse_bsr_tensor if name == 'bsr' else torch.sparse_bsc_tensor
            native = constructor(torch.tensor(ptr), torch.tensor(ind), values.detach(), size=(4, 6), check_invariants=True)
            torch.testing.assert_close(native.to_dense(), dense.detach())
        check(name + suffix + '.dense', dense, [v])
        check(name + suffix + '.mm', dense @ b.T, [v, b])
        check(name + suffix + '.transpose', dense.T, [v])

    data = []
    for i in range(24):
        r, c = i % 4, i // 4
        omit = (r // 2 == 0 and c // 3 == 1) or i % 4 == 0
        data.append(0. if omit else (i % 7) * .17 - .4)
    a = torch.tensor(data, dtype=dtype).reshape(6, 4).requires_grad_()
    b = parameter([6, 2], .2, dtype)
    # Fixed selected support includes all cells of a retained block, even zeros.
    matrix = a.T
    selected = [(r, c) for r in range(4) for c in range(6) if not (r < 2 and c >= 3)]
    flat_indices = torch.tensor([r * 6 + c for r, c in selected])
    sparse_dense = torch.zeros(24, dtype=dtype).index_add(0, flat_indices, matrix.reshape(-1)[flat_indices]).reshape(4, 6)
    torch.testing.assert_close(matrix.detach().to_sparse_bsr((2, 3)).to_dense(), sparse_dense.detach())
    check('from_dense' + suffix, sparse_dense @ b, [a, b])

for dtype, suffix in [(torch.float16, '16'), (torch.bfloat16, 'bf16')]:
    minimum = 2. ** (-24 if dtype == torch.float16 else -133)
    for name, value, incoming in [('subnormal', minimum, .5), ('large_seed', 1e-7, 65504.)]:
        v = torch.ones((1, 1, 1), dtype=dtype, requires_grad=True)
        source = torch.tensor([[value, 0.], [value, 0.]], dtype=dtype, requires_grad=True)
        b = source[:, :1].T
        y = v.reshape(1, 1) @ b
        seed = torch.full_like(y, incoming)
        gs = torch.autograd.grad(y, [v, source], grad_outputs=seed, create_graph=True)
        key = f'half{suffix}.{name}'
        emit(key + '.out', y)
        for i, g in enumerate(gs): emit(key + f'.g{i}', g)
        emit(key + '.mixed', torch.autograd.grad(gs[0].sum(), source)[0])

Path(__file__).with_name('sparse_blocks_cpu.txt').write_text('\n'.join(rows) + '\n', encoding='utf-8')
print(f'{sum(not s.startswith("#") for s in rows)} reference arrays')
