"""Development-only PyTorch CPU search and histogram reference."""
from pathlib import Path
import torch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
records = [f"# PyTorch {torch.__version__}; CPU; threads=1; histogram autograd unsupported"]


def save(name, value):
    values = value.detach().reshape(-1).tolist()
    records.append(name + "|" + ",".join(str(v) if isinstance(v, int) else format(v, ".17g") for v in values))


def search(name, sequence, values, sorter=None):
    for right in [False, True]:
        save(name + (".right" if right else ".left"),
             torch.searchsorted(sequence, values, right=right, sorter=sorter))


search("special", torch.tensor([-torch.inf, -1., 0., 0., 1., 4., torch.inf]),
       torch.tensor([[-torch.inf, -2., 0., .5], [1., 4., torch.inf, torch.nan]]))
search("batch", torch.tensor([[1., 3., 3., 7.], [0., 2., 4., 9.]]),
       torch.tensor([[0., 3., 8.], [-torch.inf, 2., torch.inf]]))
u = torch.tensor([[3., 1., 1., 8.], [4., 2., 9., 0.]])
search("sorter", u, torch.tensor([[0., 1., 3., 8.], [0., 2., 8., 10.]]), u.argsort())
big = 2**60
search("integer", torch.tensor([-2**63, big, big+1, big+2, 2**63-1]),
       torch.tensor([-2**63, big-1, big, big+1, big+2, 2**63-1]))
for name, dtype in [("f16", torch.float16), ("bf16", torch.bfloat16), ("f32", torch.float32)]:
    search(name, torch.tensor([-3., -.25, .25, 2.], dtype=dtype),
           torch.tensor([-4., -.25, 0., .25, 3., torch.nan], dtype=dtype))
search("noncontiguous", torch.tensor([[0., 2., 4.], [1., 3., 7.]]).t(),
       torch.tensor([[0., 1., 3.], [2., 4., 9.]]).t())
search("scalar", torch.tensor([1., 3., 5.]), torch.tensor(3.))
search("mixed", torch.tensor([1, 2, 2**62]),
       torch.tensor([1., 2., torch.nan, torch.inf, -torch.inf]))
for right in [False, True]:
    save("bucket" + (".right" if right else ".left"),
         torch.bucketize(torch.tensor([[-torch.inf, -1., 0., 1., 3., torch.inf, torch.nan]]),
                         torch.tensor([-1., 0., 2.]), right=right))


def histogram(name, x, **kwargs):
    hist, edges = torch.histogram(x, **kwargs)
    save(name + ".hist", hist)
    save(name + ".edges", edges)


x = torch.tensor([[-1., 0., 1., 2.], [2.5, 3., torch.nan, torch.inf]])
w = torch.tensor([[1., 2., 3., 4.], [.5, 1.5, 2., 3.]])
for density in [False, True]:
    suffix = "density" if density else "count"
    histogram("equal." + suffix, x, bins=3, range=(0., 3.), weight=w, density=density)
    histogram("edges." + suffix, x.t(), bins=torch.tensor([0., .5, 2., 3.]),
              weight=w.t(), density=density)
histogram("constant", torch.tensor([2., 2., 2.]), bins=4)
histogram("empty", torch.empty(0, 2), bins=3)
histogram("empty_density", torch.empty(0), bins=3, density=True)
histogram("equal_range", torch.tensor([2., 2., 1.5, 2.5]), bins=2, range=(2., 2.))
histogram("negative_weights", torch.tensor([0., 1., 2.]), bins=2,
          weight=torch.tensor([2., -1., 3.]), density=True)
histogram("f32_hist", torch.tensor([0., .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.], dtype=torch.float32),
          bins=5, range=(0., 1.), density=True)
histogram("f32_boundary", torch.linspace(0., 1., 4, dtype=torch.float32), bins=3, range=(0., 1.))
for r, bounds in enumerate([(-1., 2.), (.1, .9), (-2.3, 5.7)]):
    for bins in [2, 3, 4, 6]:
        edges = torch.linspace(*bounds, bins + 1, dtype=torch.float32)
        points = torch.cat([edges, torch.nextafter(edges, torch.full_like(edges, -torch.inf)),
                            torch.nextafter(edges, torch.full_like(edges, torch.inf))])
        name = f"f32_boundary_{r}_{bins}"
        save(name + ".input", points)
        histogram(name, points, bins=bins, range=bounds)


def histogramdd(name, x, **kwargs):
    hist, edges = torch.histogramdd(x, **kwargs)
    save(name + ".hist", hist)
    for i, edge in enumerate(edges):
        save(name + f".edge{i}", edge)


p = torch.tensor([[[0., 0.], [1., 1.], [2., 2.]],
                  [[0., 2.], [1., .5], [3., torch.nan]]])
pw = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
for density in [False, True]:
    suffix = "density" if density else "count"
    histogramdd("dd_equal." + suffix, p, bins=[2, 2], range=(0., 2., 0., 2.), weight=pw, density=density)
    histogramdd("dd_edges." + suffix, p.transpose(0, 1),
                bins=[torch.tensor([0., .5, 2.]), torch.tensor([0., 1., 2.])],
                weight=pw.t(), density=density)
histogramdd("dd_auto", torch.tensor([[0., -2., 4.], [2., 0., 4.], [1., -1., 4.]]), bins=[2, 2, 2])
histogramdd("dd_empty", torch.empty(0, 3), bins=[2, 3, 1], density=True)
histogramdd("dd_f32", torch.tensor([[0., 0.], [.2, .4], [.7, .8], [1., 1.]], dtype=torch.float32),
            bins=[3, 2], density=True)

Path(__file__).with_name("search_hist_cpu.txt").write_text("\n".join(records) + "\n", encoding="utf-8")
print(f"wrote {len(records)-1} arrays")
