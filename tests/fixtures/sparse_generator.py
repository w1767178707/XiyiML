"""Development-only sparse CPU oracle; Rust tests consume the frozen text file."""
from pathlib import Path
import torch

torch.set_num_threads(1)
lines = [f"# torch={torch.__version__}; device=cpu; threads=1; sparse COO/CSR; objective=sum(output**2)"]

def save(name, value):
    lines.append(name + "\t" + ",".join(format(v, ".17g") for v in value.detach().reshape(-1).tolist()))

indices = torch.tensor([[2, 0, 2, 1, 0, 2], [1, 3, 1, 0, 3, 2]])
for dtype, label in [(torch.float64, "f64"), (torch.float32, "f32")]:
    values = torch.tensor([0.4, -0.7, 0.2, 1.3, 0.5, -0.8], dtype=dtype, requires_grad=True)
    dense = (torch.arange(12, dtype=dtype) * 0.17 - 0.6).reshape(4, 3).requires_grad_()
    sparse = torch.sparse_coo_tensor(indices, values, (3, 4))
    output = torch.sparse.mm(sparse, dense)
    output.square().sum().backward()
    save(f"{label}.mm", output)
    save(f"{label}.values_grad", values.grad)
    save(f"{label}.dense_grad", dense.grad)
    save(f"{label}.dense", sparse.to_dense())
    save(f"{label}.coalesced_values", sparse.coalesce().values())
    save(f"{label}.csr", torch.sparse.mm(sparse.coalesce().to_sparse_csr(), dense))

torch.set_default_dtype(torch.float64)
embedding = torch.nn.Embedding(8, 3, sparse=True, padding_idx=0)
with torch.no_grad():
    embedding.weight.copy_((torch.arange(24) * 0.1 - 0.7).reshape(8, 3))
optimizer = torch.optim.SparseAdam(embedding.parameters(), lr=0.03, betas=(0.8, 0.95), eps=1e-5)
for step, indices in enumerate([[1, 3, 1], [4, 3], [], [0, 0], [7, 1, 7, 2]]):
    optimizer.zero_grad()
    output = embedding(torch.tensor(indices, dtype=torch.long))
    (output.square().sum() * (1.0 + step * 0.1)).backward()
    save(f"embedding.step{step}.gradient", embedding.weight.grad.to_dense())
    optimizer.step()
    save(f"embedding.step{step}.weights", embedding.weight)
save("embedding.first_moments", optimizer.state[embedding.weight]["exp_avg"])
save("embedding.second_moments", optimizer.state[embedding.weight]["exp_avg_sq"])
save("embedding.step", torch.tensor(optimizer.state[embedding.weight]["step"]))

destination = Path(__file__).with_name("sparse_cpu.tsv")
destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Generated {len(lines)-1} sparse reference arrays using torch {torch.__version__}")
