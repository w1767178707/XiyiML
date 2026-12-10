"""CPU dataset/sampler oracle. Random streams differ, compare deterministic contracts."""
from pathlib import Path
import torch
from torch.utils.data import TensorDataset, Subset, ConcatDataset, StackDataset, SequentialSampler, BatchSampler, DistributedSampler, random_split

torch.set_num_threads(1)
rows=[f"# PyTorch {torch.__version__}; CPU; exact I64 and bool; deterministic dataset/sampler contracts"]
def emit(name,values):
    rows.append(name+"="+",".join(str(int(v)) for v in values))

inputs=torch.arange(10,dtype=torch.int64).reshape(5,2)+(1<<53)
targets=torch.tensor([True,False,True,False,True])
dataset=TensorDataset(inputs,targets)
subset=Subset(dataset,[3,0,3])
concat=ConcatDataset([Subset(dataset,[]),subset,dataset])
emit("subset.input",torch.stack([s[0] for s in subset]).flatten().tolist())
emit("subset.target",[s[1].item() for s in subset])
emit("concat.input",torch.stack([s[0] for s in concat]).flatten().tolist())
emit("concat.target",[s[1].item() for s in concat])
stack=StackDataset(dataset,dataset)
emit("stack.input",torch.stack([part[0] for part in stack[2]]).flatten().tolist())
for length,replicas in [(10,3),(2,5),(0,3)]:
    for drop in [False,True]:
        for rank in range(replicas):
            sampler=DistributedSampler(range(length),replicas,rank,shuffle=False,drop_last=drop)
            emit(f"distributed.{length}.{replicas}.{int(drop)}.{rank}",list(sampler))
for drop in [False,True]:
    batches=list(BatchSampler(SequentialSampler(range(10)),3,drop))
    emit(f"batch.{int(drop)}.lengths",[len(b) for b in batches])
emit("fraction.lengths",[len(s) for s in random_split(range(11),[0.3,0.3,0.4],generator=torch.Generator().manual_seed(7))])
Path(__file__).with_name("data_pipeline_cpu.txt").write_text("\n".join(rows)+"\n",encoding="utf-8")
print(rows[0],len(rows)-1,"arrays")
