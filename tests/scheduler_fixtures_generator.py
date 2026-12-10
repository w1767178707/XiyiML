"""Regenerate CPU learning-rate fixtures (development only; no Rust dependency)."""
from pathlib import Path
import torch

torch.set_num_threads(1)
rows = [f"# PyTorch {torch.__version__}; CPU; two optimizer groups; float64 rates"]

def curve(name, factory, count):
    params = [torch.nn.Parameter(torch.tensor([1.], dtype=torch.float64)) for _ in range(2)]
    optimizer = torch.optim.SGD([{"params": [params[0]], "lr": .2}, {"params": [params[1]], "lr": .05}])
    scheduler = factory(optimizer)
    values = list(scheduler.get_last_lr())
    for _ in range(count):
        optimizer.step()
        scheduler.step()
        values.extend(scheduler.get_last_lr())
    rows.append(name + " " + " ".join(format(v, ".17g") for v in values))

lr = torch.optim.lr_scheduler
curve("linear", lambda o: lr.LinearLR(o, start_factor=.2, end_factor=.8, total_iters=5), 9)
curve("polynomial", lambda o: lr.PolynomialLR(o, total_iters=7, power=1.7), 11)
curve("constant", lambda o: lr.ConstantLR(o, factor=.3, total_iters=4), 8)
curve("restarts", lambda o: lr.CosineAnnealingWarmRestarts(o, T_0=3, T_mult=2, eta_min=.01), 25)
curve("restarts_fixed", lambda o: lr.CosineAnnealingWarmRestarts(o, T_0=3, T_mult=1, eta_min=.01), 10)
curve("onecycle", lambda o: lr.OneCycleLR(o, max_lr=[.8,.2],total_steps=16,pct_start=.25,div_factor=10,final_div_factor=100,cycle_momentum=False), 16)
curve("onecycle_three", lambda o: lr.OneCycleLR(o,max_lr=[.8,.2],total_steps=18,pct_start=.25,div_factor=10,final_div_factor=100,three_phase=True,cycle_momentum=False),18)
curve("onecycle_linear", lambda o: lr.OneCycleLR(o,max_lr=[.8,.2],total_steps=16,pct_start=.25,div_factor=10,final_div_factor=100,anneal_strategy="linear",cycle_momentum=False),15)
for name, mode, gamma in [("cyclic", "triangular",1.),("cyclic_half","triangular2",1.),("cyclic_exp","exp_range",.93)]:
    curve(name,lambda o,mode=mode,gamma=gamma:lr.CyclicLR(o,base_lr=[.01,.003],max_lr=[.2,.07],step_size_up=3,step_size_down=5,mode=mode,gamma=gamma,cycle_momentum=False),24)
curve("sequential", lambda o: lr.SequentialLR(o,[lr.LinearLR(o,start_factor=.2,total_iters=3),lr.CosineAnnealingLR(o,T_max=5,eta_min=.001),lr.ExponentialLR(o,gamma=.8)],milestones=[3,9]),15)
curve("chained", lambda o: lr.ChainedScheduler([lr.ConstantLR(o,factor=.4,total_iters=4),lr.LinearLR(o,start_factor=.25,end_factor=.9,total_iters=6),lr.StepLR(o,step_size=3,gamma=.7)]),12)
curve("chained_cosine",lambda o:lr.ChainedScheduler([lr.ExponentialLR(o,gamma=.95),lr.CosineAnnealingLR(o,T_max=4,eta_min=.002)]),14)
Path(__file__).with_name("fixtures").joinpath("scheduler_cpu.txt").write_text("\n".join(rows)+"\n")
