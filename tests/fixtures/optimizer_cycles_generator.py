"""Native PyTorch CPU float64 optimizer/momentum oracle, not a runtime dependency."""
from pathlib import Path
import math
import torch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
rows=[f"# PyTorch {torch.__version__}; CPU float64/default dtype float64; one thread; native optimizers+schedulers"]


def write(name,values):
    if isinstance(values,torch.Tensor): values=values.detach().flatten().tolist()
    rows.append(name+"="+",".join(f"{v:.17g}" for v in values))


def parameters(): return [torch.nn.Parameter(torch.tensor(v)) for v in [[1.,-2.,.5],[-.4,.8,1.3]]]


def assign_grads(params,step):
    for i,p in enumerate(params):
        absent=step%7==3 if i==0 else step%5==2
        zero=step%6==4 if i==0 else step%6==5
        p.grad=None if absent else torch.zeros_like(p) if zero else torch.tensor([math.sin((step+1)*.7+(i*3+j)*.4)*.3 for j in range(3)])


for name in ["sgd","nesterov","adam","rmsprop","adamax","radam","nadam","rprop","asgd"]:
    params=parameters()
    groups=[dict(params=[params[0]],lr=.07),dict(params=[params[1]],lr=.03)]
    if name not in ["rprop"]:
        groups[0]["weight_decay"]=.01;groups[1]["weight_decay"]=.02
    if name=="sgd": opt=torch.optim.SGD(groups,momentum=.7,dampening=.1)
    elif name=="nesterov": opt=torch.optim.SGD(groups,momentum=.9,nesterov=True)
    elif name=="adam": opt=torch.optim.Adam(groups,betas=(.7,.9),eps=1e-6,amsgrad=True)
    elif name=="rmsprop": opt=torch.optim.RMSprop(groups,alpha=.8,eps=1e-6,momentum=.5,centered=True)
    elif name=="adamax": opt=torch.optim.Adamax(groups,betas=(.7,.9),eps=1e-6)
    elif name=="radam": opt=torch.optim.RAdam(groups,betas=(.7,.9),eps=1e-6)
    elif name=="nadam": opt=torch.optim.NAdam(groups,betas=(.7,.9),eps=1e-6,momentum_decay=.004)
    elif name=="rprop": opt=torch.optim.Rprop(groups,etas=(.4,1.4),step_sizes=(.001,.2))
    else: opt=torch.optim.ASGD(groups,lambd=.02,alpha=.6,t0=2.)
    for step in range(13):
        rates=[.07*.9**step,.03*.95**step]
        moms=[(.0 if step<3 or step==7 else .8+.01*(step%4)),.65+.02*(step%3)]
        if name=="nesterov": moms=[.9,.9]
        if name=="rmsprop": moms=[.5+.01*(step%4),.65+.02*(step%3)]
        if name not in ["sgd","nesterov","rmsprop"]: moms=[.5+.03*(step%4),.65+.02*(step%3)]
        for i,g in enumerate(opt.param_groups):
            g["lr"]=rates[i]
            if "momentum" in g: g["momentum"]=moms[i]
            if "betas" in g: g["betas"]=(moms[i],g["betas"][1])
        assign_grads(params,step);opt.step()
        for i,p in enumerate(params):
            write(f"{name}.{step}.p{i}",p)
            state=opt.state[p]
            slots={"sgd":["momentum_buffer"],"nesterov":["momentum_buffer"],"adam":["exp_avg","exp_avg_sq","max_exp_avg_sq"],
                   "rmsprop":["square_avg","momentum_buffer","grad_avg"],"adamax":["exp_avg","exp_inf"],
                   "radam":["exp_avg","exp_avg_sq"],"nadam":["exp_avg","exp_avg_sq","mu_product"]}.get(name,[])
            for j,key in enumerate(slots):write(f"{name}.{step}.slot{j}.{i}",state.get(key,torch.empty(0)))
            if name=="rprop":
                write(f"{name}.{step}.previous{i}",state["prev"])
                write(f"{name}.{step}.size{i}",state["step_size"])
            if name=="asgd":
                write(f"{name}.{step}.average{i}",state["ax"])
                write(f"{name}.{step}.scalar{i}",[state["eta"].item(),state["mu"].item()])
        write(f"{name}.{step}.steps",[opt.state[p]["step"].item() if "step" in opt.state[p] else sum((s%7!=3 if i==0 else s%5!=2) for s in range(step+1)) for i,p in enumerate(params)])

for name in ["onecycle_cos_sgd","onecycle_linear_adam","onecycle_three_adam","cyclic_tri_sgd","cyclic_half_adam","cyclic_exp_sgd"]:
    params=parameters();groups=[dict(params=[params[0]],lr=.2),dict(params=[params[1]],lr=.05)]
    adam="adam" in name
    opt=torch.optim.Adam(groups,betas=(.9,.95),eps=1e-7,amsgrad=True) if adam else torch.optim.SGD(groups,momentum=.9,nesterov=True)
    onecycle=name.startswith("onecycle")
    if onecycle:
        three="three" in name;steps=18 if three else 16
        sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=[.4,.1],total_steps=steps,pct_start=.25,
            anneal_strategy="linear" if "linear" in name else "cos",three_phase=three,div_factor=10.,final_div_factor=100.,
            base_momentum=[.7,.6],max_momentum=[.95,.9])
    else:
        steps=15
        sched=torch.optim.lr_scheduler.CyclicLR(opt,base_lr=[.01,.003],max_lr=[.2,.07],step_size_up=3,step_size_down=5,
            mode="triangular2" if "half" in name else "exp_range" if "exp" in name else "triangular",gamma=.93,
            base_momentum=[.7,.6],max_momentum=[.95,.9])
    def emit(step):
        write(f"{name}.{step}.lrs",[g["lr"] for g in opt.param_groups])
        write(f"{name}.{step}.moms",[g["betas"][0] if adam else g["momentum"] for g in opt.param_groups])
        for i,p in enumerate(params):write(f"{name}.{step}.p{i}",p)
    emit(0)
    for step in range(steps):
        assign_grads(params,step);opt.step();sched.step();emit(step+1)

Path(__file__).with_name("optimizer_cycles_cpu.txt").write_text("\n".join(rows)+"\n",encoding="utf-8")
print(rows[0],"; arrays",len(rows)-1)
