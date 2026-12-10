"""Native CPU optimizer trajectories and independent pure unrolled derivatives.

Native SGD detaches its first momentum buffer, and native differentiable Adam
mutates saved state. Meta-gradients therefore use an explicit, out-of-place
PyTorch formulation retaining the first buffer graph. This intentional contract
is distinct from claiming native in-place differentiable optimizer equivalence.
"""
from pathlib import Path
import torch

torch.set_num_threads(1)
rows=[f"# PyTorch {torch.__version__}; CPU; one thread", "# Native value trajectories; independent out-of-place joint hypergradients/HVP"]
def emit(name,tensor):
    rows.append(name+"|"+",".join(format(v,".17g") for v in tensor.detach().reshape(-1).tolist()))

for dtype,suffix in [(torch.float64,"f64"),(torch.float32,"f32")]:
    for kind in ["sgd","momentum","nesterov","adam","adamw","amsgrad"]:
        name=kind+"."+suffix
        p=torch.tensor([.3,-.7,.9],dtype=dtype,requires_grad=True)
        if kind in ["sgd","momentum","nesterov"]:
            optimizer=torch.optim.SGD([p],lr=.03,momentum=0 if kind=="sgd" else .8,
                dampening=.15 if kind=="momentum" else 0,nesterov=kind=="nesterov",weight_decay=.07,maximize=kind=="nesterov",foreach=False)
        else:
            constructor=torch.optim.Adam if kind=="adam" else torch.optim.AdamW
            optimizer=constructor([p],lr=.03,betas=(.7,.86),eps=.04,weight_decay=.07,
                amsgrad=kind=="amsgrad",maximize=kind=="amsgrad",foreach=False)
        for step in range(6):
            gradient=torch.tensor([(-1)**j*(.13*(step+1)+.04*j) for j in range(3)],dtype=dtype)
            p.grad=None if step==2 else gradient
            optimizer.step()
            emit(f"{name}.grad{step}",gradient)
            emit(f"{name}.p{step}",p)
            state=optimizer.state[p]
            for key in ["momentum_buffer","exp_avg","exp_avg_sq","max_exp_avg_sq"]:
                if key in state:emit(f"{name}.{key}{step}",state[key])

    for kind in ["momentum","adam","adamw","amsgrad"]:
        name="meta."+kind+"."+suffix
        p0=torch.tensor([.3,-.7,.9],dtype=dtype,requires_grad=True)
        lr=torch.tensor(.06,dtype=dtype,requires_grad=True)
        wd=torch.tensor(.05,dtype=dtype,requires_grad=True)
        coefficient=torch.tensor(.7,dtype=dtype,requires_grad=True)
        other=torch.tensor(.12 if kind=="momentum" else .83,dtype=dtype,requires_grad=True)
        epsilon=torch.tensor(.04,dtype=dtype,requires_grad=True)
        args=[p0,lr,wd,coefficient,other]+([] if kind=="momentum" else [epsilon])
        target=torch.tensor([.8,-.2,.4],dtype=dtype)
        p=p0
        momentum=None
        first=torch.zeros_like(p);second=torch.zeros_like(p);maximum=torch.zeros_like(p)
        for step in range(1,4):
            loss=(p-target).square().sum()*.5 + p.sin().sum()*.02
            g,=torch.autograd.grad(loss,p,create_graph=True)
            if kind=="momentum":
                direction=g+p*wd
                momentum=direction if momentum is None else coefficient*momentum+(1-other)*direction
                p=p-lr*momentum
            else:
                if kind=="adam":g=g+p*wd
                first=coefficient*first+(1-coefficient)*g
                second=other*second+(1-other)*g.square()
                if kind=="amsgrad":maximum=torch.maximum(maximum,second)
                variance=maximum if kind=="amsgrad" else second
                denominator=variance.sqrt()/(1-other**step).sqrt()+epsilon
                base=p if kind=="adam" else p*(1-lr*wd)
                p=base-first/denominator*(lr/(1-coefficient**step))
        emit(name+".out",p)
        final_target=torch.tensor([-.1,.5,.2],dtype=dtype)
        objective=(p-final_target).square().sum()
        if kind=="momentum":objective=objective+momentum.square().sum()*.13
        else:
            objective=objective+first.square().sum()*.13+second.square().sum()*.07
            if kind=="amsgrad":objective=objective+maximum.square().sum()*.03
        emit(name+".objective",objective)
        grads=torch.autograd.grad(objective,args,create_graph=True)
        dot=0
        for i,g in enumerate(grads):
            emit(name+f".g{i}",g)
            v=torch.tensor([.17+i*.03+j*.01 for j in range(g.numel())],dtype=dtype).reshape(g.shape)
            dot=dot+(g*v).sum()
        for i,h in enumerate(torch.autograd.grad(dot,args)):emit(name+f".h{i}",h)

# Arbitrary differentiable warm states, rather than only zero initializers.
args=[torch.tensor(v,dtype=torch.float64,requires_grad=True) for v in
      [[.3,-.7],[.4,-.2],[.1,-.05],[.2,.4],[.25,.5]]]
p,g,old_first,old_second,old_maximum=args
effective=g+p*.07
first=old_first*.7+effective*.3
second=old_second*.86+effective.square()*.14
maximum=torch.maximum(old_maximum,second)
out=p-first/(maximum.sqrt()/(1-.86**8)**.5+.04)*(.03/(1-.7**8))
objective=out.square().sum()+first.square().sum()*.13+second.square().sum()*.07+maximum.square().sum()*.03
emit('warm.out',out)
emit('warm.objective',objective)
gradients=torch.autograd.grad(objective,args,create_graph=True)
dot=0
for i,g in enumerate(gradients):
    emit(f'warm.g{i}',g)
    vector=torch.tensor([.17+i*.03+j*.01 for j in range(g.numel())],dtype=torch.float64)
    dot=dot+(g*vector).sum()
for i,h in enumerate(torch.autograd.grad(dot,args)):emit(f'warm.h{i}',h)

path=Path(__file__).resolve().parents[1]/"tests/fixtures/functional_optim_cpu.txt"
path.write_text("\n".join(rows)+"\n",encoding="utf-8")
print(f"wrote {len(rows)-2} arrays to {path}")
