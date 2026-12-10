"""Native PyTorch CPU RNN options/unbatched oracle; oneDNN disabled for joint HVP."""
from pathlib import Path
import torch

torch.set_num_threads(1)
torch.backends.mkldnn.enabled=False
rows=[f"# PyTorch {torch.__version__}; CPU; one thread; oneDNN disabled", "# Native recurrent activations, bias, unbatched/projection and joint HVP"]
def emit(name,tensor):
    rows.append(name+"|"+",".join(format(v,".17g") for v in tensor.detach().reshape(-1).tolist()))
def values(shape,shift,dtype):
    n=1
    for d in shape:n*=d
    return torch.tensor([((i*17+5)%29)*.02-.18+shift for i in range(n)],dtype=dtype).reshape(shape)
def check(name,outputs,args):
    objective=0
    for i,out in enumerate(outputs):
        emit(name+f".out{i}",out)
        objective=objective+out.square().sum()*[1.,.3,.2][i]
    gradients=torch.autograd.grad(objective,args,create_graph=True,allow_unused=True)
    dot=0
    for i,(g,p) in enumerate(zip(gradients,args)):
        if g is None:g=p*0
        emit(name+f".g{i}",g)
        tangent=torch.tensor([.12+j*.025 for j in range(g.numel())],dtype=g.dtype).reshape(g.shape)
        dot=dot+(g*tangent).sum()
    for i,(h,p) in enumerate(zip(torch.autograd.grad(dot,args,allow_unused=True),args)):
        emit(name+f".h{i}",torch.zeros_like(p) if h is None else h)

for dtype,tag in [(torch.float64,"f64"),(torch.float32,"f32")]:
    for activation,bias,single in [("relu",False,True),("relu",True,False),("tanh",False,False)]:
        name=f"cell.{activation}.{int(bias)}.{tag}"
        model=torch.nn.RNNCell(2,3,nonlinearity=activation,bias=bias,dtype=dtype)
        ordered=[model.weight_ih]+([model.bias_ih] if bias else [])+[model.weight_hh]+([model.bias_hh] if bias else [])
        with torch.no_grad():
            for i,p in enumerate(ordered):p.copy_(values(p.shape,.03*i,dtype));emit(name+f".p{i}",p)
        x=values((2,) if single else (2,2),.07,dtype).requires_grad_()
        h=values((3,) if single else (2,3),-.04,dtype).requires_grad_()
        emit(name+".x",x);emit(name+".initial",h)
        check(name,[model(x,h)],[x,h]+ordered)
    for case in ["rnn_relu","rnn_tanh","gru","lstm_projected"]:
        name=f"sequence.{case}.{tag}"
        bias=case!="rnn_relu"
        cls=torch.nn.RNN if case.startswith("rnn") else torch.nn.GRU if case=="gru" else torch.nn.LSTM
        kw={"nonlinearity":"relu" if case=="rnn_relu" else "tanh"} if cls==torch.nn.RNN else ({"proj_size":2} if cls==torch.nn.LSTM else {})
        model=cls(2,3,num_layers=2,bidirectional=True,bias=bias,batch_first=True,dtype=dtype,**kw)
        ordered=[]
        for layer in range(2):
            for direction in range(2):
                suffix=f"_l{layer}"+("_reverse" if direction else "")
                for key in ["weight_ih"]+(["bias_ih"] if bias else [])+["weight_hh"]+(["bias_hh"] if bias else [])+(["weight_hr"] if cls==torch.nn.LSTM else []):
                    ordered.append(getattr(model,key+suffix))
        with torch.no_grad():
            for i,p in enumerate(ordered):p.copy_(values(p.shape,.005*i,dtype));emit(name+f".p{i}",p)
        # All sequence cases intentionally omit the batch dimension.
        x=values((4,2),.04,dtype).requires_grad_()
        h=values((4,2 if cls==torch.nn.LSTM else 3),.02,dtype).requires_grad_()
        emit(name+".x",x);emit(name+".initial",h)
        args=[x,h]
        if cls==torch.nn.LSTM:
            c=values((4,3),-.03,dtype).requires_grad_();emit(name+".cell",c)
            out,(last,cell)=model(x,(h,c));args.append(c);outputs=[out,last,cell]
        else:
            out,last=model(x,h);outputs=[out,last]
        check(name,outputs,args+ordered)

path=Path(__file__).resolve().parents[1]/"tests/fixtures/recurrent_options_cpu.txt"
path.write_text("\n".join(rows)+"\n",encoding="utf-8")
print(f"wrote {len(rows)-2} arrays to {path}")
