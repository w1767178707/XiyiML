"""Generate CPU input, output, attribute and gradient hooks with SpikingJelly 2.1.0."""
from contextlib import ExitStack
from pathlib import Path

import torch
from spikingjelly.activation_based import monitor, neuron, surrogate
from spikingjelly.activation_based.op_counter import ac, flop, mac

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
net = torch.nn.Sequential(
    neuron.IFNode(step_mode="m", surrogate_function=surrogate.Sigmoid(4.0)),
    torch.nn.Sequential(neuron.LIFNode(
        tau=2.0, v_threshold=0.6, step_mode="m", surrogate_function=surrogate.Sigmoid(4.0)
    ))
)
x = ((torch.arange(20.).reshape(5, 2, 2) * 7 % 13) / 8).requires_grad_()
with ExitStack() as stack:
    hooks = {
        name: stack.enter_context(cls(net, neuron.BaseNode))
        for name, cls in [
            ("x", monitor.InputMonitor),
            ("y", monitor.OutputMonitor),
            ("dx", monitor.GradInputMonitor),
            ("dy", monitor.GradOutputMonitor),
        ]
    }
    hooks["voltage"] = stack.enter_context(monitor.AttributeMonitor("v", False, net, neuron.BaseNode))
    seed = (torch.arange(20.).reshape_as(x) - 11.) / 4
    net(x).backward(seed)
    values = {"seed": seed}
    for layer in ["0", "1.0"]:
        for name, hook in hooks.items():
            value, = hook[layer]
            values[f"{layer}.{name}"] = value
def measure(name, args, out, **options):
    return torch.tensor([getattr(module, f"_{kind}_{name}")(args, options, out)
                         for module, kind in [(flop, "flop"), (mac, "mac"),
                                              (ac, "ac" if name=="native_batch_norm" else "spike")]])

a = torch.arange(12.).reshape(2, 2, 3) % 2
b = torch.arange(24.).reshape(2, 3, 4) % 3 == 0
b = b.double()
for i, (x, y) in enumerate([(a, b), (a, b + 0.25), (a + 0.25, b), (a + 0.25, b + 0.25)]):
    values[f"bmm{i}"] = measure("bmm", (x, y), x @ y)
values["addmm"] = measure("addmm", (torch.ones(4), a[0], b[0]), None, alpha=2, beta=0.5)
for mode in [True, False]:
    values[f"bn{int(mode)}"] = measure("native_batch_norm", (a, a, a, a, a, mode), None)
q, k, v = torch.empty(2,4,3,5), torch.empty(2,2,7,5), torch.empty(2,2,7,8)
values["attention"] = torch.tensor([flop._flop_sdpa((q,k,v), {}, None),
                                    flop._flop_sdpa_backward((None,q,k,v), {}, None)])
with (Path(__file__).parents[1] / "tests/fixtures/snn_monitor.tsv").open("w") as f:
    for key, value in values.items():
        print(key, ",".join(format(n, ".17g") for n in value.detach().reshape(-1).tolist()), sep="\t", file=f)
