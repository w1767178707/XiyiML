"""Regenerate Vulkan F32/F64 loss tests with a CUDA PyTorch oracle."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--f64", action="store_true")
args = parser.parse_args()
dtype = torch.float64 if args.f64 else torch.float32
torch.set_default_dtype(dtype)
digits = 17 if args.f64 else 9
if not torch.cuda.is_available():
    raise RuntimeError("These fixtures require CUDA")
torch.backends.cuda.matmul.allow_tf32 = False
rows = [f"# PyTorch {torch.__version__} CUDA F{64 if args.f64 else 32}, loss and unit-seed VJP"]
cases = 0


def save(key, x):
    assert x.device.type == "cuda" and x.dtype == dtype
    dims = ",".join(map(str, x.shape))
    values = ",".join(f"{v:.{digits}g}" for v in x.detach().flatten().tolist())
    rows.append(f"{key}\t{dims}\t{values}")
    return x


def data(key, numbers):
    return save(key, torch.tensor(numbers, device="cuda", dtype=dtype))


def indices(numbers):
    return torch.tensor(numbers, device="cuda", dtype=torch.long)


def case(key, value, *inputs):
    global cases
    save(key, value)
    for i, grad in enumerate(torch.autograd.grad(value.sum(), inputs)):
        save(f"{key}.{i}", grad)
    cases += 1


x = data("x", [[-1.0, 0.25, 1.0], [2.0, -2.5, 0.0]]).requires_grad_()
y = data("y", [[0.0, 0.25, 1.0], [0.3, 0.4, 1.0]])
sign = data("sign", [[1, -1, -1], [-1, 1, 1]])
w = data("w", [1.4, 0.7, 2.5])
pos = data("pos", [[1.8], [0.6]])
prob = data("prob", [[0, 0.1, 0.7], [1, 0.75, 0.1]]).requires_grad_()
var = data("var", [0.0, 1.4]).requires_grad_()
case("mse", F.mse_loss(x, y), x)
huge = data("huge", [[2e38, 2e38, 2e38, 2e38]]).requires_grad_()
case("mse_overflow", F.mse_loss(huge, torch.zeros_like(huge)), huge)
case("mae", F.l1_loss(x, y, reduction="none"), x)
case("smooth", F.smooth_l1_loss(x, y, beta=0.6, reduction="sum"), x)
case("huber", F.huber_loss(x, y, delta=0.8), x)
case("bce", F.binary_cross_entropy(prob, y, weight=w, reduction="none"), prob)
case("logits", F.binary_cross_entropy_with_logits(x, y, weight=w, pos_weight=pos), x)
case("multi_soft", F.multilabel_soft_margin_loss(x, y, weight=w, reduction="none"), x)
case("kl", F.kl_div(x, y, reduction="batchmean"), x)
case("kl_log", F.kl_div(x, y, log_target=True, reduction="sum"), x)
case("poisson", F.poisson_nll_loss(x, y), x)
case("poisson_full", F.poisson_nll_loss(prob, sign + 2, log_input=False, full=True, eps=0.2), prob)
case("gaussian", F.gaussian_nll_loss(x, y, var, full=True, eps=0.25), x, var)
case("soft_margin", F.soft_margin_loss(x, sign), x)
case("hinge", F.hinge_embedding_loss(x, sign, margin=1), x)
case("ranking", F.margin_ranking_loss(x, prob, sign, margin=0.4), x, prob)

z = save("z", x.detach().repeat(2, 1).reshape(2, 3, 2)).requires_grad_()
identity = torch.eye(2, device="cuda", requires_grad=True)
case("spatial_ce", F.cross_entropy(F.linear(z, identity), indices([[2, 1], [1, 0]])), identity)
hard = indices([[2, -100], [1, 0]])
soft = save("soft", z.detach().softmax(1))
case("ce", F.cross_entropy(z, hard, weight=w, label_smoothing=0.17), z)
case("ce_none", F.cross_entropy(z, hard, reduction="none"), z)
case("soft_ce", F.cross_entropy(z, soft, weight=w, label_smoothing=0.23), z)
case("nll", F.nll_loss(z, hard, weight=w), z)
classes = indices([2, 0])
case("ignored", F.cross_entropy(x, indices([-100, -100])), x)
zero_w = data("zero_w", [1, 0, 0.5])
case("ce_zero", F.cross_entropy(x, indices([1, -100]), weight=zero_w), x)
case("nll_zero", F.nll_loss(x, indices([1, -100]), weight=zero_w), x)
vector = data("vector", [100.0, 20.0, -50.0]).requires_grad_()
case("unbatched", F.cross_entropy(vector, indices(1), reduction="none"), vector)
case("multi", F.multi_margin_loss(x, classes, p=2, weight=w, margin=1.5), x)
case("multi_label", F.multilabel_margin_loss(x, indices([[2, 1, -1], [0, -1, -1]])), x)
proj = data("proj", [[0, 1, 0], [1, 0, -1], [0.25, 0.5, -1]]).requires_grad_()
bias = data("bias", [0.2, 0.1, 1.5]).requires_grad_()
case("linear", F.linear_cross_entropy(x, proj, classes, linear_bias=bias), x, proj, bias)
spatial_weight = save("spatial_weight", proj.detach()[:, None].repeat(1, 2, 1)
                      .contiguous()).requires_grad_()
case("linear_soft", F.linear_cross_entropy(x, spatial_weight, soft,
     label_smoothing=0.17, weight=w), x, spatial_weight)

cos_labels = data("cos_labels", [1, -1])
case("cosine", F.cosine_embedding_loss(x, prob, cos_labels, margin=-0.4), x, prob)
negative = data("negative", [[-1, 0.6, 1.25], [0.9, 0.6, 0.5]]).requires_grad_()
triple = x, prob, negative
case("triplet", F.triplet_margin_loss(*triple, p=1.5, swap=True), *triple)
case("triplet_custom", F.triplet_margin_with_distance_loss(
    *triple, distance_function=lambda a, b: ((a - b) ** 2).sum(-1), swap=True, reduction="none"
), *triple)
tie = tuple(x.detach().clone().requires_grad_() for _ in range(3))
case("triplet_tie", F.triplet_margin_loss(*tie, swap=True), *tie)
edge = [data(f"e{i}", [a]).requires_grad_()
        for i, a in enumerate(([1., 0.], [0., 1.], [0., 0.]))]
case("cosine_edge", F.cosine_embedding_loss(*edge[:2], indices([-1])), *edge[:2])
case("ranking_edge", F.margin_ranking_loss(edge[0], edge[1],
     torch.ones_like(edge[0]), margin=1.), *edge[:2])
case("triplet_edge", F.triplet_margin_loss(edge[0], edge[2], edge[1],
     eps=0., p=1.), edge[0], edge[2], edge[1])

logp = save("logp", torch.arange(60, device="cuda", dtype=dtype)
            .reshape(5, 3, 4).sin().log_softmax(-1)).requires_grad_()
labels = indices([1, 1, 2, 3])
case("ctc", F.ctc_loss(logp, labels, [5, 4, 3], [2, 2, 0]), logp)
case("ctc_inf", F.ctc_loss(logp, labels, [2, 4, 3], [2, 2, 0], reduction="none"), logp)
case("ctc_zero", F.ctc_loss(logp, labels, [2, 4, 3], [2, 2, 0], zero_infinity=True), logp)

adaptive = torch.nn.AdaptiveLogSoftmaxWithLoss(
    4, 9, [3, 6], div_value=2., head_bias=True, device="cuda"
)
features = save("features", torch.arange(20, device="cuda").to(dtype).sin().reshape(5, 4)).requires_grad_()
with torch.no_grad():
    for i, param in enumerate(adaptive.parameters()):
        param.copy_((torch.arange(param.numel(), device="cuda") + i).to(dtype).cos().reshape_as(param))
        save(f"param{i}", param)
result = adaptive(features, indices([6, 0, 3, 8, 3]))
save("adaptive_target", result.output)
save("adaptive_full", adaptive.log_prob(features))
case("adaptive", result.loss, features, *adaptive.parameters())

# CUDA sliced GEMM oracle. Native grouped_mm has adapter-dependent kernel
# restrictions, including minimum compute capability and operand dtypes.
def grouped(key, left, right, ends):
    global cases
    a = save(key + "_a", torch.arange(torch.Size(left).numel(), device="cuda")
             .to(dtype).cos().reshape(left)).requires_grad_()
    b = save(key + "_b", torch.arange(torch.Size(right).numel(), device="cuda")
             .to(dtype).sin().reshape(right)).requires_grad_()
    if ends is None:
        out = a.bmm(b)
    else:
        chunks = []
        for g, (lo, hi) in enumerate(zip([0] + ends, ends)):
            if a.ndim == 3:
                chunks.append(a[g] @ b[:, lo:hi])
            elif b.ndim == 3:
                chunks.append(a[lo:hi] @ b[g])
            else:
                chunks.append(a[:, lo:hi] @ b[lo:hi])
        if a.ndim == 3:
            out = F.pad(torch.cat(chunks, 1), (0, b.shape[1] - ends[-1]))
        elif b.ndim == 3:
            out = F.pad(torch.cat(chunks, 0), (0, 0, 0, a.shape[0] - ends[-1]))
        else:
            out = torch.stack(chunks)
    dy = save(key + "_dy", torch.arange(out.numel(), device="cuda").to(dtype).cos().reshape_as(out))
    save(key, out)
    for i, grad in enumerate(torch.autograd.grad(out, (a, b), dy)):
        save(f"{key}.{i}", grad)
    cases += 1


grouped("rows", (6, 3), (3, 3, 2), [2, 2, 5])
grouped("cols", (3, 2, 3), (3, 6), [2, 2, 5])
grouped("inner", (2, 6), (7, 3), [2, 2, 5])
grouped("batch", (2, 2, 3), (2, 3, 2), None)

if args.f64:
    # A fixed double-precision matrix is used across all three optimizers.
    inputs = data("update_x", [[-0.5, 1.2], [0.8, -0.3], [0.6, 0.7]])
    labels = data("update_y", [[0.8, 0.2], [0.7, 0.3], [0., 1.]])
    initial = data("update_w", [[0.2, -0.25], [-0.1, 0.3]])
    for key, cls in [("sgd", torch.optim.SGD), ("adam", torch.optim.Adam), ("ams", torch.optim.AdamW)]:
        weights = initial.clone().requires_grad_()
        options = {"amsgrad": True, "weight_decay": 0.01} if key == "ams" else {}
        optimizer = cls([weights], lr=0.013, foreach=False, **options)
        for iteration in range(4):
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(F.linear(inputs, weights), labels)
            save(f"{key}_loss_{iteration}", loss)
            loss.backward()
            optimizer.step()
            save(f"{key}_w_{iteration}", weights)

dest = Path(__file__).resolve().parents[1] / "crates/xiyiml-gpu/tests/fixtures" / ("losses64.tsv" if args.f64 else "losses.tsv")
dest.parent.mkdir(exist_ok=True)
dest.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
print(torch.__version__, torch.cuda.get_device_name(), f"{cases} CUDA cases -> {dest}")
