"""test_network.py SCRATCH WEIGHTS : gradient of the loss for every parameter on real CT cubes, for a new and for a trained network: PyTorch float32 and the training kernels, both against PyTorch in double precision."""

import os, sys, json, copy, numpy as np, torch

S, W = sys.argv[1:3]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import train_lib as tl, nets, train_kernels.kernel as K

D = tl.Data(S + "/data")
cfg = json.load(open(S + "/work/config.json"))
y = D.y
pos, neg = np.where(y == 1)[0], np.where((y == 0) & ~D.excluded)[0]


def grads(m, x, t, kernels):
    keep = nets.bn_relu, nets.dw_conv, nets.first_usable
    if not kernels:
        nets.bn_relu, nets.dw_conv, nets.first_usable = (
            (lambda b, x: torch.relu(b(x))),
            (lambda c, x: c(x)),
            (lambda *a: False),
        )
    m = copy.deepcopy(m).train()
    loss = torch.nn.functional.cross_entropy(m(x), t)
    loss.backward()
    nets.bn_relu, nets.dw_conv, nets.first_usable = keep
    return (
        loss.item(),
        torch.cat([p.grad.flatten().double() for p in m.parameters()]),
        torch.cat([b.flatten().double() for b in m.buffers()]),
    )


worst = 0
for name in ("new network", "trained network"):
    m = nets.build("lite_x1", 0)
    if name[0] == "t":
        m.load_state_dict(next(iter(torch.load(W).values())))
    for s in range(3):
        rng = np.random.default_rng(s)
        x = tl.load(D, np.r_[rng.choice(pos, 16), rng.choice(neg, 48)], rng, cfg, "weak")
        t = torch.tensor([1] * 16 + [0] * 48)
        ref = grads(copy.deepcopy(m).double(), x.double(), t, False)
        a, b = grads(m, x, t, False), grads(m, x, t, True)
        e = [[float((q[i] - ref[i]).norm() / ref[i].norm()) for i in (1, 2)] for q in (a, b)]
        print(
            f"{name}, batch {s}: loss {ref[0]:.6f} | relative error of all gradients: PyTorch {e[0][0]:.1e}, kernels {e[1][0]:.1e} | of the running statistics: PyTorch {e[0][1]:.1e}, kernels {e[1][1]:.1e}"
        )
        worst = max(worst, e[1][0] / max(e[0][0], 1e-6))
print("PASS" if worst < 2 else "FAIL", f"(largest ratio of gradient errors, kernels / PyTorch: {worst:.2f})")
sys.exit(worst >= 2)
