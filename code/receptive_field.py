"""receptive_field.py SCRATCH OUT : how much of the input one cell of each block sees, and where it is centred, measured from the network by back-propagating from a single cell (all weights set to 1)."""

import sys, json, torch

S, OUT = sys.argv[1:3]
sys.path.insert(0, S + "/work")
from nets import build

m = build("lite_x1", 0).eval()
r = {}
for q in m.modules():
    if isinstance(q, torch.nn.Conv3d):
        torch.nn.init.constant_(q.weight, 1.0)
    if isinstance(q, torch.nn.BatchNorm3d):
        q.running_mean.zero_()
        q.running_var.fill_(1.0)
for i, b in enumerate(m.blocks):
    x = torch.ones(1, 1, 96, 96, 96, requires_grad=True)
    k = {}
    h = b.register_forward_hook(lambda _, a, o: k.__setitem__("a", o))
    m(x)
    h.remove()
    n = k["a"].shape[-1]
    c = n // 2
    g = torch.autograd.grad(k["a"][0, :, c, c, c].sum(), x)[0][0, 0]
    w = (g != 0).any(0).any(0).nonzero().flatten()
    r[f"block{i+1}"] = dict(
        cells_per_side_for_32=32 * n // 96,
        sees_voxels=int(w[-1] - w[0] + 1),
        centre_voxel=float((w[0] + w[-1]) / 2),
        stride=96 // n,
        cell=c,
    )
    assert r[f"block{i+1}"]["centre_voxel"] == c * (96 // n)
json.dump(r, open(OUT + "/receptive_field.json", "w"), indent=1)
print({k: (v["cells_per_side_for_32"], v["sees_voxels"]) for k, v in r.items()})
