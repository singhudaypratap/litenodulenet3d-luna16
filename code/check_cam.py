"""check_cam.py SCRATCH WEIGHTS KEY FOLD OUT [N] : two facts behind the Grad-CAM result. (1) For global average pooling + one linear layer, the un-rectified Grad-CAM cells add up to the output margin exactly.
(2) Which cells of the last layer carry the evidence: contribution of the cell nearest the nodule against all other cells. Centred cubes, one candidate per nodule.
"""

import sys, json, numpy as np, pandas as pd, torch

S, WF, KEY, fold, OUT = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
LIM = int(sys.argv[6]) if len(sys.argv) > 6 else None
sys.path.insert(0, S + "/work")
import train_lib as tl
from nets import build

cfg = json.load(open(S + "/work/config.json"))
D = tl.Data(S + "/data")
P = pd.read_parquet(S + "/data/positives.parquet")
NP = len(P)
P = (
    P[D.fold[P.scan.to_numpy()] == fold]
    .sort_values(["cand_offset_mm", "pos_index"])
    .drop_duplicates("nodule")
    .sort_values("nodule")
    .iloc[:LIM]
)
X = np.memmap(S + "/data/pos48.u8", np.uint8, "r", shape=(NP, 48, 48, 48))
M = np.memmap(S + "/data/mask48.u8", np.uint8, "r", shape=(NP, 48, 48, 48))
m = build("lite_x1", 0)
m.load_state_dict(torch.load(WF)[KEY])
m.eval()
lin = [q for q in m.modules() if isinstance(q, torch.nn.Linear)]
assert len(lin) == 1
w = (lin[0].weight[1] - lin[0].weight[0]).detach()
b = (lin[0].bias[1] - lin[0].bias[0]).item()
err, near, rest, frac = [], [], [], []
for q in P.itertuples():
    c = (slice(8, 40),) * 3
    x = tl.to_tensor(np.asarray(X[q.pos_index][c])[None].copy(), cfg)
    k = {}
    h = m.blocks[-1].register_forward_hook(lambda _, i, o: k.__setitem__("a", o))
    with torch.no_grad():
        z = m(x)
    h.remove()
    C = (k["a"][0] * w[:, None, None, None]).sum(0).numpy() / 64
    err.append(abs(C.sum() + b - (z[0, 1] - z[0, 0]).item()))
    o = np.argwhere(np.asarray(M[q.pos_index][c]) >= 127.5).mean(0)
    i = tuple(np.clip(np.round(o / 8).astype(int), 0, 3))
    near.append(C[i])
    rest.append((C.sum() - C[i]) / 63)
    frac.append(C[i] > 0)
r = dict(
    nodules=len(P),
    largest_gap_between_sum_of_cells_and_output=float(max(err)),
    nearest_cell_mean=float(np.mean(near)),
    other_cells_mean=float(np.mean(rest)),
    nearest_cell_positive_share=float(np.mean(frac)),
)
json.dump(r, open(OUT, "w"), indent=1)
print(r)
