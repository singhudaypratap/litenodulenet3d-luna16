"""pool_scores.py SCRATCH CONFIG RUNDIR NAME : adds the unlabelled-pool scores to a finished pilot run that was trained without a pseudo-label method, so stage-2 pilots can reuse its stage-1 weights."""

import sys, json, numpy as np, torch

S, CF, R, name = sys.argv[1:5]
sys.path.insert(0, S + "/work")
import train_lib as tl
from nets import build

r = json.load(open(f"{R}/{name}.json"))
cfg = json.load(open(CF))
D = tl.Data(S + "/data")
t = r["task"]
tr = np.where(np.isin(D.fold, t["train"]))[0]
lab = np.array(r["diag"]["labels"]["labelled"])
unl = np.sort(np.setdiff1d(tr, lab))
pool = D.cands(unl)
assert len(pool) == r["diag"]["labels"]["pool"]
m = build("lite_x1", 0)
m.load_state_dict(torch.load(f"{R}/{name}.pt")["stage1"])
p = tl.predict(m.eval(), D, pool, cfg)
np.savez(f"{R}/{name}_pool.npz", pool=pool, p=p)
n = r["diag"]["labels"]["expected_positives"]
o = np.argsort(-p)
y = D.y[pool]
print(name, "pool", len(pool), "true nodules", int(y.sum()), "expected", round(n, 1))
[
    print(
        f"  top {k:.2g} x expected ({round(k*n)}): precision {y[o[:round(k*n)]].mean():.3f}, recall {y[o[:round(k*n)]].sum()/y.sum():.3f}"
    )
    for k in (0.25, 0.5, 1, 2, 3, 4)
]
print("  p>=0.9:", int((p >= 0.9).sum()), "precision %.3f" % y[p >= 0.9].mean())
