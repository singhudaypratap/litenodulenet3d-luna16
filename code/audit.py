"""audit.py SCRATCH RUNS OUT FOLD DESIGN [LIMIT] : explanation audit for the nodules of one fold, always with networks that did not train on that fold.
One candidate per nodule (the one closest to the mask centre). Each nodule is explained centred and shifted 6-8 voxels off centre. Empty maps score 0.
"""

import sys, json, zlib, numpy as np, pandas as pd, torch

S, RUNS, OUT, fold = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
MAIN = json.load(open(sys.argv[5]))["main"]
LIMIT = int(sys.argv[6]) if len(sys.argv) > 6 else None  # LIMIT: first nodules only, for tests
sys.path.insert(0, S + "/work")
import train_lib as tl, explain_lib as E
from nets import build

cfg = json.load(open(S + "/work/config.json"))
ac = dict(cfg, **json.load(open(S + "/work/config_audit.json")))
D = tl.Data(S + "/data")
P = pd.read_parquet(S + "/data/positives.parquet")
A = pd.read_parquet(S + "/data/nodules.parquet")
NP = len(P)
P = (
    P[D.fold[P.scan.to_numpy()] == fold]
    .sort_values(["cand_offset_mm", "pos_index"])
    .drop_duplicates("nodule")
    .sort_values("nodule")
)
X = np.memmap(S + "/data/pos48.u8", np.uint8, "r", shape=(NP, 48, 48, 48))
M = np.memmap(S + "/data/mask48.u8", np.uint8, "r", shape=(NP, 48, 48, 48))
net = {}
for name, f, key in (("full", f"full_lite_x1_f{fold}", "full"), ("few", f"ssl{MAIN}_d0_f{fold}.partA", "supervised")):
    m = build("lite_x1", 0)
    m.load_state_dict(torch.load(f"{RUNS}/{f}.pt")[key])
    net[name] = m.eval()
net["random"] = build("lite_x1", 1000 + fold).eval()
rng = np.random.default_rng(zlib.crc32(f"audit{fold}".encode()))
neg = np.where((D.y == 0) & ~D.excluded & (D.fold[D.scan] != fold))[0]
bg = tl.load(D, np.sort(rng.choice(neg, ac["shap_background"], replace=False)), None, cfg, None)
rows, keep = [], {}
for q in P.iloc[:LIMIT].itertuples():
    while True:
        d = rng.integers(-8, 9, 3)
        if 6 <= np.linalg.norm(d) <= 8:
            break
    full_mask = np.asarray(M[q.pos_index]) >= 127.5
    for cond, o in (("centred", np.array([8, 8, 8])), ("shifted", 8 + d)):
        c = tuple(slice(k, k + 32) for k in o)
        x = tl.to_tensor(np.asarray(X[q.pos_index][c])[None].copy(), cfg)
        mask = full_mask[c]
        kept = mask.sum() / full_mask.sum()
        if kept < 0.5:
            rows.append(dict(nodule=q.nodule, pos_index=q.pos_index, cond=cond, net="all", method="skipped", kept=kept))
            continue
        ctl = E.controls(x, ac)
        for name, m in net.items():
            with torch.no_grad():
                p = m(x).softmax(1)[0, 1].item()
            R = E.maps(m, x.clone(), bg, ac, int(q.nodule))
            R.update(ctl if name == "full" else {})
            for k, a in R.items():
                s = E.score(a, mask, ac)
                s = {u: (0.0 if np.isnan(v) else v) for u, v in s.items()}
                rows.append(
                    dict(
                        nodule=q.nodule,
                        pos_index=q.pos_index,
                        cond=cond,
                        net=name,
                        method=k,
                        p=p,
                        kept=kept,
                        mask_voxels=int(mask.sum()),
                        dx=int(d[0]),
                        dy=int(d[1]),
                        dz=int(d[2]),
                        **s,
                    )
                )
pd.DataFrame(rows).to_parquet(f"{OUT}/audit_f{fold}.parquet")
print("fold", fold, "nodules", len(P.iloc[:LIMIT]), "rows", len(rows))
