"""label_draws.py SCRATCH OUT SHARE... : what each random draw of labelled scans contains (same seeds and code path as run_task.py)."""

import sys, json, zlib, numpy as np, pandas as pd

S, OUT = sys.argv[1:3]
SH = [float(x) / 100 for x in sys.argv[3:]]
C = pd.read_parquet(S + "/data/candidates.parquet")
L = pd.read_parquet(S + "/data/scans.parquet")
A = pd.read_parquet(S + "/data/nodules.parquet")
fold = L.fold.to_numpy()
scan = C.scan.to_numpy()
y = C["class"].to_numpy()
seed = lambda *a: int(zlib.crc32(json.dumps([20261225, *a]).encode()))
npos = np.bincount(scan, weights=y, minlength=888)
nc = np.bincount(scan, minlength=888)
nn = np.bincount(A.scan.to_numpy(), minlength=888)
rows = []
for f in range(5):
    tr = np.arange(888)[fold != f]
    for d in (0, 1):
        perm = np.random.default_rng(seed("draw", [f], d)).permutation(tr)
        for s in SH:
            n = round(s * len(tr))
            lab, un = perm[:n], perm[n:]
            e = npos[lab].sum() / nc[lab].sum() * nc[un].sum()
            rows.append(
                dict(
                    share=100 * s,
                    fold=f,
                    draw=d,
                    scans=n,
                    nodules=int(nn[lab].sum()),
                    positives=int(npos[lab].sum()),
                    candidates=int(nc[lab].sum()),
                    pool=int(nc[un].sum()),
                    expected=e,
                    true=int(npos[un].sum()),
                    ratio=e / npos[un].sum(),
                )
            )
T = pd.DataFrame(rows)
T.to_csv(OUT, index=False)
print(
    T.groupby("share")[["scans", "nodules", "positives", "candidates", "pool", "expected", "true", "ratio"]]
    .agg(["min", "mean", "max"])
    .round(2)
    .T.to_string()
)
