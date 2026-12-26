"""ignore_types.py SCRATCH : for every candidate on the ignore list, which kind of finding it lies on, from the official list annotations_excluded.csv.
A finding with a measured diameter was outlined as a nodule of 3 mm or more by one or two radiologists; -1 means a nodule under 3 mm or a marked non-nodule. Writes data/ignored_kind.npy (0 not ignored, 1 outlined by one or two radiologists, 2 other).
"""

import sys, numpy as np, pandas as pd

S = sys.argv[1]
C = pd.read_parquet(S + "/data/candidates.parquet")
L = pd.read_csv(S + "/lists/luna_series.csv").sort_values("SeriesInstanceUID").reset_index(drop=True)
E = pd.read_csv(S + "/lists/annotations_excluded.csv")
E["scan"] = E.seriesuid.map(dict(zip(L.SeriesInstanceUID, L.index)))
assert E.scan.notna().all()
kind = np.zeros(len(C), np.int8)
xc = C[["coordX", "coordY", "coordZ"]].to_numpy(float)
ex = C.excluded.to_numpy()
G = {k: v for k, v in E.groupby("scan")}
for s, i in C[ex].groupby("scan").indices.items():
    i = np.where(ex & (C.scan.to_numpy() == s))[0]
    e = G[s]
    xe = e[["coordX", "coordY", "coordZ"]].to_numpy(float)
    d = e.diameter_mm.to_numpy(float)
    r = np.where(d < 0, 10.0, d) / 2
    hit = np.linalg.norm(xc[i][:, None] - xe[None], axis=2) < r[None]
    assert hit.any(1).all()
    kind[i] = np.where((hit & (d > 0)[None]).any(1), 1, 2)
np.save(S + "/data/ignored_kind.npy", kind)
print(
    "ignored candidates:",
    int(ex.sum()),
    "| outlined as a nodule of 3 mm or more by one or two radiologists:",
    int((kind == 1).sum()),
    "| other:",
    int((kind == 2).sum()),
)
print("ignore-list findings:", len(E), "with a diameter:", int((E.diameter_mm > 0).sum()))
