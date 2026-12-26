"""Integrity checks on the finished cube stores. Usage: check_data.py SCRATCH PART OF  -> per-cube statistics for one quarter of the candidates; PART=-1 -> final checks."""

import sys, json, glob, numpy as np, pandas as pd

S, part, of = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
D = S + "/data"
C = pd.read_parquet(D + "/candidates.parquet")
N = len(C)
X = np.memmap(D + "/cand36.u8", np.uint8, "r", shape=(N, 36, 36, 36))
if part >= 0:
    lo, hi = N * part // of, N * (part + 1) // of
    st = np.empty((hi - lo, 4), np.float32)
    for a in range(lo, hi, 2000):
        x = np.asarray(X[a : min(a + 2000, hi)]).reshape(-1, 36**3).astype(np.float32)
        c = np.asarray(X[a : min(a + 2000, hi), 16:20, 16:20, 16:20]).reshape(len(x), -1).mean(1)
        st[a - lo : a - lo + len(x)] = np.c_[x.mean(1), x.max(1), (x < 1).mean(1), c]
    np.save(f"{D}/stats_{part}.npy", st)
    sys.exit()
st = np.concatenate([np.load(f"{D}/stats_{k}.npy") for k in range(of)])
assert len(st) == N
y = C["class"].to_numpy()
log = [json.loads(l) for f in sorted(glob.glob(D + "/log_*.jsonl")) for l in open(f)]
scans = [r["scan"] for r in log]
assert len(scans) == len(set(scans)) == 888, (len(scans), len(set(scans)))
prob = sum(len(open(f).readlines()) for f in glob.glob(D + "/problems_*.jsonl"))
print("scans logged: 888 unique; problems:", prob)
print(
    "cubes entirely below -996 HU or with max 0:",
    int((st[:, 1] <= 1).sum()),
    "| cubes with >50% air outside the body (value 0):",
    int((st[:, 2] > 0.5).sum()),
)
print(
    "mean cube intensity, nodules vs others: %.1f vs %.1f; centre 4^3 block: %.1f vs %.1f"
    % (st[y == 1, 0].mean(), st[y == 0, 0].mean(), st[y == 1, 3].mean(), st[y == 0, 3].mean())
)
print(
    "scans with uneven slice spacing:",
    sum(r["z_uneven_mm"] > 0.02 for r in log),
    "| largest:",
    max(r["z_uneven_mm"] for r in log),
)
pos = [dict(q, scan=r["scan"]) for r in log for q in r["positives"]]
P = pd.DataFrame(pos)
print("positive records:", len(P), "unique cubes:", P.pos_index.nunique())
M = np.memmap(D + "/mask48.u8", np.uint8, "r", shape=(int(y.sum()), 48, 48, 48))
A = pd.read_parquet(D + "/nodules.parquet")
m = (np.asarray(M) >= 127.5).reshape(int(y.sum()), -1).sum(1)
i = P.pos_index.to_numpy()
d_mask = 2 * (3 * m[i] / (4 * np.pi)) ** (1 / 3)
d_ref = A.diameter_mm.to_numpy()[P.nodule.to_numpy()]
ok = m[i] > 0
print("positives with an empty consensus mask:", int((~ok).sum()))
r = d_mask[ok] - d_ref[ok]
print(
    "mask-equivalent vs LUNA16 diameter: Pearson r %.3f, median difference %.2f mm, median |difference| %.2f mm (n=%d)"
    % (np.corrcoef(d_mask[ok], d_ref[ok])[0, 1], np.median(r), np.median(np.abs(r)), ok.sum())
)
P["cand_offset_mm"] = [
    float(np.linalg.norm(np.argwhere(np.asarray(M[k]) >= 127.5).mean(0) - 23.5)) if m[k] else np.nan for k in i
]  # candidate (cube centre) to the centre of its mask, 1 voxel = 1 mm
for o, l in (
    (P.centroid_offset_mm, "centre of the outlines to the LUNA16 nodule centre"),
    (P.cand_offset_mm, "candidate to mask centre"),
):
    o = o.to_numpy(float)
    print(
        "%s: median %.2f mm, 95th percentile %.2f mm, max %.2f mm"
        % (l, np.nanmedian(o), np.nanpercentile(o, 95), np.nanmax(o))
    )
print("outlines per nodule candidate:", P.n_reader_masks.value_counts().sort_index().to_dict())
P.to_parquet(D + "/positives.parquet")
print("saved positives.parquet")
