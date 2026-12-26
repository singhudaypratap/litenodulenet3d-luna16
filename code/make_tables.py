"""Index tables: candidates (sorted by scan), reference nodules, official-rule hits, patient-level folds. Creates the empty arrays."""

import sys, json, glob, os, numpy as np, pandas as pd

S = sys.argv[1]
OUT = f"{S}/data"
os.makedirs(OUT, exist_ok=True)
FOLD_SEED = 20261225
C = pd.read_csv(f"{S}/lists/candidates_V2.csv")
A = pd.read_csv(f"{S}/lists/annotations.csv")
E = pd.read_csv(f"{S}/lists/annotations_excluded.csv")
L = pd.read_csv(f"{S}/lists/luna_series.csv")
L = L.sort_values("SeriesInstanceUID").reset_index(drop=True)
L["scan"] = L.index
s2i = dict(zip(L.SeriesInstanceUID, L.scan))
for d in (C, A, E):
    d["scan"] = d.seriesuid.map(s2i)
    assert d.scan.notna().all()
    d["scan"] = d.scan.astype(int)
C = C.sort_values("scan", kind="stable").reset_index(drop=True)
A = A.sort_values("scan", kind="stable").reset_index(drop=True)
X = lambda d: d[["coordX", "coordY", "coordZ"]].to_numpy(float)
hits, excl, near = [], np.zeros(len(C), bool), np.full(len(C), -1)
gC, gA, gE = (d.groupby("scan").indices for d in (C, A, E))
xC, xA, xE = X(C), X(A), X(E)
rA = A.diameter_mm.to_numpy() / 2
dE = E.diameter_mm.to_numpy()
rE = np.where(dE < 0, 10.0, dE) / 2  # official script: unknown diameter -> 10 mm
for s, ci in gC.items():
    if s in gA:
        a = gA[s]
        d = np.linalg.norm(xC[ci][:, None] - xA[a][None], axis=2)
        h = d < rA[a]
        i, j = np.where(h)
        hits += list(zip(a[j].tolist(), ci[i].tolist()))
        near[ci] = np.where(h.any(1), a[np.where(h, d, np.inf).argmin(1)], -1)
    if s in gE:
        excl[ci] = (np.linalg.norm(xC[ci][:, None] - xE[gE[s]][None], axis=2) < rE[gE[s]]).any(1)
C["hit"] = near
C["excluded"] = excl & (near < 0)
pos = C["class"] == 1
print(
    "class-1 candidates:",
    int(pos.sum()),
    "| inside a reference nodule by the official rule:",
    int((near[pos] >= 0).sum()),
    "| class-0 inside a nodule:",
    int(((near >= 0) & ~pos).sum()),
    "| ignored (excluded findings):",
    int(C.excluded.sum()),
)
print(
    "reference nodules:",
    len(A),
    "| with at least one candidate:",
    len({h[0] for h in hits}),
    f"= sensitivity ceiling {len({h[0] for h in hits})/len(A):.3f}",
)
C["nodule"] = near
for i in np.where(pos & (near < 0))[0]:
    a = gA[C.scan[i]]
    C.loc[i, "nodule"] = int(a[np.linalg.norm(xA[a] - xC[i], axis=1).argmin()])
C["pos_index"] = -1
C.loc[pos, "pos_index"] = np.arange(int(pos.sum()))
# official ten subsets (published for the 601 scans with nodules); the 287 nodule-free scans are assigned at random with a fixed seed, balancing subset sizes. Two scans of one patient stay together.
st2i = dict(zip(L.PatientID + "/" + L.StudyInstanceUID, L.scan))
sub = np.full(len(L), -1)
for k in range(10):
    for v in json.load(open(f"{S}/lists/folds/LUNA16_datasplit/mhd_original/dataset_fold{k}.json"))["validation"]:
        sub[s2i[os.path.basename(v["image"]).replace(".mhd", "")]] = k
print("scans with a published subset:", int((sub >= 0).sum()), np.bincount(sub[sub >= 0]).tolist())
pid = L.PatientID.to_numpy()
for q in L.PatientID[
    L.PatientID.duplicated()
].unique():  # the official split is by scan; keep every patient on one side
    i = np.where(pid == q)[0]
    print(
        "patient with several scans:",
        q,
        "scans",
        i.tolist(),
        "official subsets",
        sub[i].tolist(),
        "-> all moved to subset",
        sub[i[0]],
    )
    assert sub[i[0]] >= 0
    sub[i] = sub[i[0]]
rng = np.random.default_rng(FOLD_SEED)
known = {p: sub[i] for i, p in enumerate(pid) if sub[i] >= 0}
target = int(np.ceil(len(L) / 10))
for i in rng.permutation(np.where(sub < 0)[0]):
    if pid[i] in known:
        sub[i] = known[pid[i]]
        continue
    n = np.bincount(sub[sub >= 0], minlength=10)
    sub[i] = known[pid[i]] = int(rng.choice(np.where(n == n.min())[0]))
L["subset"] = sub
L["fold"] = sub // 2
assert L.groupby("PatientID").fold.nunique().max() == 1
L["uuid"] = L.series_aws_url.str.split("/").str[3]
L["n_files"] = L.instanceCount
L["uid"] = L.SeriesInstanceUID
vc = C.groupby("scan").size()
L["count"] = L.scan.map(vc)
L["first"] = L["count"].cumsum() - L["count"]
o = np.argsort(-L.series_size_MB.to_numpy())
sh = np.empty(len(L), int)
sh[o] = np.arange(len(L)) % 4
L["shard"] = sh
print(
    "per fold: scans",
    L.groupby("fold").size().tolist(),
    "nodules",
    A.scan.map(L.fold).value_counts().sort_index().tolist(),
    "class-1",
    C[pos].scan.map(L.fold).value_counts().sort_index().tolist(),
    "candidates",
    C.scan.map(L.fold).value_counts().sort_index().tolist(),
)
C.drop(columns=["seriesuid"]).to_parquet(f"{OUT}/candidates.parquet")
A.to_parquet(f"{OUT}/nodules.parquet")
L.to_parquet(f"{OUT}/scans.parquet")
np.save(f"{OUT}/hits.npy", np.array(hits))
for f, n, e in (("cand36.u8", len(C), 36), ("pos48.u8", int(pos.sum()), 48), ("mask48.u8", int(pos.sum()), 48)):
    with open(f"{OUT}/{f}", "wb") as h:
        h.truncate(n * e**3)
