"""subgroups.py SCRATCH RUNS OUT : sensitivity at one false positive per scan by nodule and scan features (descriptive, no tests). The threshold is set once on all scans."""

import sys, json, glob, numpy as np, pandas as pd

S, RUNS, OUT, DF = sys.argv[1:5]
MAIN = json.load(open(DF))["main"]
sys.path.insert(0, S + "/work")
from froc import Scorer
from stats import patient_weights

sc = Scorer(S + "/data")
N = len(sc.label)
ALL = np.arange(sc.n_scans_all)
W = patient_weights(sc, ALL, 2000, 20261225)
A = pd.read_parquet(S + "/data/nodules.parquet")
P = pd.read_parquet(S + "/data/positives.parquet")
Lg = (
    pd.DataFrame([json.loads(l) for f in glob.glob(S + "/data/log_*.jsonl") for l in open(f)])
    .set_index("scan")
    .sort_index()
)
assert len(Lg) == 888
ns = sc.nod_scan_all
r = (
    P.drop_duplicates("nodule")
    .set_index("nodule")
    .ratings.apply(lambda q: np.median(np.array([list(map(float, x)) for x in q]), 0) if len(q) else np.full(9, np.nan))
)
tex = r.apply(lambda v: v[7]).reindex(range(len(A))).to_numpy()
sub = (
    r.apply(lambda v: v[0]).reindex(range(len(A))).to_numpy()
)  # reader ratings: 0 subtlety, 7 texture; NaN = nodule without a candidate
d = A.diameter_mm.to_numpy()
ven = Lg.manufacturer.to_numpy()[ns]
th = pd.to_numeric(Lg.slice_thickness).to_numpy()[ns]
G = {
    "Diameter": {"under 6 mm": d < 6, "6 to 8 mm": (d >= 6) & (d < 8), "8 mm or more": d >= 8},
    "Texture": {"solid (4–5)": tex >= 4, "part-solid (2.5–3.5)": (tex > 2) & (tex < 4), "non-solid (1–2)": tex <= 2},
    "Subtlety": {"obvious (4–5)": sub >= 4, "moderate (3–3.5)": (sub >= 3) & (sub < 4), "subtle (1–2.5)": sub < 3},
    "Slice thickness": {"up to 1.25 mm": th <= 1.25, "over 1.25 mm": th > 1.25},
    "Scanner": {
        "GE": ven == "GE MEDICAL SYSTEMS",
        "Siemens": ven == "SIEMENS",
        "Philips or Toshiba": np.isin(ven, ["Philips", "TOSHIBA"]),
    },
}


def oof(names, tag):
    p = np.full(N, np.nan, np.float32)
    for n in names:
        z = np.load(f"{RUNS}/{n}.npz")
        p[z["idx"]] = z[tag]
    assert np.isfinite(p).all()
    return p


F = range(5)
C = {
    "full": oof([f"full_lite_x1_f{f}" for f in F], "full"),
    "supervised": oof([f"ssl{MAIN}_d0_f{f}" for f in F], "supervised"),
    "pl_prevalence": oof([f"ssl{MAIN}_d0_f{f}" for f in F], "pl_prevalence"),
}
out = []
found = {}
for k, p in C.items():
    t = np.sort(p[sc.is_fp])[-888]
    best = sc.nodule_scores(p)
    found[k] = np.where(np.isfinite(best), best >= t, False)
for g, D in G.items():
    for lab, m in D.items():
        row = dict(
            feature=g,
            group=lab,
            n=int(m.sum()),
            with_candidate=int((m & np.isfinite(sc.nodule_scores(C["full"]))).sum()),
        )
        for k, h in found.items():
            w = W[:, ns[m]]
            b = (w * h[m]).sum(1) / np.maximum(w.sum(1), 1)
            row.update({k: h[m].mean(), k + "_lo": np.percentile(b, 2.5), k + "_hi": np.percentile(b, 97.5)})
        out.append(row)
t = pd.DataFrame(out)
t.to_csv(OUT + "/subgroups.csv", index=False)
print(t.round(3).to_string(index=False))
print("overall sensitivity at 1 FP/scan:", {k: round(float(h.mean()), 3) for k, h in found.items()})
