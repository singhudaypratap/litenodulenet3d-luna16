"""Tests analyse.py on SYNTHETIC predictions with known answers. Nothing here is a result. Conditions: signal strength per method is set by hand, so the sign and the ties of every comparison are known in advance."""

import sys, json, numpy as np, pandas as pd, subprocess, os

S = sys.argv[1]
R = S + "/runs/SYNTHETIC_test_only"
sys.path.insert(0, S + "/work")
C = pd.read_parquet(S + "/data/candidates.parquet")
L = pd.read_parquet(S + "/data/scans.parquet")
y = C["class"].to_numpy()
fold = L.fold.to_numpy()[C.scan.to_numpy()]
SIG = dict(
    stage1=5.0,
    supervised=5.2,
    pl_balanced=4.4,
    pl_prevalence=5.7,
    pl_threshold=5.2,
    fixmatch=5.0,
    mean_teacher=5.1,
    oracle=6.5,
    full=7.0,
)


def write(name, f, tags, diag, seed, share):
    i = np.where(fold == f)[0]
    rng = np.random.default_rng(seed)
    base = rng.standard_normal(len(i))
    out = {}
    for t in tags:
        s = SIG[t.split("@")[0]]
        z = base if t in ("supervised", "pl_threshold") else 0.8 * base + 0.6 * rng.standard_normal(len(i))
        out[t] = (1 / (1 + np.exp(-(z + s * y[i] - 4)))).astype(
            np.float32
        )  # supervised and pl_threshold are made identical on purpose
    np.savez(f"{R}/{name}.npz", idx=i, **out)
    json.dump(
        dict(scores={t: dict(cpm=0.5 + 0.05 * SIG[t.split("@")[0]] + 0.001 * f) for t in tags}, diag=diag, n_params=1),
        open(f"{R}/{name}.json", "w"),
    )


lab = dict(scans=71, pool=397000, expected_positives=1000.0, true_positives=980)
q = lambda m: dict(n_pos=1000, true=800, ignored_findings=20, false=180, n_neg=1000, missed_nodules_in_neg=1)
M = ["stage1", "supervised", "pl_balanced", "pl_prevalence", "pl_threshold", "fixmatch", "mean_teacher", "oracle"]
SIDE = ["stage1", "supervised", "pl_balanced", "pl_prevalence", "fixmatch", "oracle"]
ABL = [
    "pl_balanced@balanced_multiple=0.5",
    "pl_prevalence@q=1.0",
    "pl_balanced@balanced_multiple=2",
    "pl_balanced@balanced_multiple=4",
]
D = lambda T: dict(labels=lab, **{t: q(t) for t in T if t.startswith("pl_")})
for f in range(5):
    for d in (0, 1):
        write(f"ssl10_d{d}_f{f}", f, M, D(M), 100 * d + f, 0.1)
    for a in ("lite_x1", "standard_x1", "lite_x2"):
        write(f"full_{a}_f{f}", f, ["full"], {}, 300 + f, 1)
    write(f"abl10_d0_f{f}", f, ABL, D(ABL), 400 + f, 0.1)
    write(f"ssl5_d0_f{f}", f, SIDE, D(SIDE), 500 + f, 0.05)
    write(f"ssl20_d0_f{f}", f, SIDE, D(SIDE), 600 + f, 0.2)
json.dump(dict(main=10, main_draws=[0, 1], side={"5": [0], "20": [0]}), open(R + "/design.json", "w"))
subprocess.run([sys.executable, S + "/work/analyse.py", S, R, R, R + "/design.json"], check=True)
r = json.load(open(R + "/results.json"))
v = r["10"]["vs_ref"]
assert v["pl_threshold"]["est"] == 0 and v["pl_threshold"]["p"] == 1.0, v["pl_threshold"]
assert v["pl_balanced"]["hi"] < 0 and v["pl_prevalence"]["lo"] > 0 and v["oracle"]["lo"] > 0
assert v["pl_balanced"]["wins"] == 0 and v["pl_prevalence"]["wins"] == 10
m = r["10"]["methods"]
assert abs((m["pl_prevalence"]["cpm"] - m["supervised"]["cpm"]) - v["pl_prevalence"]["est"]) < 1e-12
z = r["pseudo"]["10"]["pl_balanced"]
assert abs(z["precision"] - 0.8) < 1e-12 and abs(z["ignored"] - 0.02) < 1e-12 and abs(z["false"] - 0.18) < 1e-12
from froc import Scorer

ceil = np.isfinite(Scorer(S + "/data").nodule_scores(np.zeros(len(y), np.float32))).mean()
print("ceiling of this candidate list:", round(float(ceil), 4))
assert all(x["cpm"] <= ceil + 1e-9 for x in m.values()) and m["oracle"]["cpm"] > ceil - 0.02
print("PASS: signs, ties, ceiling and diagnostics are as constructed")
