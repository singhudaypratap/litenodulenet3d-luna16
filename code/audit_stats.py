"""audit_stats.py SCRATCH AUDITDIR OUT : summary of the explanation audit with 95% intervals from a bootstrap over patients. Pointing score = mean hit; gain = median over nodules (the ratio is skewed by nodule size)."""

import sys, json, numpy as np, pandas as pd

S, AD, OUT = sys.argv[1:4]
B, SEED = 2000, 20261225
R = pd.concat([pd.read_parquet(f"{AD}/audit_f{f}.parquet") for f in range(5)])
L = pd.read_parquet(S + "/data/scans.parquet")
A = pd.read_parquet(S + "/data/nodules.parquet")
pid = pd.factorize(L.PatientID)[0][A.scan.to_numpy()]
skip = R[R.method == "skipped"].groupby("cond").nodule.nunique().to_dict()
R = R[R.method != "skipped"]
assert not R.duplicated(["nodule", "cond", "net", "method"]).any()
res = dict(
    settings=dict(bootstrap=B, seed=SEED),
    skipped=skip,
    n={c: int(R[R.cond == c].nodule.nunique()) for c in ("centred", "shifted")},
    rows=[],
    diffs=[],
)
T = {}
for c in ("centred", "shifted"):
    q = R[R.cond == c]
    H = q.pivot(index="nodule", columns=["net", "method"], values="hit")
    G = q.pivot(index="nodule", columns=["net", "method"], values="gain")
    E = q.pivot(index="nodule", columns=["net", "method"], values="empty")
    assert H.notna().all().all() and G.notna().all().all()
    p = pid[H.index.to_numpy()]
    u, inv = np.unique(p, return_inverse=True)
    rows_of = [np.where(inv == k)[0] for k in range(len(u))]
    rng = np.random.default_rng(SEED)
    h, g = H.to_numpy(float), G.to_numpy(float)
    bh, bg = np.empty((B, h.shape[1])), np.empty((B, h.shape[1]))
    for b in range(B):
        i = np.concatenate([rows_of[k] for k in rng.integers(0, len(u), len(u))])
        bh[b] = h[i].mean(0)
        bg[b] = np.median(g[i], 0)
    for j, (net, m) in enumerate(H.columns):
        res["rows"].append(
            dict(
                cond=c,
                net=net,
                method=m,
                pointing=h[:, j].mean(),
                pointing_lo=np.percentile(bh[:, j], 2.5),
                pointing_hi=np.percentile(bh[:, j], 97.5),
                gain=np.median(g[:, j]),
                gain_lo=np.percentile(bg[:, j], 2.5),
                gain_hi=np.percentile(bg[:, j], 97.5),
                empty=float(E.to_numpy(float)[:, j].mean()),
            )
        )
    ix = {k: j for j, k in enumerate(H.columns)}
    for m in ("gradcam", "gradcam_usual", "shap", "ig", "occlusion"):
        for name, a, b2 in (
            ("vs centre blob", ("full", m), ("full", "centre_gaussian")),
            ("vs raw intensity", ("full", m), ("full", "intensity")),
            ("vs random network", ("full", m), ("random", m)),
            ("few labels vs all labels", ("few", m), ("full", m)),
        ):
            d = bh[:, ix[a]] - bh[:, ix[b2]]
            res["diffs"].append(
                dict(
                    cond=c,
                    method=m,
                    comparison=name,
                    pointing_diff=h[:, ix[a]].mean() - h[:, ix[b2]].mean(),
                    lo=np.percentile(d, 2.5),
                    hi=np.percentile(d, 97.5),
                )
            )
# robustness: a cube with a shifted nodule is unlike the training cubes, so also score only the nodules the network still recognises (probability of 0.5 or more in that cube)
rec = R[(R.method == "gradcam")][["nodule", "cond", "net", "p"]]
res["recognised"] = [
    dict(cond=c, net=n, share=float((g.p >= 0.5).mean()), median_p=float(g.p.median()))
    for (c, n), g in rec.groupby(["cond", "net"])
]
ok = rec[rec.p >= 0.5].set_index(["nodule", "cond", "net"]).index
q = R[R.net == "full"]
q = q[q.set_index(["nodule", "cond", "net"]).index.isin(ok)]
res["pointing_recognised"] = [
    dict(cond=c, method=m, n=len(g), pointing=float(g.hit.mean())) for (c, m), g in q.groupby(["cond", "method"])
]
json.dump(res, open(OUT + "/audit.json", "w"), indent=1, default=float)
t = pd.DataFrame(res["rows"])
print("nodules:", res["n"], "skipped:", skip)
print(
    t[["cond", "net", "method", "pointing", "pointing_lo", "pointing_hi", "gain", "gain_lo", "gain_hi", "empty"]]
    .round(3)
    .to_string(index=False)
)

print("recognised:", [(q["cond"], q["net"], round(q["share"], 2)) for q in res["recognised"]])
print(
    "pointing among recognised:",
    [(q["cond"], q["method"], round(q["pointing"], 2)) for q in res["pointing_recognised"] if q["cond"] == "shifted"],
)
