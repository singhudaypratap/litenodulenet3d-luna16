"""analyse.py SCRATCH RUNDIR OUTDIR DESIGN : DESIGN names the main label share, its draws and the side shares. every number in the paper's Results section comes from this script. It stops if any run of a set is missing."""

import sys, os, json, numpy as np, pandas as pd

S, R, OUT, DF = sys.argv[1:5]
sys.path.insert(0, S + "/work")
from froc import Scorer, RATES
from stats import *
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score

B, BOOT_SEED = 2000, 20261225
PRIMARY = ["pl_balanced", "pl_threshold", "pl_prevalence", "mean_teacher", "fixmatch"]
REF = "supervised"
sc = Scorer(S + "/data")
ALL = np.arange(sc.n_scans_all)
W = patient_weights(sc, ALL, B, BOOT_SEED)
N = len(sc.label)
J = lambda n: json.load(open(f"{R}/{n}.json"))
valid = sc.valid


def oof(names, tag):
    """Out-of-fold scores: each candidate is scored once, by the network of its own test fold."""
    p = np.full(N, np.nan, np.float32)
    seen = np.zeros(N, int)
    for n in names:
        z = np.load(f"{R}/{n}.npz")
        p[z["idx"]] = z[tag]
        seen[z["idx"]] += 1
    assert (seen == 1).all(), "a candidate is missing or scored twice"
    assert np.isfinite(p).all()
    return p


class Set:
    """One condition: one or more draws, each a full set of out-of-fold scores. Scores are averaged over draws."""

    def __init__(s, names_by_draw, tag):
        s.P = [oof(n, tag) for n in names_by_draw]
        s.F = [Fast(sc, p, ALL) for p in s.P]
        s.sens = np.mean([f.sens() for f in s.F], 0)
        s.cpm = s.sens.mean()
        s.boot = np.mean([[f.cpm(w) for w in W] for f in s.F], 0)
        s.auc = np.mean([roc_auc_score(sc.label[valid], p[valid]) for p in s.P])
        s.ap = np.mean([average_precision_score(sc.label[valid], p[valid]) for p in s.P])
        s.runs = [[J(n)["scores"][tag]["cpm"] for n in d] for d in names_by_draw]

    def row(s):
        lo, hi = np.percentile(s.boot, [2.5, 97.5])
        return dict(
            cpm=s.cpm, cpm_lo=lo, cpm_hi=hi, sens=s.sens.tolist(), auc=s.auc, ap=s.ap, fold_cpm=s.runs, draws=len(s.P)
        )


def compare(a, b):
    d = summary(a.cpm - b.cpm, a.boot - b.boot)
    r = np.ravel(a.runs) - np.ravel(b.runs)
    d.update(
        run_diffs=r.tolist(),
        wins=int((r > 0).sum()),
        n_runs=len(r),
        wilcoxon_p=float(wilcoxon(r).pvalue) if np.any(r != 0) else 1.0,
    )
    return d


DES = json.load(open(DF))
MAIN, MD, SIDE = DES["main"], DES["main_draws"], DES["side"]
F = range(5)
res = dict(main=str(MAIN), design=DES, settings=dict(bootstrap=B, seed=BOOT_SEED))
grab = lambda frac, draws: [[f"ssl{frac}_d{d}_f{f}" for f in F] for d in draws]
have = lambda n: all(os.path.exists(f"{R}/{x}.json") for d in n for x in d)


def block(frac, draws, extra=None):
    n = grab(frac, draws)
    assert have(n), f"runs missing for {frac}%"
    tags = [t for t in J(n[0][0])["scores"]]
    K = {t: Set(n, t) for t in tags}
    if extra:
        K.update({t: Set(extra, t) for t in J(extra[0][0])["scores"]})
    o = dict(
        methods={t: k.row() for t, k in K.items()},
        vs_ref={t: compare(k, K[REF]) for t, k in K.items() if t != REF},
        vs_ref_draw0={},
    )
    return o, K


o10, K10 = block(MAIN, MD)
ph = holm([o10["vs_ref"][m]["p"] for m in PRIMARY])
[o10["vs_ref"][m].__setitem__("p_holm", float(q)) for m, q in zip(PRIMARY, ph)]
o10["prevalence_vs_balanced"] = compare(K10["pl_prevalence"], K10["pl_balanced"])
res[str(MAIN)] = o10
res["full"] = {}
KF = {}
for a in ("lite_x1", "standard_x1", "lite_x2"):
    n = [[f"full_{a}_f{f}" for f in F]]
    if have(n):
        KF[a] = Set(n, "full")
        res["full"][a] = dict(KF[a].row(), n_params=J(n[0][0])["n_params"])
assert "lite_x1" in KF
res["full_vs"] = {f"{a}_minus_lite_x1": compare(KF[a], KF["lite_x1"]) for a in KF if a != "lite_x1"}
res["full_minus_main"] = compare(KF["lite_x1"], Set(grab(MAIN, [0]), REF))
for fr, dr in SIDE.items():
    if have(grab(fr, dr)):
        res[fr] = block(fr, dr)[0]
n = [[f"abl{MAIN}_d0_f{f}" for f in F]]
if have(n):
    K0 = {t: Set(grab(MAIN, [0]), t) for t in (REF, "pl_balanced", "pl_prevalence", "oracle")}
    A = {t: Set(n, t) for t in J(n[0][0])["scores"]}
    res["ablation"] = {t: dict(k.row(), vs_ref=compare(k, K0[REF])) for t, k in {**K0, **A}.items()}


def diag(frac, draws, extra=()):
    rows = []
    for d in draws:
        for f in F:
            r = J(f"ssl{frac}_d{d}_f{f}")
            L = r["diag"]["labels"]
            D = {
                **{k: v for k, v in r["diag"].items() if k != "labels"},
                **(
                    {k: v for k, v in J(f"abl{MAIN}_d0_f{f}")["diag"].items() if k != "labels"}
                    if extra and d == 0
                    else {}
                ),
            }
            for m, q in D.items():
                rows.append(
                    dict(
                        frac=frac,
                        draw=d,
                        fold=f,
                        method=m,
                        scans=L["scans"],
                        pool=L["pool"],
                        pool_nodules=L["true_positives"],
                        expected=L["expected_positives"],
                        n_pos=q["n_pos"],
                        precision=q["true"] / q["n_pos"] if q["n_pos"] else np.nan,
                        ignored=q["ignored_findings"] / q["n_pos"] if q["n_pos"] else np.nan,
                        false=q["false"] / q["n_pos"] if q["n_pos"] else np.nan,
                        recall=q["true"] / L["true_positives"],
                        n_neg=q["n_neg"],
                        neg_error=q["missed_nodules_in_neg"] / max(q["n_neg"], 1),
                        missed=q["missed_nodules_in_neg"],
                    )
                )
    return pd.DataFrame(rows)


G = pd.concat([diag(MAIN, MD, extra="ablation" in res)] + [diag(fr, dr) for fr, dr in SIDE.items() if fr in res])
G.to_csv(OUT + "/pseudo_label_quality.csv", index=False)
res["pseudo"] = {
    str(k): g.groupby("method")[
        [
            "n_pos",
            "precision",
            "ignored",
            "false",
            "recall",
            "n_neg",
            "missed",
            "expected",
            "pool_nodules",
            "pool",
            "scans",
        ]
    ]
    .mean()
    .to_dict("index")
    for k, g in G.groupby("frac")
}
json.dump(res, open(OUT + "/results.json", "w"), indent=1)
f = (
    lambda k, r: f"  {k:34s} CPM {r['cpm']:.3f} [{r['cpm_lo']:.3f}, {r['cpm_hi']:.3f}]  AUC {r['auc']:.4f}  AP {r['ap']:.3f}"
)
print("FULL LABELS")
[print(f(k, r)) for k, r in res["full"].items()]
for fr in sorted([str(MAIN), *SIDE], key=float):
    if fr in res:
        print(f"{fr}% LABELS")
        [
            print(
                f(k, r)
                + (
                    f"  | vs supervised {res[fr]['vs_ref'][k]['est']:+.3f} [{res[fr]['vs_ref'][k]['lo']:+.3f}, {res[fr]['vs_ref'][k]['hi']:+.3f}] p={res[fr]['vs_ref'][k]['p']:.4f} holm={res[fr]['vs_ref'][k].get('p_holm', float('nan')):.4f} wins {res[fr]['vs_ref'][k]['wins']}/{res[fr]['vs_ref'][k]['n_runs']}"
                    if k != REF
                    else ""
                )
            )
            for k, r in res[fr]["methods"].items()
        ]
