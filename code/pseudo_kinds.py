"""pseudo_kinds.py SCRATCH RUNS OUT DESIGN : what the chosen pseudo-nodules really are. The choice is repeated from the saved pool scores with the same function that training used, and its counts are checked against those logged in training.
Classes: reference nodule | outlined as a nodule by one or two radiologists | other finding on the ignore list (nodule under 3 mm or marked non-nodule) | none of these (false).
"""

import sys, os, json, numpy as np, pandas as pd

S, R, OUT, DF = sys.argv[1:5]
sys.path.insert(0, S + "/work")
import train_lib as tl
from froc import Scorer

des = json.load(open(DF))
cfg = json.load(open(S + "/work/config.json"))
y = pd.read_parquet(S + "/data/candidates.parquet")["class"].to_numpy()
kind = np.load(S + "/data/ignored_kind.npy")
rows, prior = [], []
for fr, draws in {str(des["main"]): des["main_draws"], **des["side"]}.items():
    for d in draws:
        for f in range(5):
            n = f"{R}/s1_{fr}_d{d}_f{f}"
            if not os.path.exists(n + ".json"):
                assert fr != str(des["main"]), n
                continue
            z = np.load(n + "_pool.npz")
            p, c = z["p"], z["pool"]
            E = json.load(open(n + ".json"))["diag"]["labels"]["expected_positives"]
            o = np.argsort(-p, kind="stable")
            log = {}
            for q in (f"{R}/ssl{fr}_d{d}_f{f}.json",):
                log = json.load(open(q))["diag"] if os.path.exists(q) else {}
            for m in ("pl_balanced", "pl_threshold", "pl_prevalence"):
                a, b = tl.select_pseudo(m, p, E, cfg)
                q = c[a]
                k = [int((y[q] == 1).sum()), int((kind[q] == 1).sum()), int((kind[q] == 2).sum())]
                k.append(len(q) - sum(k))
                if m in log:
                    assert (
                        log[m]["true"] == k[0]
                        and log[m]["n_pos"] == len(q)
                        and log[m]["false"] == k[3]
                        and log[m]["missed_nodules_in_neg"] == int(y[c[b]].sum())
                    ), (n, m)
                rows.append(
                    dict(
                        share=fr,
                        draw=d,
                        fold=f,
                        rule=m,
                        n=len(q),
                        nodule=k[0],
                        outlined=k[1],
                        other=k[2],
                        false=k[3],
                        pool_nodules=int(y[c].sum()),
                        expected=E,
                        checked=m in log,
                    )
                )
            pi = y[c].mean()
            prior.append(
                dict(
                    share=fr,
                    prevalence=pi,
                    at_09=0.9 * pi / 0.25 / (0.9 * pi / 0.25 + 0.1 * (1 - pi) / 0.75),
                    at_095=0.95 * pi / 0.25 / (0.95 * pi / 0.25 + 0.05 * (1 - pi) / 0.75),
                    precision_09=float((y[c[p >= 0.9]] == 1).mean()) if (p >= 0.9).any() else None,
                )
            )
T = pd.DataFrame(rows)
T.to_csv(OUT + "/pseudo_kinds.csv", index=False)
g = T.groupby(["share", "rule"])[["n", "nodule", "outlined", "other", "false", "pool_nodules", "expected"]].sum()
g = g.assign(
    **{f"{k}_share": g[k] / g.n for k in ("nodule", "outlined", "other", "false")},
    recall=g.nodule / g.pool_nodules,
    mean_n=T.groupby(["share", "rule"]).n.mean(),
)
json.dump(
    dict(
        rules={f"{s}|{r}": v for (s, r), v in g.to_dict("index").items()},
        prior=pd.DataFrame(prior).groupby("share").mean().to_dict("index"),
    ),
    open(OUT + "/pseudo_kinds.json", "w"),
    indent=1,
    default=float,
)
print(g[["mean_n", "nodule_share", "outlined_share", "other_share", "false_share", "recall"]].round(3).to_string())
print(pd.DataFrame(prior).groupby("share").mean().round(4).to_string())
print("counts checked against the training log:", int(T.checked.sum()), "of", len(T))
