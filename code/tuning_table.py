"""tuning_table.py SCRATCH OUTDIR : every finished tuning run on the inner split (train folds 2-4, validate fold 1), read from the run files. Fold 0 was never used for tuning."""

import sys, glob, json, os

S, OUT = sys.argv[1:3]
NAME = dict(
    stage1="supervised",
    full="supervised",
    supervised="Supervised (reference)",
    pl_balanced="Balanced top-K",
    pl_prevalence="Prevalence-matched",
    mean_teacher="Mean Teacher",
    fixmatch="FixMatch",
    oracle="True labels (ceiling)",
)
R1, R2 = [], []
for f in sorted(glob.glob(S + "/runs/pilot/p[12]_*.json")):
    j = json.load(open(f))
    t, c = j["task"], j["cfg"]
    assert t["test"] == [1] and t["train"] == [2, 3, 4], f
    if t["kind"] == "full":
        q = j["scores"]["full"]
        R1.append((100.0, j["n_train_scans"], c["stage1"]["iters"], c["stage1"]["lr"], q))
        continue
    if t["methods"]:
        [R2.append((c["stage2"]["lr"], c["stage2"]["iters"], m, j["scores"][m])) for m in t["methods"]]
        continue
    R1.append(
        (100 * t["frac"], j["diag"]["labels"]["scans"], c["stage1"]["iters"], c["stage1"]["lr"], j["scores"]["stage1"])
    )
w = lambda n, h, rows: open(f"{OUT}/{n}.md", "w").write(
    "| "
    + " | ".join(h)
    + " |\n|"
    + " --- |" * len(h)
    + "\n"
    + "\n".join("| " + " | ".join(r) + " |" for r in rows)
    + "\n"
)
f3 = lambda x: f"{x:.3f}"
os.makedirs(OUT, exist_ok=True)
w(
    "supp_tuning1",
    ["Labelled scans", "Steps", "Learning rate", "CPM", "AUC", "Average precision"],
    [
        [f"{n} ({s:g}%)", f"{i:,}", f"{l:g}", f3(q["cpm"]), f3(q["auc"]), f3(q["ap"])]
        for s, n, i, l, q in sorted(R1, key=lambda r: r[:4])
    ],
)
print(open(OUT + "/supp_tuning1.md").read())
if R2:
    O = [m for m in NAME if any(r[2] == m for r in R2)]
    LR = sorted({r[0] for r in R2})
    g = {(r[0], r[2]): r[3]["cpm"] for r in R2}
    rows = [[NAME[m]] + [f3(g[l, m]) if (l, m) in g else "–" for l in LR] for m in O]
    M = [m for m in O if m != "oracle"]
    ok = all((l, m) in g for l in LR for m in M)
    rows.append(["Mean without the ceiling"] + [f3(sum(g[l, m] for m in M) / len(M)) if ok else "–" for l in LR])
    w("supp_tuning2", ["Stage-2 method (10% labels, 600 steps)"] + [f"CPM, learning rate {l:g}" for l in LR], rows)
    print(open(OUT + "/supp_tuning2.md").read())
