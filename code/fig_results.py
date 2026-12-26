"""fig_results.py SCRATCH RUNS RESULTS OUTDIR : figures of the main results. Reads results.json and the raw predictions; draws nothing that is not in them."""

import sys, os, json, numpy as np

S, R, RES, OUT = sys.argv[1:5]
sys.path.insert(0, S + "/work")
os.makedirs(OUT, exist_ok=True)
from figstyle import *
from froc import Scorer, RATES
from stats import Fast

r = json.load(open(RES + "/results.json"))
sc = Scorer(S + "/data")
ALL = np.arange(sc.n_scans_all)
N = len(sc.label)
F = range(5)
MAIN = r["main"]
MD = r["design"]["main_draws"]


def oof(names, tag):
    p = np.full(N, np.nan, np.float32)
    for n in names:
        z = np.load(f"{R}/{n}.npz")
        p[z["idx"]] = z[tag]
    assert np.isfinite(p).all()
    return p


# --- Figure: effect of each method, and FROC curves
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.28))
M = ["pl_balanced", "pl_threshold", "pl_prevalence", "mean_teacher", "fixmatch", "oracle"]
v = r[MAIN]["vs_ref"]
for i, m in enumerate(M):
    c = COL.get(m, INK2)
    y = -i
    d = v[m]
    a.plot(d["run_diffs"], np.full(len(d["run_diffs"]), y - 0.24), "o", ms=2.6, mfc=c, mec="none", alpha=0.45, zorder=2)
    a.plot([d["lo"], d["hi"]], [y, y], color=c, lw=1.6, zorder=3)
    a.plot(d["est"], y, "o", ms=6, mfc=c, mec=SURF, mew=1, zorder=4)
a.axvline(0, color=INK2, lw=1.1, ls=(0, (5, 3.4)), zorder=1)
a.set_yticks([-i for i in range(len(M))], [NAME[m] for m in M])
a.set_ylim(-len(M) + 0.35, 0.55)
a.tick_params(axis="y", labelcolor=INK)
a.grid(axis="y", visible=False)
a.set_xlabel("Change in CPM against extra supervised training")
a.set_title("(a) Effect of the unlabelled scans")
a.set_xticks(np.arange(-0.05, 0.11, 0.05))
g = np.geomspace(1 / 8, 8, 61)
L = [("full", "All labels", INK, [[f"full_lite_x1_f{f}" for f in F]], "full")] + [
    (m, NAME[m].split(" (")[0], COL[m], [[f"ssl{MAIN}_d{d}_f{f}" for f in F] for d in MD], m)
    for m in ("pl_prevalence", "supervised", "pl_balanced")
]
for key, lab, c, names, tag in L:
    s = np.mean([Fast(sc, oof(n, tag), ALL).sens(rates=g) for n in names], 0)
    cpm = (r["full"]["lite_x1"] if key == "full" else r[MAIN]["methods"][key])["cpm"]
    b.plot(g, s, color=c, label=f"{lab} ({cpm:.3f})")
CEIL = np.isfinite(sc.nodule_scores(np.zeros(N, np.float32))).mean()
b.axhline(CEIL, color=INK2, lw=1.1, ls=(0, (5, 3.4)), zorder=1)
b.text(1 / 8, CEIL - 0.012, f"best possible with this candidate list: {CEIL:.3f}", fontsize=6.5, color=INK2, va="top")
b.set_xscale("log", base=2)
b.set_xticks(RATES, ["1/8", "1/4", "1/2", "1", "2", "4", "8"])
b.minorticks_off()
b.set_ylim(0.1, 1.02)
b.set_xlabel("False positives per scan")
b.set_ylabel("Sensitivity")
b.set_title(f"(b) Detection at {MAIN}% labels (CPM)")
b.legend(loc="lower right", handlelength=1.6)
save(fig, OUT + "/fig_main")
# --- Figure: label share
X = sorted([float(k) for k in r if k.replace(".", "").isdigit()])
if len(X) > 1:
    fig, a = plt.subplots(figsize=(3.5, 2.7))
    for m, dx in (("supervised", 0.97), ("pl_balanced", 1.0), ("pl_prevalence", 1.03), ("oracle", 1.06)):
        q = [r[f"{x:g}"]["methods"][m] for x in X]
        y = [k["cpm"] for k in q]
        x = np.array(X) * dx
        a.errorbar(
            x,
            y,
            yerr=[[k["cpm"] - k["cpm_lo"] for k in q], [k["cpm_hi"] - k["cpm"] for k in q]],
            color=COL[m],
            lw=1.6,
            elinewidth=0.8,
            marker="o",
            ms=5,
            mec=SURF,
            mew=0.8,
            label=NAME[m],
        )
    f = r["full"]["lite_x1"]["cpm"]
    a.axhline(f, color=INK2, lw=1.1, ls=(0, (5, 3.4)), zorder=1)
    a.text(X[0] * 0.94, f + 0.004, f"all labels: {f:.3f}", fontsize=6.5, color=INK2, va="bottom")
    a.set_xscale("log")
    a.set_xticks(X, [f"{x:g}%" for x in X])
    a.minorticks_off()
    a.set_xlabel("Share of training scans with labels")
    a.set_ylabel("CPM")
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.54, 0.88),
        handlelength=1.6,
        columnspacing=1.2,
    )
    save(fig, OUT + "/fig_label_share")
# --- Figure: what the pseudo-nodules are, by rank
if os.path.exists(f"{R}/s1_{MAIN}_d0_f0_pool.npz"):
    from matplotlib.patches import Patch

    k = np.geomspace(0.05, 6, 90)
    P, U, I, Q = [], [], [], []
    kind = np.load(
        S + "/data/ignored_kind.npy"
    )  # U: outlined as a nodule by one or two radiologists; I: any other finding on the ignore list
    for d in MD:
        for f in F:
            z = np.load(f"{R}/s1_{MAIN}_d{d}_f{f}_pool.npz")
            E = json.load(open(f"{R}/s1_{MAIN}_d{d}_f{f}.json"))["diag"]["labels"]["expected_positives"]
            o = np.argsort(-z["p"], kind="stable")
            c = np.cumsum(sc.label[z["pool"]][o])
            u = np.cumsum((kind[z["pool"]] == 1)[o])
            g2 = np.cumsum((kind[z["pool"]] == 2)[o])
            assert u[-1] + g2[-1] == (~sc.valid[z["pool"]]).sum()
            n = np.maximum(1, np.round(k * E).astype(int))
            P.append(c[n - 1] / n)
            U.append(u[n - 1] / n)
            I.append(g2[n - 1] / n)
            Q.append(c[n - 1] / c[-1])
    P, U, I, Q = map(np.array, (P, U, I, Q))
    p, u, g2 = P.mean(0), U.mean(0), I.mean(0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.26))
    C4 = (BLUE, AQUA, "#b9c4d0", ORANGE)
    a.stackplot(k, p, u, g2, 1 - p - u - g2, colors=C4, lw=0.9, edgecolor=SURF)
    a.grid(False)
    a.legend(
        handles=[
            Patch(fc=c, label=l)
            for c, l in zip(
                C4,
                (
                    "reference nodule (3–4 radiologists)",
                    "nodule for 1–2 radiologists only",
                    "other finding on the ignore list",
                    "false",
                ),
            )
        ],
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 1.0),
        handlelength=1,
        columnspacing=1.2,
    )
    a.set_title("(a) What the accepted pseudo-nodules are", pad=31)
    a.set_ylabel("Share of accepted candidates")
    a.margins(x=0)
    b.fill_between(k, Q.min(0), Q.max(0), color=BLUE, alpha=0.12, lw=0)
    b.plot(k, Q.mean(0), color=BLUE)
    b.set_title("(b) How many of the pool's nodules they include", pad=31)
    b.set_ylabel("Share of the pool's nodules")
    b.margins(x=0)
    for q, col in ((a, INK), (b, INK2)):
        q.set_xscale("log", base=2)
        q.set_xticks([1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4], ["1/16", "1/8", "1/4", "1/2", "1", "2", "4"])
        q.minorticks_off()
        q.set_ylim(0, 1)
        q.set_xlabel("Candidates accepted, in multiples of E")
        for x in (0.5, 1):
            q.plot([x, x], [0, 1], color=col, lw=0.9, ls=(0, (5, 3.4)))
    at = lambda y, x: float(np.interp(np.log(x), np.log(k), y))
    for x, l, ha, dx in ((0.5, "prevalence-matched", "right", -4), (1, "balanced top-K", "left", 5)):
        y = at(Q.mean(0), x)
        b.plot(x, y, "o", ms=6, mfc=BLUE, mec=SURF, mew=1, zorder=5)
        b.annotate(
            f"{l}\n{y:.0%}",
            (x, y),
            xytext=(dx, 6 if x < 1 else -6),
            textcoords="offset points",
            ha=ha,
            va="bottom" if x < 1 else "top",
            fontsize=7,
        )
    save(fig, OUT + "/fig_pseudo_quality")
    json.dump(
        {
            f"{x}": dict(true=at(p, x), outlined=at(u, x), other=at(g2, x), recall=at(Q.mean(0), x))
            for x in (0.25, 0.5, 1, 2, 3, 4)
        },
        open(OUT + "/fig_pseudo_quality.json", "w"),
        indent=1,
    )
print("figures written:", sorted(f for f in os.listdir(OUT) if f.endswith("_look.png")))
