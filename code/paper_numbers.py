"""paper_numbers.py SCRATCH RESULTS OUT : every number used in running text, taken from the result files and written once to numbers.json, so that text and tables cannot disagree."""

import sys, os, json, re, pandas as pd

S, RES, OUT = sys.argv[1:4]
r = json.load(open(RES + "/results.json"))
cfg = json.load(open(S + "/work/config.json"))
N = {}
f3 = lambda x: f"{x:.3f}"
sg = lambda x: f"{x:+.3f}".replace("-", "−")
pv = lambda p: "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
pc = lambda x, d=0: f"{100*x:.{d}f}%"
key = lambda *a: re.sub(r"\W+", "_", "_".join(map(str, a)))


def put(k, v):
    assert k not in N, k
    N[k] = v


for a in ("stage1", "stage2", "full"):
    put(f"{a}_iters", f"{cfg[a]['iters']:,}")
    put(f"{a}_lr", f"{cfg[a]['lr']:g}")


def level(pre, q):
    put(key(pre, "cpm"), f3(q["cpm"]))
    put(key(pre, "ci"), f"95% CI {q['cpm_lo']:.3f}–{q['cpm_hi']:.3f}")
    put(key(pre, "auc"), f3(q["auc"]))
    put(key(pre, "ap"), f3(q["ap"]))
    [put(key(pre, "sens", n), f3(s)) for n, s in zip(("0125", "025", "05", "1", "2", "4", "8"), q["sens"])]


def effect(pre, q):
    put(key(pre, "d"), sg(q["est"]))
    put(key(pre, "abs"), f3(abs(q["est"])))
    put(key(pre, "dci"), f"95% CI {sg(q['lo'])} to {sg(q['hi'])}")
    put(key(pre, "p"), pv(q["p"]))
    put(key(pre, "wins"), f"{q['wins']} of {q['n_runs']}")
    put(key(pre, "wilcoxon"), pv(q["wilcoxon_p"]))
    "p_holm" in q and put(key(pre, "holm"), pv(q["p_holm"]).replace("p", "corrected p", 1))


for fr in [k for k in r if re.fullmatch(r"[\d.]+", k)]:
    for pre in [f"L{fr}"] + (["M"] if fr == r["main"] else []):  # "M_..." = the main label share, whatever it is
        for m, q in r[fr]["methods"].items():
            level(f"{pre}_{m}", q)
        for m, q in r[fr]["vs_ref"].items():
            effect(f"{pre}_{m}", q)
put("main_share", f"{float(r['main']):g}%")
effect("prev_vs_bal", r[r["main"]]["prevalence_vs_balanced"])
for a, q in r["full"].items():
    level(f"full_{a}", q)
for a, q in r["full_vs"].items():
    effect(f"net_{a}", q)
effect("full_minus_main", r["full_minus_main"])
for fr, D in [(k, v) for k, v in r["pseudo"].items()] + [
    ("main", next(v for k, v in r["pseudo"].items() if float(k) == float(r["main"])))
]:
    for m, q in D.items():
        put(key("P", fr, m, "missed"), f"{q['missed']:.0f}")
        put(key("P", fr, m, "n_neg"), f"{q['n_neg']:,.0f}")
        put(key("P", fr, m, "neg_error"), f"{100*q['missed']/max(q['n_neg'], 1):.2f}%")
    q = next(iter(D.values()))
    put(key("P", fr, "expected"), f"{q['expected']:,.0f}")
    put(key("P", fr, "true"), f"{q['pool_nodules']:,.0f}")
    put(key("P", fr, "pool"), f"{q['pool']:,.0f}")
    put(key("P", fr, "scans"), f"{q['scans']:.0f}")
if os.path.exists(
    RES + "/pseudo_kinds.json"
):  # what the accepted pseudo-nodules are: counts summed over all runs of a share
    pk = json.load(open(RES + "/pseudo_kinds.json"))
    for sr, q in pk["rules"].items():
        fr, m = sr.split("|")
        for pre in [fr] + (["main"] if fr == r["main"] else []):
            put(key("K", pre, m, "n"), f"{q['mean_n']:,.0f}")
            [put(key("K", pre, m, k), pc(q[k + "_share"])) for k in ("nodule", "outlined", "other", "false")]
            put(key("K", pre, m, "ignored"), pc(q["outlined_share"] + q["other_share"]))
            put(key("K", pre, m, "recall"), pc(q["recall"]))
    for fr, q in pk["prior"].items():
        for pre in [fr] + (["main"] if fr == r["main"] else []):
            put(key("K", pre, "prevalence"), f"{100*q['prevalence']:.2f}%")
            put(key("K", pre, "one_in"), f"{round(1/q['prevalence'], -1):,.0f}")
            put(key("K", pre, "at_09"), pc(q["at_09"], 1))
            put(key("K", pre, "at_095"), pc(q["at_095"], 1))
if "ablation" in r:
    for m, q in r["ablation"].items():
        put(key("A", m, "cpm"), f3(q["cpm"]))
        effect(key("A", m), q["vs_ref"])
if os.path.exists(RES + "/audit.json"):
    a = json.load(open(RES + "/audit.json"))
    for q in a["rows"]:
        k = key("X", q["net"], q["method"], q["cond"])
        put(k, pc(q["pointing"]))
        put(k + "_ci", f"95% CI {100*q['pointing_lo']:.0f}–{100*q['pointing_hi']:.0f}%")
        put(k + "_gain", f"{q['gain']:.1f}")
        put(k + "_empty", pc(q["empty"]))
    for q in a["diffs"]:
        k = key("XD", q["method"], q["cond"], q["comparison"])
        put(k, f"{100*q['pointing_diff']:+.0f}".replace("-", "−") + " points")
        put(k + "_ci", f"95% CI {100*q['lo']:+.0f} to {100*q['hi']:+.0f}".replace("-", "−"))
    [put(f"X_n_{c}", f"{n:,}") for c, n in a["n"].items()]
    [put(f"X_skipped_{c}", str(n)) for c, n in a["skipped"].items()]
    [put(key("R", q["net"], q["cond"]), pc(q["share"])) for q in a["recognised"]]
    [put(key("XR", q["method"], q["cond"]), pc(q["pointing"])) for q in a["pointing_recognised"]]
_r = json.load(open(RES + "/results.json"))
_s = lambda x: f"{x:+.3f}".replace("-", "−")
for _x in ("2.5", "5", "10"):  # mean over runs (not pooled) and the worst run
    for _m, _q in _r.get(_x, {}).get("vs_ref", {}).items():
        d = _q["run_diffs"]
        put(key("RD", _x, _m, "mean"), _s(sum(d) / len(d)))
        put(key("RD", _x, _m, "mean_abs"), f"{abs(sum(d) / len(d)):.3f}")
        put(key("RD", _x, _m, "worst_abs"), f"{abs(min(d)):.3f}")
        put(key("RD", _x, _m, "wins"), str(sum(z > 0 for z in d)))
import glob

cam = [json.load(open(q)) for q in sorted(glob.glob(RES + "/cam_f*.json"))]
if cam:  # check_cam.py, one file per fold, networks with all labels
    assert len(cam) == 5
    n = sum(q["nodules"] for q in cam)
    w = lambda k: sum(q[k] * q["nodules"] for q in cam) / n
    g = max(q["largest_gap_between_sum_of_cells_and_output"] for q in cam)
    assert g < 1e-4
    put("cam_nodules", f"{n:,}")
    put("cam_positive", pc(w("nearest_cell_positive_share")))
    put("cam_near", f"{w('nearest_cell_mean'):+.2f}".replace("-", "−"))
    put("cam_rest", f"{w('other_cells_mean'):+.2f}".replace("-", "−"))
    put("cam_gap_ok", "0.0001")
if os.path.exists(RES + "/subgroups.csv"):
    for _, q in pd.read_csv(RES + "/subgroups.csv").iterrows():
        [put(key("S", q.feature, q.group, m), f"{q[m]:.2f}") for m in ("full", "supervised", "pl_prevalence")]
        put(key("S", q.feature, q.group, "n"), str(q.n))
if os.path.exists(RES + "/efficiency.json"):
    md = pd.read_parquet(S + "/data/candidates.parquet").groupby("scan").size().median()
    put("cand_median", f"{round(md, -1):,.0f}")
    put(
        "scan_seconds",
        f"{md * json.load(open(RES + '/efficiency.json'))['nets']['lite_x1']['ms_batch_median'] / 1000:.1f}",
    )
    cpp = json.load(open(RES + "/efficiency.json"))["nets"]["lite_x1"]["ms_cpp_median"]
    put("E_lite_x1_mscpp", f"{cpp:.2f}")
    put("scan_seconds_cpp", f"{md * cpp / 1000:.1f}")  # typical scan: all its candidates, one core
    for a, q in json.load(open(RES + "/efficiency.json"))["nets"].items():
        put(key("E", a, "params"), f"{q['params']:,}")
        put(key("E", a, "macs"), f"{q['macs']/1e6:.1f} million")
        put(key("E", a, "ms"), f"{q['ms_batch1_median']:.1f}")
        put(key("E", a, "msb"), f"{q['ms_batch_median']:.1f}")
json.dump(N, open(OUT, "w"), indent=1, ensure_ascii=False)
print(len(N), "numbers")
