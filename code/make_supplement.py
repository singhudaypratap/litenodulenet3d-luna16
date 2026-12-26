"""make_supplement.py SCRATCH RESULTS TABLES OUT : the supplementary material as one markdown file, built only from result files and settings. Missing parts stop the build."""

import sys, json, pandas as pd

S, RES, TB, OUT = sys.argv[1:5]
t = lambda n: open(f"{TB}/{n}.md").read().strip()
cfg = json.load(open(S + "/work/config.json"))
ac = json.load(open(S + "/work/config_audit.json"))
des = json.load(open(S + "/work/design.json"))
P = []


def md(head, rows):
    return (
        "| "
        + " | ".join(head)
        + " |\n|"
        + " --- |" * len(head)
        + "\n"
        + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)
    )


n = [0]


def add(title, note, table):
    n[0] += 1
    P.append(f"**Table S{n[0]}.** {title}{' ' + note if note else ''}\n\n{table}")


g = f"{{:g}}".format
a = cfg["aug"]
add(
    "Training settings.",
    "All networks and methods share them unless stated.",
    md(
        ["Setting", "Value"],
        [
            ["Cubes per step", f"{cfg['batch']}, one quarter of them nodules"],
            ["Optimiser", f"AdamW, weight decay {g(cfg['weight_decay'])}"],
            [
                "Learning-rate schedule",
                f"linear warm-up over {cfg['warmup']} steps, then cosine decay to 1% of the start value",
            ],
            ["Stage 1", f"{cfg['stage1']['iters']:,} steps, learning rate {g(cfg['stage1']['lr'])}"],
            ["Stage 2", f"{cfg['stage2']['iters']:,} steps, learning rate {g(cfg['stage2']['lr'])}"],
            ["Networks with all labels", f"{cfg['full']['iters']:,} steps, learning rate {g(cfg['full']['lr'])}"],
            [
                "Weight averaging",
                f"exponential moving average with decay {g(cfg['ema_decay'])}, used for all predictions and as the teacher",
            ],
            [
                "Weak augmentation",
                f"shift up to 2 voxels per axis, one of 48 cube symmetries, contrast ±{100*a['weak']['contrast']:.0f}%, brightness ±{a['weak']['brightness']:g}",
            ],
            [
                "Strong augmentation (FixMatch)",
                f"as weak, with contrast ±{100*a['strong']['contrast']:.0f}%, brightness ±{a['strong']['brightness']:g} and Gaussian noise with standard deviation {a['strong']['noise_sd']:g}",
            ],
            ["Fixed threshold", f"{g(cfg['pseudo']['tau'])}"],
            ["FixMatch", f"confidence at least {g(cfg['fixmatch_tau'])}, loss weight {g(cfg['fixmatch_weight'])}"],
            [
                "Mean Teacher",
                f"squared difference of probabilities, loss weight {g(cfg['mt_weight'])}, ramped up over the first 40% of the steps",
            ],
            ["Pseudo-label methods and ceiling", "labelled and pseudo-labelled halves have equal weight"],
        ],
    ),
)
add(
    "Settings of the explanation methods.",
    "All maps explain the nodule output minus the non-nodule output; negative values are set to zero.",
    md(
        ["Method", "Settings"],
        [
            ["Grad-CAM", "last block (4 × 4 × 4 cells); block 3 (8 × 8 × 8 cells) as an additional check"],
            [
                "SHAP (expected gradients)",
                f"{ac['shap_samples']} samples, {ac['shap_background']} non-nodule cubes from the training scans as background",
            ],
            ["Integrated gradients", f"{ac['ig_steps']} steps from a cube filled with air"],
            ["Occlusion", ("overlapping " if ac["occ_fine"] else "") + "blocks of 4 × 4 × 4 voxels replaced by air"],
            ["Fixed centre blob", f"Gaussian with a standard deviation of {ac['gauss_sigma']:g} voxels"],
        ],
    ),
)
add(
    "Stage-1 tuning runs.",
    "Trained on folds 2–4 and scored on fold 1. Fold 0 was never used for tuning. The tuning runs used the original LUNA16 candidate list (551,065 candidates, ceiling 0.944); all other results use the extended list.",
    t("supp_tuning1"),
)
add("Stage-2 tuning runs on the same split.", "Also on the original candidate list.", t("supp_tuning2"))
d = pd.read_csv(RES + "/label_draws.csv")
sh = sorted([float(des["main"]), *map(float, des["side"])])
rg = lambda x, f="{:,.0f}": f"{f.format(x.mean())} ({f.format(x.min())}–{f.format(x.max())})"
use = pd.concat(
    [
        d[
            (d.share.round(3) == s)
            & d.draw.isin(
                des["main_draws"]
                if s == float(des["main"])
                else des["side"][[k for k in des["side"] if float(k) == s][0]]
            )
        ]
        for s in sh
    ]
)
add(
    "What the random draws of labelled scans contain.",
    "Mean and range over all draws and folds used.",
    md(
        [
            "Label share",
            "Labelled scans",
            "Nodules in them",
            "Candidates in the pool",
            "Expected nodule candidates (E)",
            "True nodule candidates",
        ],
        [
            [f"{s:g}%", f"{q.scans.iloc[0]}", rg(q.nodules), rg(q["pool"]), rg(q.expected), rg(q.true)]
            for s in sh
            for q in [use[use.share.round(3) == s]]
        ],
    ),
)
add("Sensitivity at every operating point.", "FP: false positives per scan.", t("supp_operating_points"))
add("CPM of every fold.", "Each value is computed on the scans of that fold alone.", t("supp_folds"))
j = json.load(open(RES + "/audit.json"))
q = pd.DataFrame(j["rows"])
NM = dict(
    gradcam="Grad-CAM (correct positions)",
    gradcam_usual="Grad-CAM (usual enlargement)",
    gradcam_mid="Grad-CAM on block 3",
    shap="SHAP",
    ig="Integrated gradients",
    occlusion="Occlusion",
    centre_gaussian="Fixed centre blob",
    intensity="Raw image intensity",
)
NN = dict(full="all labels", few=f"{float(des['main']):g}% labels", random="random weights")
assert set(q.method) <= set(NM), set(q.method) - set(NM)
add(
    "Explanation audit, all networks.",
    "Pointing score with 95% confidence interval; gain in brackets.",
    md(
        ["Map", "Network", "Centred", "Shifted"],
        [
            [NM[m], NN[k] if m not in ("centre_gaussian", "intensity") else "–"]
            + [
                (lambda r: f"{100*r.pointing:.0f}% ({100*r.pointing_lo:.0f}–{100*r.pointing_hi:.0f}) [{r.gain:.1f}]")(
                    q[(q.method == m) & (q.net == k) & (q.cond == c)].iloc[0]
                )
                for c in ("centred", "shifted")
            ]
            for m in NM
            for k in NN
            if len(q[(q.method == m) & (q.net == k)])
        ],
    ),
)
rc = pd.DataFrame(j["recognised"]).set_index(["cond", "net"])
pr = pd.DataFrame(j["pointing_recognised"]).set_index(["cond", "method"])
add(
    "Pointing score of the network with all labels, only for cubes it still recognises.",
    f"With the nodule moved off centre, it gave a nodule probability of at least 0.5 in {100*rc.loc[('shifted', 'full')].share:.0f}% of cubes ({100*rc.loc[('centred', 'full')].share:.0f}% when centred).",
    md(
        ["Map", "Centred", "Shifted"],
        [
            [NM[m]] + [f"{100*pr.loc[(c, m)].pointing:.0f}%" for c in ("centred", "shifted")]
            for m in NM
            if (("shifted", m) in pr.index)
        ],
    ),
)
add(
    "Sensitivity at one false positive per scan by nodule and scan features.",
    "Descriptive only. Texture and subtlety ratings exist for the 1,166 nodules with a candidate.",
    t("subgroups"),
)
open(OUT, "w").write("# Supplementary material\n\n" + "\n\n".join(P) + "\n")
print(n[0], "supplementary tables,", len(open(OUT).read().split()), "words")
