"""paper_tables.py RESULTS OUTDIR : markdown tables for the paper, made only from the result files. Missing blocks are skipped and named."""

import sys, os, json, pandas as pd

RES, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
r = json.load(open(RES + "/results.json"))
f3 = lambda x: f"{x:.3f}"
ci = lambda a, b: f"{a:.3f}–{b:.3f}"
sg = lambda x: f"{x:+.3f}".replace("-", "−")
pv = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
done, miss = [], []
NAME = dict(
    stage1="Stage 1 only",
    supervised="Supervised (reference)",
    pl_balanced="Balanced top-K",
    pl_threshold="Fixed threshold",
    pl_prevalence="Prevalence-matched",
    mean_teacher="Mean Teacher",
    fixmatch="FixMatch",
    oracle="True labels (ceiling)",
)
ORDER = list(NAME)


def table(name, head, rows):
    open(f"{OUT}/{name}.md", "w").write(
        "| "
        + " | ".join(head)
        + " |\n|"
        + " --- |" * len(head)
        + "\n"
        + "\n".join("| " + " | ".join(map(str, q)) + " |" for q in rows)
        + "\n"
    )
    done.append(name)


MAIN = r["main"]
SH = sorted([k for k in r if k.replace(".", "").isdigit()], key=float)
m, v = r[MAIN]["methods"], r[MAIN]["vs_ref"]
full = r["full"]["lite_x1"]
rows = [
    [
        NAME[k],
        f"{f3(m[k]['cpm'])} ({ci(m[k]['cpm_lo'], m[k]['cpm_hi'])})",
        f3(m[k]["sens"][0]),
        f3(m[k]["sens"][3]),
        f3(m[k]["sens"][6]),
        f3(m[k]["auc"]),
        f3(m[k]["ap"]),
    ]
    for k in ORDER
]
rows.append(
    [
        "All scans labelled",
        f"{f3(full['cpm'])} ({ci(full['cpm_lo'], full['cpm_hi'])})",
        f3(full["sens"][0]),
        f3(full["sens"][3]),
        f3(full["sens"][6]),
        f3(full["auc"]),
        f3(full["ap"]),
    ]
)
table(
    "main",
    ["Training", "CPM (95% CI)", "Sensitivity at 1/8 FP", "at 1 FP", "at 8 FP", "AUC", "Average precision"],
    rows,
)
table(
    "effects",
    ["Method", "Change in CPM (95% CI)", "p (Holm)", "Runs better than reference"],
    [
        [
            NAME[k],
            f"{sg(v[k]['est'])} ({sg(v[k]['lo'])} to {sg(v[k]['hi'])})",
            pv(v[k]["p_holm"]) if "p_holm" in v[k] else "not tested",
            f"{v[k]['wins']} of {v[k]['n_runs']}",
        ]
        for k in ORDER
        if k in v and k != "stage1"
    ],
)
S3 = SH
if len(S3) > 1:
    table(
        "label_share",
        ["Training"] + [f"{x}% labels" for x in S3],
        [
            [NAME[k]]
            + [
                f"{f3(r[x]['methods'][k]['cpm'])} ({ci(r[x]['methods'][k]['cpm_lo'], r[x]['methods'][k]['cpm_hi'])})"
                for x in S3
            ]
            for k in ORDER
            if all(k in r[x]["methods"] for x in S3)
        ],
    )
else:
    miss.append("label_share")
pc = lambda x: f"{100*x:.0f}%"
if os.path.exists(RES + "/pseudo_kinds.json"):
    pk = json.load(open(RES + "/pseudo_kinds.json"))["rules"]
    table(
        "pseudo",
        [
            "Rule",
            "Accepted per run",
            "Reference nodule",
            "Nodule for one or two radiologists only",
            "Other finding on the ignore list",
            "False",
            "Share of the pool's nodules found",
        ],
        [
            [NAME[k], f"{pk[f'{MAIN}|{k}']['mean_n']:,.0f}"]
            + [
                pc(pk[f"{MAIN}|{k}"][c])
                for c in ("nodule_share", "outlined_share", "other_share", "false_share", "recall")
            ]
            for k in ("pl_balanced", "pl_threshold", "pl_prevalence")
        ],
    )
else:
    miss.append("pseudo")
if "ablation" in r:
    a = r["ablation"]
    L = [
        ("pl_balanced@balanced_multiple=0.5", "E/2", "easiest"),
        ("pl_balanced", "E", "easiest"),
        ("pl_balanced@balanced_multiple=2", "2E", "easiest"),
        ("pl_balanced@balanced_multiple=4", "4E", "easiest"),
        ("pl_prevalence", "E/2", "random"),
        ("pl_prevalence@q=1.0", "E", "random"),
    ]
    table(
        "ablation",
        ["Pseudo-nodules", "Pseudo-non-nodules", "CPM", "Change against reference (95% CI)"],
        [
            [
                n,
                w,
                f3(a[k]["cpm"]),
                f"{sg(a[k]['vs_ref']['est'])} ({sg(a[k]['vs_ref']['lo'])} to {sg(a[k]['vs_ref']['hi'])})",
            ]
            for k, n, w in L
        ],
    )
else:
    miss.append("ablation")
if os.path.exists(RES + "/efficiency.json"):
    e = json.load(open(RES + "/efficiency.json"))["nets"]
    A = dict(
        lite_x1="LiteNoduleNet3D",
        lite_x2="twice the channels",
        standard_x1="standard convolutions",
        resnet18_3d="3D ResNet-18 (not trained)",
    )
    table(
        "efficiency",
        ["Network", "Parameters", "Operations per cube (million)", "Time per cube on one core (ms)", "CPM, all labels"],
        [
            [
                A[k],
                f"{e[k]['params']:,}",
                f"{e[k]['macs']/1e6:,.1f}",
                f"{e[k]['ms_batch_median']:.1f}",
                (
                    f"{f3(r['full'][k]['cpm'])} ({ci(r['full'][k]['cpm_lo'], r['full'][k]['cpm_hi'])})"
                    if k in r["full"]
                    else "–"
                ),
            ]
            for k in A
            if k in e
        ],
    )
else:
    miss.append("efficiency")
if os.path.exists(RES + "/audit.json"):
    d = pd.DataFrame(json.load(open(RES + "/audit.json"))["rows"]).set_index(["net", "method", "cond"])
    N2 = dict(
        gradcam="Grad-CAM (correct positions)",
        gradcam_usual="Grad-CAM (usual enlargement)",
        shap="SHAP",
        ig="Integrated gradients",
        occlusion="Occlusion",
    )
    g = (
        lambda n, k, c: f"{100*d.loc[(n, k, c)].pointing:.0f}% ({100*d.loc[(n, k, c)].pointing_lo:.0f}–{100*d.loc[(n, k, c)].pointing_hi:.0f})"
    )
    h = lambda n, k, c: f"{d.loc[(n, k, c)].gain:.1f}"
    table(
        "audit",
        [
            "Map",
            "Pointing, centred",
            "Pointing, shifted",
            "Gain, centred",
            "Gain, shifted",
            "Pointing with random weights, shifted",
        ],
        [
            [
                l,
                g("full", k, "centred"),
                g("full", k, "shifted"),
                h("full", k, "centred"),
                h("full", k, "shifted"),
                g("random", k, "shifted"),
            ]
            for k, l in N2.items()
        ]
        + [
            [l, g("full", k, "centred"), g("full", k, "shifted"), h("full", k, "centred"), h("full", k, "shifted"), "–"]
            for k, l in (
                ("centre_gaussian", "Control: fixed centre blob"),
                ("intensity", "Control: raw image intensity"),
            )
        ],
    )
else:
    miss.append("audit")
if os.path.exists(RES + "/subgroups.csv"):
    s = pd.read_csv(RES + "/subgroups.csv")
    g = lambda q, k: f"{q[k]:.2f} ({q[k+'_lo']:.2f}–{q[k+'_hi']:.2f})"
    table(
        "subgroups",
        ["Feature", "Group", "Nodules", "All labels", f"{MAIN}%, supervised", f"{MAIN}%, prevalence-matched"],
        [
            [q.feature, q.group, q.n, g(q, "full"), g(q, "supervised"), g(q, "pl_prevalence")]
            for _, q in s.rename(columns={}).iterrows()
        ],
    )
else:
    miss.append("subgroups")
# --- supplement: all operating points, per-fold scores, wider networks
RT = ["1/8", "1/4", "1/2", "1", "2", "4", "8"]
rows = []
for fr in SH:
    rows += [
        [f"{fr}%", NAME[k]] + [f3(s) for s in r[fr]["methods"][k]["sens"]] + [f3(r[fr]["methods"][k]["cpm"])]
        for k in ORDER
        if k in r[fr]["methods"]
    ]
NET = dict(lite_x1="LiteNoduleNet3D", lite_x2="twice the channels", standard_x1="standard convolutions")
rows += [["100%", NET[k]] + [f3(s) for s in q["sens"]] + [f3(q["cpm"])] for k, q in r["full"].items()]
table("supp_operating_points", ["Labels", "Training"] + [f"{x} FP" for x in RT] + ["CPM"], rows)
rows = [[NAME[k], str(d + 1)] + [f3(c) for c in dr] for k in ORDER for d, dr in enumerate(m[k]["fold_cpm"])] + [
    ["All scans labelled", "1"] + [f3(c) for c in full["fold_cpm"][0]]
]
table(
    "supp_folds",
    [f"Training ({MAIN}% labels)", "Draw", "Fold 0 (never used for tuning)", "Fold 1", "Fold 2", "Fold 3", "Fold 4"],
    rows,
)
print("tables:", done, "| not available yet:", miss)
