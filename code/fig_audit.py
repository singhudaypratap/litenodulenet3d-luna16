"""fig_audit.py SCRATCH RUNS RESULTS OUTDIR [LAYOUT_TEST_NET] : (1) example maps for four nodules picked by rule, (2) pointing scores with controls.
Rule for the examples: among nodules whose mask stays inside the shifted cube, the ones at the 20th, 40th, 60th and 80th percentile of diameter. Always the shifted cube, explained by the all-labels network that did not train on that patient.
"""

import sys, os, json, zlib, numpy as np, pandas as pd, torch

S, RUNS, RES, OUT = sys.argv[1:5]
TEST = sys.argv[5] if len(sys.argv) > 5 else None
sys.path.insert(0, S + "/work")
os.makedirs(OUT, exist_ok=True)
from figstyle import *
import train_lib as tl, explain_lib as E
from nets import build
from matplotlib.colors import LinearSegmentedColormap

cfg = json.load(open(S + "/work/config.json"))
ac = dict(cfg, **json.load(open(S + "/work/config_audit.json")))
D = tl.Data(S + "/data")
P = pd.read_parquet(S + "/data/positives.parquet")
NP = len(P)
A = pd.read_parquet(S + "/data/nodules.parquet")
X = np.memmap(S + "/data/pos48.u8", np.uint8, "r", shape=(NP, 48, 48, 48))
M = np.memmap(S + "/data/mask48.u8", np.uint8, "r", shape=(NP, 48, 48, 48))
P = P.sort_values(["cand_offset_mm", "pos_index"]).drop_duplicates("nodule")
P["diam"] = A.diameter_mm.to_numpy()[P.nodule]
P = P.sort_values(["diam", "nodule"]).reset_index(drop=True)
META = [("gradcam", "Grad-CAM"), ("shap", "SHAP"), ("ig", "Integrated gradients"), ("occlusion", "Occlusion")]
heat = LinearSegmentedColormap.from_list(
    "h", [(244 / 255, 114 / 255, 48 / 255, 0), (244 / 255, 114 / 255, 48 / 255, 0.95)]
)
fig, ax = plt.subplots(4, 5, figsize=(7.2, 5.9), gridspec_kw=dict(wspace=0.04, hspace=0.04))
for r, q in enumerate((0.2, 0.4, 0.6, 0.8)):
    k = int(round(q * (len(P) - 1)))
    while (
        True
    ):  # shift drawn from a generator seeded by the nodule number; the next nodule is taken if its outline would leave the cube
        n = P.iloc[k]
        g = np.random.default_rng(int(n.nodule))
        d = g.integers(-8, 9, 3)
        while not 6 <= np.linalg.norm(d) <= 8:
            d = g.integers(-8, 9, 3)
        o = 8 + d
        c = tuple(slice(v, v + 32) for v in o)
        full = np.asarray(M[int(n.pos_index)]) >= 127.5
        mask = full[c]
        if mask.sum() == full.sum() and mask.sum() > 0:
            break
        k += 1
    f = int(D.fold[int(n.scan)])
    m = build("lite_x1", 0)
    st = torch.load(TEST if TEST else f"{RUNS}/full_lite_x1_f{f}.pt")
    m.load_state_dict(st["full"])
    m.eval()
    rng = np.random.default_rng(zlib.crc32(f"audit{f}".encode()))
    neg = np.where((D.y == 0) & ~D.excluded & (D.fold[D.scan] != f))[0]
    bg = tl.load(D, np.sort(rng.choice(neg, ac["shap_background"], replace=False)), None, cfg, None)
    x = tl.to_tensor(np.asarray(X[int(n.pos_index)][c])[None].copy(), cfg)
    R = E.maps(m, x.clone(), bg, ac, int(n.nodule))
    z = int(round(np.argwhere(mask)[:, 0].mean()))
    ct = np.asarray(X[int(n.pos_index)][c])[z]
    for j in range(5):
        a = ax[r, j]
        a.imshow(ct, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
        [s.set_visible(False) for s in a.spines.values()]
        if j:
            h = R[META[j - 1][0]]
            a.imshow(h[z] / max(h.max(), 1e-12), cmap=heat, vmin=0, vmax=1, interpolation="nearest")
        a.contour(mask[z], [0.5], colors=[SURF if j else BLUE], linewidths=1.1)
        if r == 0:
            a.set_title("CT and outline" if j == 0 else META[j - 1][1], loc="center", fontsize=8)
    ax[r, 0].set_ylabel(f"{n.diam:.1f} mm", fontsize=8, color=INK)
save(fig, OUT + "/fig_maps")
if os.path.exists(RES + "/audit.json"):
    d = pd.DataFrame(json.load(open(RES + "/audit.json"))["rows"]).set_index(["net", "method", "cond"])
    fig, a = plt.subplots(figsize=(7.2, 2.9))
    rows = [("full", k, l) for k, l in META] + [
        ("full", "centre_gaussian", "Control: fixed centre blob"),
        ("full", "intensity", "Control: raw image intensity"),
    ]
    for i, (n, k, l) in enumerate(rows):
        for cond, dy, c, lab in (
            ("centred", 0.16, GRAY, "nodule in the centre"),
            ("shifted", -0.16, BLUE, "nodule moved off centre"),
        ):
            v = d.loc[(n, k, cond)]
            y = -i + dy
            a.plot([100 * v.pointing_lo, 100 * v.pointing_hi], [y, y], color=c, lw=1.6)
            a.plot(100 * v.pointing, y, "o", ms=6, mfc=c, mec=SURF, mew=1, label=lab if i == 0 else None, zorder=3)
        if ("random", k, "shifted") in d.index:
            a.plot(
                100 * d.loc[("random", k, "shifted")].pointing,
                -i - 0.16,
                "|",
                ms=9,
                mew=1.6,
                color=ORANGE,
                label="same, random weights" if i == 0 else None,
                zorder=4,
            )
    a.set_yticks([-i for i in range(len(rows))], [l for _, _, l in rows])
    a.tick_params(axis="y", labelcolor=INK)
    a.grid(axis="y", visible=False)
    a.set_xlim(0, 101)
    a.set_xlabel("Nodules where the strongest point of the map lies on the nodule (%)")
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.55, 0.95))
    save(fig, OUT + "/fig_pointing")
print("done")
