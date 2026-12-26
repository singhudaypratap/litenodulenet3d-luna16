"""One unit of work.  run_task.py SCRATCH CONFIG OUTDIR TASK_JSON
TASK_JSON: {"kind":"full","arch":...,"test":[folds],"train":[folds],"seed":n}  or
           {"kind":"ssl","frac":0.1,"draw":0,"test":[..],"train":[..],"methods":[...]}  (stage 1 is shared by all methods of the task)
Ground-truth labels of the unlabelled scans are used only for the diagnostics block, never for training or selection."""

import sys, os, json, time, copy, zlib, numpy as np, torch

S, CFGF, OUT, TJ = sys.argv[1:5]
sys.path.insert(0, S + "/work")
import train_lib as tl
from nets import build, n_params
from froc import Scorer, RATES

cfg = json.load(open(CFGF))
task = json.loads(TJ)
os.makedirs(OUT, exist_ok=True)
for k, v in task.get("override", {}).items():
    d = cfg
    *ks, last = k.split(".")
    for q in ks:
        d = d[q]
    assert last in d, k
    d[last] = v
BASE_SEED = 20261225
seed = lambda *a: int(zlib.crc32(json.dumps([BASE_SEED, *a]).encode()))
name = task["name"]
f = f"{OUT}/{name}"
t0 = time.time()
if os.path.exists(f + ".json"):
    sys.exit(0)
D = tl.Data(S + "/data")
sc = Scorer(S + "/data")
scans = np.arange(D.n_scans)
tr, te = scans[np.isin(D.fold, task["train"])], scans[np.isin(D.fold, task["test"])]
tr, te = (tr[::20], te[::20]) if task.get("smoke") else (tr, te)
assert not set(tr) & set(te)
assert not set(sc.pid[tr]) & set(sc.pid[te])
tc = D.cands(te)
res = dict(
    task=task,
    cfg=cfg,
    training_kernels="train_kernels (bnrelu.cpp, dwconv.cpp, first_block.cpp)",
    n_train_scans=len(tr),
    n_test_scans=len(te),
    scores={},
    diag={},
)
preds, states = {}, {}


def score(tag, m):
    p = tl.predict(m, D, tc, cfg)
    full = np.full(len(D.y), -np.inf, np.float32)
    full[tc] = p
    s = sc.sens(full, te)
    preds[tag] = p
    states[tag] = {k: v.clone() for k, v in m.state_dict().items()}
    from sklearn.metrics import roc_auc_score, average_precision_score

    v = sc.valid[tc]
    res["scores"][tag] = dict(
        cpm=float(s.mean()),
        sens=[float(x) for x in s],
        auc=float(roc_auc_score(D.y[tc][v], p[v])),
        ap=float(average_precision_score(D.y[tc][v], p[v])),
    )
    print(
        f"{name} {tag}: CPM {s.mean():.4f} AUC {res['scores'][tag]['auc']:.4f} AP {res['scores'][tag]['ap']:.4f} [{time.time()-t0:.0f}s]",
        flush=True,
    )


split = lambda c: (c[D.y[c] == 1], c[(D.y[c] == 0) & ~D.excluded[c]])
if task["kind"] == "full":
    lp, ln = split(D.cands(tr))
    m = build(task["arch"], seed("init", task["arch"], task["test"], task["seed"]))
    res["n_params"] = n_params(m)
    e, h = tl.train(
        m, D, "supervised", lp, ln, None, None, cfg["stage1"], cfg, seed("full", task["test"], task["seed"]), False
    )
    score("full", e)
    res["loss"] = [round(x[0], 4) for x in h[::20]]
else:
    perm = np.random.default_rng(seed("draw", task["test"], task["draw"])).permutation(tr)
    nl = round(task["frac"] * len(tr))
    lab, unl = np.sort(perm[:nl]), np.sort(perm[nl:])  # nested: a smaller fraction is a subset of a larger one
    lc = D.cands(lab)
    lp, ln = split(lc)
    pool = D.cands(unl)
    n_exp = len(lp) / len(lc) * len(pool)
    res["diag"]["labels"] = dict(
        scans=nl,
        positives=len(lp),
        negatives=len(ln),
        pool=len(pool),
        expected_positives=n_exp,
        true_positives=int(D.y[pool].sum()),
        labelled=lab.tolist(),
    )
    sd = seed("ssl", task["test"], task["draw"], task["frac"])
    m = build("lite_x1", seed("init", "lite_x1", task["test"], task["draw"]))
    need = any(q.startswith("pl_") for q in task["methods"]) or task.get(
        "pool", False
    )  # "pool": score the unlabelled pool now, so that later tasks can reuse it
    if "reuse" in task:  # extra stage-2 runs on a finished task: same stage-1 weights and pool scores
        o = json.load(open(f"{OUT}/{task['reuse']}.json"))
        assert (
            all(o["task"][k] == task[k] for k in ("frac", "draw", "test", "train"))
            and o["cfg"]["stage1"] == cfg["stage1"]
        )
        m.load_state_dict(torch.load(f"{OUT}/{task['reuse']}.pt")["stage1"])
        e1 = m.eval()
        if task.get("carry_stage1"):
            z = np.load(f"{OUT}/{task['reuse']}.npz")
            assert np.array_equal(z["idx"], tc)
            preds["stage1"] = z["stage1"]
            res["scores"]["stage1"] = o["scores"]["stage1"]  # keep the stage-1 result next to its stage-2 runs
        if need:
            z = np.load(f"{OUT}/{task['reuse']}_pool.npz")
            assert np.array_equal(z["pool"], pool)
            pu = z["p"]
    else:
        e1, _ = tl.train(m, D, "supervised", lp, ln, None, None, cfg["stage1"], cfg, sd, False)
        score("stage1", e1)
        if need:
            pu = tl.predict(e1, D, pool, cfg)
            np.savez(f + "_pool.npz", pool=pool, p=pu)
    for meth in task["methods"]:
        base, _, var = meth.partition("@")
        c2 = copy.deepcopy(cfg)  # "pl_balanced@balanced_multiple=2" overrides one pseudo-label setting
        for kv in filter(None, var.split(",")):
            k, v = kv.split("=")
            assert k in c2["pseudo"]
            c2["pseudo"][k] = float(v)
        ps = None
        if base == "oracle":
            ps = (
                np.where(D.y[pool] == 1)[0],
                np.where((D.y[pool] == 0) & ~D.excluded[pool])[0],
            )  # true labels of the pool: a ceiling, not a method
        if base.startswith("pl_"):
            ps = tl.select_pseudo(base, pu, n_exp, c2)
            pp, pn = pool[ps[0]], pool[ps[1]]
            ok = D.y[pp] == 1
            ig = D.excluded[pp]
            res["diag"][meth] = dict(
                n_pos=len(pp),
                true=int(ok.sum()),
                ignored_findings=int(ig.sum()),
                false=int((~ok & ~ig).sum()),
                n_neg=len(pn),
                missed_nodules_in_neg=int(D.y[pn].sum()),
            )
            if len(pp) == 0 or len(pn) == 0:
                res["scores"][meth] = None
                continue
        m2 = copy.deepcopy(e1)
        [p.requires_grad_(True) for p in m2.parameters()]
        e2, h = tl.train(m2, D, base, lp, ln, pool, ps, c2["stage2"], c2, sd + 1, False)
        score(meth, e2)
res["seconds"] = time.time() - t0
np.savez(f + ".npz", idx=tc, **{k: v for k, v in preds.items()})
torch.save(states, f + ".pt")
json.dump(res, open(f + ".json", "w"))
