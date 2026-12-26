"""smoke_all.py SCRATCH : runs one very short task of every kind on the real cubes (1 in 20 scans, a few steps) and checks that the files that later steps need are written. Nothing here is a result."""

import sys, json, subprocess, os, time, numpy as np

S = sys.argv[1]
O = S + "/runs/smoke"
os.makedirs(O, exist_ok=True)
cfg = json.load(open(S + "/work/config.json"))
cfg["stage1"]["iters"] = 6
cfg["stage2"] = dict(iters=4, lr=0.01)
cfg["full"]["iters"] = 6
cfg["warmup"] = 2
cfg["pseudo"]["tau"] = 0.5
json.dump(cfg, open(O + "/cfg.json", "w"))
base = dict(kind="ssl", frac=0.5, draw=0, test=[1], train=[2, 3, 4], smoke=True)
run = lambda t: subprocess.run(
    [sys.executable, S + "/work/run_task.py", S, O + "/cfg.json", O, json.dumps(t)], check=True
)
[os.remove(f"{O}/{f}") for f in os.listdir(O) if f != "cfg.json"]
t0 = time.time()
run(dict(base, name="s1_x", methods=[], pool=True))
print("stage 1", round(time.time() - t0), "s")
P = [
    subprocess.Popen([sys.executable, S + "/work/run_task.py", S, O + "/cfg.json", O, json.dumps(t)])
    for t in (
        dict(
            base,
            name="ssl_x.partA",
            methods=["supervised", "pl_balanced", "pl_prevalence", "oracle"],
            reuse="s1_x",
            carry_stage1=True,
        ),
        dict(
            base,
            name="ssl_x.partB",
            methods=["pl_threshold", "fixmatch", "mean_teacher"],
            reuse="s1_x",
            carry_stage1=True,
        ),
        dict(
            kind="full",
            name="full_x",
            arch="lite_x1",
            test=[1],
            train=[2, 3, 4],
            seed=0,
            smoke=True,
            override={"stage1.iters": 6},
        ),
        dict(
            kind="full",
            name="full_s",
            arch="standard_x1",
            test=[1],
            train=[2, 3, 4],
            seed=0,
            smoke=True,
            override={"stage1.iters": 6},
        ),
    )
]
assert all(p.wait() == 0 for p in P)
subprocess.run([sys.executable, S + "/work/merge_parts.py", O, "ssl_x"], check=True)
j = json.load(open(O + "/ssl_x.json"))
z = np.load(O + "/ssl_x.npz")
assert set(j["scores"]) == {
    "stage1",
    "supervised",
    "pl_balanced",
    "pl_prevalence",
    "oracle",
    "pl_threshold",
    "fixmatch",
    "mean_teacher",
} and all(np.isfinite(z[k]).all() for k in j["scores"] if j["scores"][k])
assert j["cfg"]["engine"] == "kernel"
print("PASS: every kind of task runs and writes its files,", round(time.time() - t0), "s")
