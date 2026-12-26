"""make_main_tasks.py SCRATCH PART : writes the task list of one part of the main study to tasks_PART.jsonl.
PART: s1_main | s2_main | ablation | s1_side | s2_side | full | standard | wide. Label shares and draws come from design.json, training settings from config.json; nothing is chosen here.
"""

import sys, json

S, PART = sys.argv[1:3]
F = range(5)
rest = lambda f: [g for g in F if g != f]
cfg = json.load(open(S + "/work/config.json"))
des = json.load(open(S + "/work/design.json"))
MAIN, MD, SIDE = str(des["main"]), des["main_draws"], des["side"]
A = ["supervised", "pl_balanced", "pl_prevalence", "oracle"]
Bm = ["pl_threshold", "fixmatch", "mean_teacher"]
ABL = [
    "pl_balanced@balanced_multiple=0.5",
    "pl_prevalence@q=1.0",
    "pl_balanced@balanced_multiple=2",
    "pl_balanced@balanced_multiple=4",
]
ssl = lambda name, pct, d, f, methods, **k: dict(
    kind="ssl", name=name, frac=float(pct) / 100, draw=d, test=[f], train=rest(f), methods=methods, **k
)
full = lambda a: [
    dict(
        kind="full",
        name=f"full_{a}_f{f}",
        arch=a,
        test=[f],
        train=rest(f),
        seed=0,
        override={"stage1.iters": cfg["full"]["iters"], "stage1.lr": cfg["full"]["lr"]},
    )
    for f in F
]
s1 = lambda pct, draws: [ssl(f"s1_{pct}_d{d}_f{f}", pct, d, f, [], pool=True) for d in draws for f in F]
need = lambda pct, d, f: dict(reuse=f"s1_{pct}_d{d}_f{f}")
if PART.startswith(("s2", "abl")):
    assert cfg["stage2"]["iters"] and cfg["stage2"]["lr"], "set stage2 in config.json first"
T = {
    "s1_main": lambda: s1(MAIN, MD),
    "s1_side": lambda: [t for q, dr in SIDE.items() for t in s1(q, dr)],
    "s2_main": lambda: [
        ssl(f"ssl{MAIN}_d{d}_f{f}.part{p}", MAIN, d, f, m, carry_stage1=True, **need(MAIN, d, f))
        for d in MD
        for f in F
        for p, m in (("A", A), ("B", Bm))
    ],
    "s2_side": lambda: [
        ssl(f"ssl{q}_d{d}_f{f}", q, d, f, A, carry_stage1=True, **need(q, d, f))
        for q, dr in SIDE.items()
        for d in dr
        for f in F
    ],
    "ablation": lambda: [ssl(f"abl{MAIN}_d0_f{f}", MAIN, 0, f, ABL, **need(MAIN, 0, f)) for f in F],
    "full": lambda: full("lite_x1"),
    "standard": lambda: full("standard_x1"),
    "wide": lambda: full("lite_x2"),
}[PART]()
open(f"{S}/work/tasks_{PART}.jsonl", "w").write("\n".join(map(json.dumps, T)) + "\n")
print(PART, len(T), "tasks:", T[0]["name"], "...", T[-1]["name"])
