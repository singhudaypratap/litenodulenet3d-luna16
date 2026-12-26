"""decide.py SCRATCH : applies the decision rules of protocol amendment 3 to the finished tuning runs (inner split: train folds 2-4, validate fold 1) and writes design.json and the stage-2 settings of config.json.
Rule a: stage 1 keeps 2000 steps unless 4000 steps gain more than 0.03 CPM. Rule b (each share at the stage-1 length chosen by rule a, where that pilot exists): the main share is the largest of 2.5, 5 and 10 % at which the supervised pilot network lies at least 0.05 CPM below the best supervised pilot network; if none, 2.5 %.
Rule c: the stage-2 rate (0.01 or 0.003) with the higher mean CPM over all stage-2 methods, reference included, ceiling left out; 600 steps.
"""

import sys, json, os

S = sys.argv[1]


def save(o, f):
    json.dump(o, open(f + ".tmp", "w"), indent=1)
    os.replace(f + ".tmp", f)  # in one step: a queue may read the file at any moment


P = S + "/runs/pilot/"
cpm = lambda n, t="stage1": json.load(open(f"{P}{n}.json"))["scores"][t]["cpm"]
sup = {"2.5": cpm("p1_f2.5_it2000_lr0.01"), "5": cpm("p1_f5_it2000_lr0.01"), "10": cpm("p1_f10_it2000_lr0.01")}
long10 = cpm("p1_f10_it4000_lr0.01")
full = [f for f in os.listdir(P) if f.startswith("p1_full") and f.endswith(".json")]
assert len(full) == 1, full
allv = {
    **{f"{k}%, 2000 steps": v for k, v in sup.items()},
    "10%, 4000 steps": long10,
    "100%, 2000 steps": json.load(open(P + full[0]))["scores"]["full"]["cpm"],
}
print({k: round(v, 4) for k, v in allv.items()})
gain = long10 - sup["10"]
a = gain > 0.03
print(f"rule a: 4000 steps change the CPM by {gain:+.3f} -> stage 1 {'uses 4000' if a else 'keeps 2000'} steps")
best = max(allv.values())
at = dict(sup, **({"10": long10} if a else {}))
ok = [k for k in ("10", "5", "2.5") if best - at[k] >= 0.05]
main = ok[0] if ok else "2.5"
print(f"rule b: best supervised pilot {best:.3f}; shares at least 0.05 below it: {ok} -> main share {main}%")
num = lambda s: float(s) if "." in s else int(s)
d = dict(main=num(main), main_draws=[0, 1], side={k: [0] for k in ("2.5", "5", "10") if k != main})
f = S + "/work/design.json"
save(d, f)
print("design.json:", d)
c = json.load(open(S + "/work/config.json"))
c["stage1"]["iters"] = 4000 if a else 2000
M = dict(A=["supervised", "pl_balanced", "pl_prevalence"], B=["mean_teacher", "fixmatch"])
have = all(os.path.exists(f"{P}p2_lr{l}_{q}.json") for l in ("0.01", "0.003") for q in "AB")
if have:
    m = {l: {t: cpm(f"p2_lr{l}_{q}", t) for q in "AB" for t in M[q]} for l in ("0.01", "0.003")}
    mean = {l: sum(v.values()) / len(v) for l, v in m.items()}
    print({l: {k: round(x, 3) for k, x in v.items()} for l, v in m.items()})
    l = max(mean, key=mean.get)
    print("rule c: mean CPM", {k: round(v, 4) for k, v in mean.items()}, "-> stage-2 rate", l)
    c["stage2"] = dict(iters=600, lr=float(l))
else:
    print("rule c: stage-2 pilots not finished; stage 2 stays unset")
save(c, S + "/work/config.json")
