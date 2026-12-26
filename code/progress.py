"""progress.py SCRATCH : what is done, running and waiting in the live queue, with the scores of the finished stage-1 and full-label runs. No comparison between methods is printed before all runs of the main analysis exist."""

import sys, json, os, time

S = sys.argv[1]
L = [json.loads(l) for l in open(S + "/work/live_queue.jsonl") if l.strip()]
nm = lambda l: l["task"]["name"] if "task" in l else l.get("name")
log = [l.rstrip("\n") for l in open(S + "/runs/main/queue.log")]
done = {l.split()[2].split("/")[-1]: l for l in log if " done " in l}
bad = [l for l in log if "FAILED" in l]
st = {l.split()[2].split("/")[-1]: l[:8] for l in log if " start " in l}
N = [nm(l) for l in L if nm(l)]
run = [n for n in N if n in st and n not in done and not any("/" + n + " " in b for b in bad)]
print(
    time.strftime("%H:%M:%S"),
    f"| done {len([n for n in N if n in done])} of {len(N)} | running {[(n, st[n]) for n in run]} | failed {len(bad)}",
)
for n in N:
    f = f"{S}/runs/main/{n}.json"
    if os.path.exists(f) and n.startswith(("s1_", "full_")):
        r = json.load(open(f))
        k = next(iter(r["scores"]))
        print(
            "  ",
            n,
            "CPM %.3f AUC %.3f AP %.3f" % (r["scores"][k]["cpm"], r["scores"][k]["auc"], r["scores"][k]["ap"]),
            f"{r['seconds']/60:.0f} min",
        )
