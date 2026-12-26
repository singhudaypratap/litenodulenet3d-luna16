"""enqueue.py SCRATCH PART CFG OUT : appends the tasks of tasks_PART.jsonl to the live queue file."""

import sys, json

S, PART, CFG, OUT = sys.argv[1:5]
T = [json.loads(l) for l in open(f"{S}/work/tasks_{PART}.jsonl") if l.strip()]
with open(S + "/work/live_queue.jsonl", "a") as f:
    f.write("".join(json.dumps(dict(cfg=CFG, out=OUT, task=t)) + "\n" for t in T))
print("queued", len(T), PART)
