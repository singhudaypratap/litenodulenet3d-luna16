#!/bin/bash
# enqueue_all.sh SCRATCH PART... : writes and queues the named parts of the main study, in the given order (audit = explanation audit and Grad-CAM check, one task per fold).
set -euo pipefail; S=$1; shift; PY=$S/mm/root/envs/ct/bin/python; cd $S/work
for p in "$@"; do
  if [ $p = audit ]; then $PY - $S <<'PYEOF'
import sys, json; S = sys.argv[1]; M = json.load(open(S + "/work/design.json"))["main"]
with open(S + "/work/live_queue.jsonl", "a") as f:
    for k in range(5):
        f.write(json.dumps(dict(out="main", name=f"audit_f{k}", needs=[f"runs/main/full_lite_x1_f{k}.json", f"runs/main/ssl{M}_d0_f{k}.partA.json"], cmd=["$PY", "$S/work/audit.py", "$S", "$S/runs/main", "$S/results", str(k), "$S/work/design.json"])) + "\n")
        f.write(json.dumps(dict(out="main", name=f"cam_f{k}", needs=[f"runs/main/full_lite_x1_f{k}.json"], cmd=["$PY", "$S/work/check_cam.py", "$S", f"$S/runs/main/full_lite_x1_f{k}.pt", "full", str(k), f"$S/results/cam_f{k}.json"])) + "\n")
print("queued 10 audit")
PYEOF
  else $PY make_main_tasks.py $S $p; $PY enqueue.py $S $p config.json main; fi
done
