"""queue_dyn.py SCRATCH TASKFILE NWORKERS LOG : keeps NWORKERS tasks running, one core each. TASKFILE is re-read every second, so tasks can be appended while it runs. Each line is
{"cfg": <config file>, "out": <run folder under runs/>, "task": {...}} or {"cmd": [...], "name": ..., "needs": [files]}. A task that reuses a stage-1 run waits until that run has finished.
The first runnable line in file order starts first. Every start, end and failure is logged. Ends when a line {"end": true} is present and nothing is left.
"""

import sys, os, json, subprocess, time

S, TF, N, LOG = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
env = dict(
    os.environ,
    MALLOC_MMAP_THRESHOLD_="4294967296",
    MALLOC_TRIM_THRESHOLD_="8589934592",
    MALLOC_TOP_PAD_="268435456",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
run, seen, failed = {}, set(), set()
t0 = {}


def say(m):
    open(LOG, "a").write(time.strftime("%H:%M:%S ") + m + "\n")


say(f"queue started with {N} workers")
while True:
    W = f"{S}/runs/WORKERS"
    N = int(open(W).read()) if os.path.exists(W) else N  # the number of workers can be changed while the queue runs
    L = [json.loads(l) for l in open(TF) if l.strip()]
    end = any(l.get("end") for l in L)
    L = [l for l in L if not l.get("end")]
    waiting = 0
    for q, p in list(run.items()):
        if p.poll() is not None:
            del run[q]
            ok = p.returncode == 0
            say(f"{'done  ' if ok else 'FAILED'} {q} [{(time.time()-t0[q])/60:.1f} min]")
            failed |= set() if ok else {q}
            if not ok:
                say("  last lines: " + " | ".join(open(f"{S}/runs/{q}.log").read().strip().splitlines()[-3:])[-500:])
    for l in L:
        q = f"{l['out']}/{l['task']['name'] if 'task' in l else l['name']}"
        if q in seen:
            continue
        need = (
            [f"{S}/runs/{l['out']}/{l['task']['reuse']}.json"]
            if "task" in l and "reuse" in l["task"]
            else [f"{S}/{n}" for n in l.get("needs", [])]
        )
        if not all(os.path.exists(n) for n in need):
            waiting += 1
            continue
        if len(run) >= N:
            waiting += 1
            continue
        os.makedirs(f"{S}/runs/{l['out']}", exist_ok=True)
        cmd = (
            [
                sys.executable,
                f"{S}/work/run_task.py",
                S,
                f"{S}/work/{l['cfg']}",
                f"{S}/runs/{l['out']}",
                json.dumps(l["task"]),
            ]
            if "task" in l
            else [c.replace("$S", S).replace("$PY", sys.executable) for c in l["cmd"]]
        )
        run[q] = subprocess.Popen(
            cmd, stdout=open(f"{S}/runs/{q}.log", "w"), stderr=subprocess.STDOUT, env=env, cwd=S + "/work"
        )
        seen.add(q)
        t0[q] = time.time()
        say(f"start  {q}")
    if end and not run and not waiting:
        break
    if (
        end
        and not run
        and waiting
        and all(
            not all(
                os.path.exists(n)
                for n in (
                    [f"{S}/runs/{l['out']}/{l['task']['reuse']}.json"]
                    if "task" in l and "reuse" in l["task"]
                    else [f"{S}/{n}" for n in l.get("needs", [])]
                )
            )
            for l in L
            if f"{l['out']}/{l['task']['name'] if 'task' in l else l['name']}" not in seen
        )
    ):
        say(f"stopped: {waiting} tasks can never start because a run they need is missing")
        break
    time.sleep(1)
say(f"queue finished: {len(seen)-len(failed)} ok, {len(failed)} failed")
