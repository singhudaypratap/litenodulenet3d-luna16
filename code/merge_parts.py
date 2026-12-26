"""merge_parts.py RUNS NAME : joins NAME.partA, NAME.partB ... (stage-2 methods of one run, trained in separate processes) into NAME.json and NAME.npz. The parts must share test candidates, labels and stage-1 network."""

import sys, os, glob, json, numpy as np

R, name = sys.argv[1:3]
P = sorted(glob.glob(f"{R}/{name}.part*.json"))
assert len(P) >= 2, P
J = [json.load(open(p)) for p in P]
Z = [np.load(p[:-5] + ".npz") for p in P]
assert all(np.array_equal(Z[0]["idx"], z["idx"]) for z in Z)
assert all(
    j["diag"]["labels"] == J[0]["diag"]["labels"]
    and j["cfg"] == J[0]["cfg"]
    and j["task"]["reuse"] == J[0]["task"]["reuse"]
    for j in J
)
out = dict(J[0], scores={}, diag={}, parts=[os.path.basename(p) for p in P])
arr = {"idx": Z[0]["idx"]}
for j, z in zip(J, Z):
    for k, v in j["scores"].items():
        if k == "stage1" and k in out["scores"]:
            assert np.array_equal(arr[k], z[k])
            continue
        assert k not in out["scores"], k
        out["scores"][k] = v
        arr[k] = z[k] if v is not None else np.zeros(0)
    out["diag"].update(j["diag"])
np.savez(f"{R}/{name}.npz", **arr)
json.dump(out, open(f"{R}/{name}.json", "w"))
print(name, list(out["scores"]))
