"""test_engine.py SCRATCH WEIGHTS KEY FOLD N OUT : the fast scoring engines (train_kernels/score.cpp and OpenVINO, float32) must give the same probabilities as PyTorch on N real candidates of FOLD. Also measures the cost per cube on one core."""

import sys, time, json, numpy as np, torch

S, WF, KEY, FOLD, N, OUT = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
sys.path.insert(0, S + "/work")
import train_lib as tl
from nets import build

cfg = json.load(open(S + "/work/config.json"))
D = tl.Data(S + "/data")
m = build("lite_x1", 0)
m.load_state_dict(torch.load(WF)[KEY])
I = D.cands(np.where(D.fold == FOLD)[0])
I = I[np.unique(np.linspace(0, len(I) - 1, N).astype(int))]
P, T = {}, {}
for e in ("torch", "openvino", "kernel"):
    t = time.process_time()
    P[e] = tl.predict(m, D, I, dict(cfg, engine=e))
    T[e] = (time.process_time() - t) / len(I) * 1000
d = max(float(np.abs(P["torch"] - P[e]).max()) for e in ("openvino", "kernel"))
json.dump(dict(candidates=len(I), largest_difference=d, ms_cpu_per_cube=T), open(OUT, "w"), indent=1)
print(
    len(I),
    "candidates | largest difference in probability",
    d,
    "| ms CPU per cube",
    {k: round(v, 2) for k, v in T.items()},
)
assert d < 1e-5
print("PASS")
