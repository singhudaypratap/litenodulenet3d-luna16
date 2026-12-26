"""test_scorer.py SCRATCH WEIGHTS... : probabilities of the C++ scorer, OpenVINO and PyTorch (float32), all against PyTorch in double precision, on real candidate cubes; speed of the first two."""

import sys, json, copy, time, numpy as np, torch

S = sys.argv[1]
sys.path.insert(0, S + "/work")
import train_lib as tl
from nets import build, fused
from train_kernels.scorer import scorer

torch.set_num_threads(1)
D = tl.Data(S + "/data")
cfg = json.load(open(S + "/work/config.json"))
h = tl.MARGIN // 2
rng = np.random.default_rng(0)
lo = rng.integers(0, len(D.y) - 200, 14)
idx = np.concatenate([np.arange(a, a + 200) for a in lo] + [np.where(D.y == 1)[0][:200]])
u = np.ascontiguousarray(np.stack([D.X[i][h : h + 32, h : h + 32, h : h + 32] for i in idx]))
worst = 0
for f in sys.argv[2:]:
    m = build("lite_x1", 0)
    m.load_state_dict(next(iter(torch.load(f).values())))
    m.eval()
    md = copy.deepcopy(m).double()
    x = lambda i: ((torch.from_numpy(u[i : i + 100]).double() / 255 - cfg["norm_mean"]) / cfg["norm_sd"]).unsqueeze(1)
    with torch.inference_mode():
        ref = np.concatenate([md(x(i)).softmax(1)[:, 1].numpy() for i in range(0, len(u), 100)])
        pt = np.concatenate(
            [m(tl.to_tensor(u[i : i + 100], cfg)).softmax(1)[:, 1].numpy() for i in range(0, len(u), 100)]
        )
        fm = fused(m)
        a = scorer(fm, cfg["norm_mean"], cfg["norm_sd"])
        b = tl.engine(fm, dict(cfg, engine="openvino", infer_batch=2))
        a(u[:64])
        [b(u[i : i + 2]) for i in range(0, 64, 2)]
        t = time.process_time()
        pa = a(u)
        ta = time.process_time() - t
        t = time.process_time()
        pb = np.concatenate([b(u[i : i + 2]) for i in range(0, len(u), 2)])
        tb = time.process_time() - t
    e = [np.abs(q - ref).max() for q in (pa, pb, pt)]
    worst = max(worst, e[0])
    print(
        f"{f.split('/')[-1]}: largest error C++ {e[0]:.1e}, OpenVINO {e[1]:.1e}, PyTorch {e[2]:.1e}; probabilities {ref.min():.3g} to {ref.max():.3g}; cubes per cpu second: C++ {len(u) / ta:.0f}, OpenVINO {len(u) / tb:.0f}"
    )
print("PASS" if worst < 1e-5 else "FAIL")
sys.exit(worst >= 1e-5)
