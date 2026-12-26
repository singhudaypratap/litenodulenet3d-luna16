"""Parameters, multiply-accumulate operations (MACs) and single-thread CPU latency of each network. Run on an idle machine. efficiency.py SCRATCH REPEATS OUT"""

import sys, time, json, platform, numpy as np, torch

S, R, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
sys.path.insert(0, S + "/work")
from nets import *

torch.set_num_threads(1)
torch.set_flush_denormal(True)


def macs(m):
    t = [0]
    hs = []
    for l in m.modules():
        if isinstance(l, nn.Conv3d):
            hs.append(
                l.register_forward_hook(
                    lambda l, i, o: t.__setitem__(
                        0, t[0] + o[0].numel() * l.in_channels // l.groups * int(np.prod(l.kernel_size))
                    )
                )
            )
        if isinstance(l, nn.Linear):
            hs.append(l.register_forward_hook(lambda l, i, o: t.__setitem__(0, t[0] + l.in_features * l.out_features)))
    m.eval()(torch.zeros(1, 1, 32, 32, 32))
    [h.remove() for h in hs]
    return t[0]


def latency(m, B):
    m = fused(m)
    x = torch.randn(B, 1, 32, 32, 32).to(memory_format=torch.channels_last_3d)
    r = []
    with torch.inference_mode():
        for _ in range(5):
            m(x)
        for _ in range(R):
            t = time.perf_counter()
            m(x)
            r.append((time.perf_counter() - t) * 1000 / B)
    return r


def latency_cpp(m):
    """Milliseconds per cube of train_kernels/score.cpp: stored 8-bit cubes in, probabilities out, 64 cubes per call."""
    from train_kernels.scorer import scorer

    f = scorer(fused(m), 0.3, 0.3)
    u = np.random.default_rng(0).integers(0, 256, (64, 32, 32, 32), np.uint8)
    r = []
    [f(u) for _ in range(5)]
    for _ in range(R):
        t = time.perf_counter()
        f(u)
        r.append((time.perf_counter() - t) * 1000 / 64)
    return r


if __name__ == "__main__":
    k = build("lite_x1", 0)
    hand = (
        32**3 * 27 * 8
        + sum(
            [
                16**3 * 27 * 8 + 16**3 * 8 * 16,
                8**3 * 27 * 16 + 8**3 * 16 * 32,
                8**3 * 27 * 32 + 8**3 * 32 * 32,
                4**3 * 27 * 32 + 4**3 * 32 * 64,
                4**3 * 27 * 64 + 4**3 * 64 * 64,
            ]
        )
        + 128
    )
    assert macs(k) == hand, (macs(k), hand)
    print("MAC count matches the hand calculation:", hand)
    out = dict(
        cpu=[l.split(":")[1].strip() for l in open("/proc/cpuinfo") if "model name" in l][0],
        torch=torch.__version__,
        repeats=R,
        nets={},
    )
    for a in ARCH:
        m = build(a, 0)
        b1, b32 = latency(m, 1), latency(m, 32) if a != "resnet18_3d" else latency(m, 8)
        out["nets"][a] = dict(
            params=n_params(m),
            macs=macs(m),
            ms_batch1_median=float(np.median(b1)),
            ms_batch1_q=[float(q) for q in np.percentile(b1, [25, 75])],
            ms_batch_median=float(np.median(b32)),
            mb=n_params(m) * 4 / 1e6,
        )
        print(a, {i: (round(j, 3) if isinstance(j, float) else j) for i, j in out["nets"][a].items()}, flush=True)
    c = latency_cpp(build("lite_x1", 0))
    out["nets"]["lite_x1"].update(
        ms_cpp_median=float(np.median(c)), ms_cpp_q=[float(q) for q in np.percentile(c, [25, 75])]
    )
    print("lite_x1, C++ routine:", round(float(np.median(c)), 3), "ms per cube")
    json.dump(out, open(OUT, "w"), indent=1)
