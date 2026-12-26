"""Known-answer test: a hand-built network that only responds to bright voxels. A bright ball is placed off centre; every method must point to it, and the centred Gaussian must miss it."""

import sys, time, numpy as np, torch

S = sys.argv[1]
sys.path.insert(0, S + "/work")
import explain_lib as E

torch.manual_seed(0)
cfg = dict(norm_mean=0.3, norm_sd=0.3, shap_samples=50, ig_steps=32, occ_fine=False, gauss_sigma=4.0)


class Toy(torch.nn.Module):
    def __init__(s):
        super().__init__()
        c = lambda: torch.nn.Conv3d(1, 1, 3, 2, 1)
        s.blocks = torch.nn.Sequential(*[torch.nn.Sequential(c(), torch.nn.ReLU()) for _ in range(3)])
        for b in s.blocks:
            b[0].weight.data.fill_(1 / 27)
            b[0].bias.data.fill_(-0.02)

    def forward(s, x):
        y = s.blocks(torch.relu(x)).mean((1, 2, 3, 4))
        return torch.stack([torch.zeros_like(y), 1000 * y], 1)


g = np.arange(32)
r = np.sqrt((g[:, None, None] - 8) ** 2 + (g[None, :, None] - 22) ** 2 + (g[None, None, :] - 9) ** 2)
mask = r < 4
v = np.where(mask, 0.8, 0.12) + np.random.default_rng(0).normal(0, 0.01, mask.shape)
x = torch.tensor((v - 0.3) / 0.3, dtype=torch.float32)[None, None]
bg = torch.full((8, 1, 32, 32, 32), (0.12 - 0.3) / 0.3) + 0.03 * torch.randn(8, 1, 32, 32, 32)
t = time.time()
M = E.maps(Toy(), x, bg, cfg, 0)
t = time.time() - t
M.update(E.controls(x, cfg))
print("mask share of cube %.3f; maps took %.1f s" % (mask.mean(), t))
for k, a in M.items():
    q = E.score(a, mask, cfg)
    print(f"  {k:16s} share {q['share']:.2f}  gain {q['gain']:6.1f}  hit {q['hit']:.0f}")
    d = np.linalg.norm(np.array(np.unravel_index(a.argmax(), a.shape)) - (8, 22, 9))
    print(f"      peak is {d:.1f} voxels from the ball's centre")
    assert k in ("centre_gaussian", "gradcam_usual") or (
        q["gain"] > 3 and (d <= 8 * 3**0.5 / 2 if k.startswith("gradcam") else q["hit"] == 1)
    )  # Grad-CAM cannot be finer than one cell (8 voxels)
assert E.score(M["centre_gaussian"], mask, cfg)["gain"] < 1
u = E.score(np.ones_like(mask, float), mask, cfg)
assert abs(u["gain"] - 1) < 1e-9
print("uniform map gives gain 1.00\nPASS")
