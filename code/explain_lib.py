"""Explanation maps for the nodule logit margin (nodule minus non-nodule) and their scores against radiologist masks. Every map is a non-negative (32,32,32) array: evidence FOR a nodule."""

import numpy as np, torch, torch.nn.functional as F, shap
from captum.attr import IntegratedGradients, Occlusion
from scipy import ndimage as ndi
from nets import fused
from train_kernels.scorer import supported, logits


class Margin(torch.nn.Module):
    def __init__(s, m):
        super().__init__()
        s.m = m

    def forward(s, x):
        z = s.m(x)
        return (z[:, 1] - z[:, 0]).unsqueeze(1)


def gradcam(m, x, layer):
    keep = {}
    h = layer.register_forward_hook(lambda _, i, o: keep.__setitem__("a", o))
    z = m(x)
    h.remove()
    a = keep["a"]
    g = torch.autograd.grad((z[:, 1] - z[:, 0]).sum(), a)[0]
    c = torch.relu((g.mean((2, 3, 4), keepdim=True) * a).sum(1, keepdim=True)).detach()
    return F.interpolate(c, size=x.shape[2:], mode="trilinear", align_corners=False)[0, 0].numpy(), aligned(
        c[0, 0].numpy()
    )


def aligned(c):
    """Enlarge a feature map to 32^3 with the right geometry. A 3-wide filter with stride 2 and padding 1 centres output cell i on input voxel 2i, so after total stride s cell i sits on voxel s*i.
    The usual enlargement (align_corners=False) assumes s*i + (s-1)/2 instead and shifts the map by 3.5 voxels when s = 8.
    """
    s = 32 // c.shape[0]
    t = np.arange(32) / s
    return ndi.map_coordinates(c, np.meshgrid(t, t, t, indexing="ij"), order=1, mode="nearest")


def maps(m, x, background, cfg, seed):
    """x: (1,1,32,32,32) normalised input. background: (n,1,32,32,32) non-nodule cubes for SHAP. air: normalised value of -1000 HU."""
    m.eval()
    f = Margin(m)
    air = (0.0 - cfg["norm_mean"]) / cfg["norm_sd"]
    out = {}
    out["gradcam_usual"], out["gradcam"] = gradcam(m, x, m.blocks[-1])
    out["gradcam_mid"] = gradcam(m, x, m.blocks[2])[1]
    np.random.seed(seed)
    e = shap.GradientExplainer(f, background)
    sv = e.shap_values(x, nsamples=cfg["shap_samples"], rseed=seed)
    out["shap"] = np.maximum(np.asarray(sv).reshape(32, 32, 32), 0)
    ig = IntegratedGradients(lambda y: f(y)[:, 0]).attribute(
        x.requires_grad_(True), baselines=torch.full_like(x, air), n_steps=cfg["ig_steps"], internal_batch_size=16
    )
    x.requires_grad_(False)
    out["ig"] = np.maximum(ig[0, 0].detach().numpy(), 0)
    fm = fused(m)
    fast = (
        (lambda y: (lambda z: z[:, 1] - z[:, 0])(logits(fm, y))) if supported(fm) else (lambda y: f(y)[:, 0])
    )  # occlusion only needs forward passes: the C++ routine for LiteNoduleNet3D, PyTorch for any other network
    with torch.no_grad():
        oc = Occlusion(fast).attribute(
            x,
            sliding_window_shapes=(1, 4, 4, 4),
            strides=(1, 2, 2, 2) if cfg["occ_fine"] else (1, 4, 4, 4),
            baselines=air,
            perturbations_per_eval=64,
        )
    out["occlusion"] = np.maximum(oc[0, 0].numpy(), 0)
    return out


def controls(x, cfg):
    g = np.arange(32) - 15.5
    r2 = g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2
    v = x[0, 0].numpy() * cfg["norm_sd"] + cfg["norm_mean"]
    return {"centre_gaussian": np.exp(-r2 / (2 * cfg["gauss_sigma"] ** 2)), "intensity": np.maximum(v, 0)}


def peak(a):
    """Strongest voxel. Block-wise maps (occlusion) tie over a whole block; take the tied voxel nearest the block's centre instead of its first corner."""
    i = np.argwhere(a == a.max())
    return tuple(i[np.linalg.norm(i - i.mean(0), axis=1).argmin()])


def score(a, mask, cfg):
    """share: part of the map inside the mask; gain: share divided by the mask's share of the cube (1 = chance); hit: strongest voxel within 1 mm of the mask."""
    s = a.sum()
    vf = mask.mean()
    assert 0 < vf < 1 and np.isfinite(a).all() and a.min() >= 0
    if s <= 0:
        return dict(share=np.nan, gain=np.nan, hit=0.0, empty=1.0)
    share = a[mask].sum() / s
    big = ndi.binary_dilation(mask, iterations=1)
    return dict(share=float(share), gain=float(share / vf), hit=float(big[peak(a)]), empty=0.0)
