"""Shared training code. All conditions use the same cubes, augmentation, optimiser, schedule, weight averaging and scoring.
A method only decides what stage 2 does with the unlabelled scans. No experimental setting has a default here: everything comes from config.json.
"""

import os, json, time, copy, numpy as np, pandas as pd, torch, torch.nn.functional as F
from nets import build, fused

torch.set_num_threads(1)
torch.set_flush_denormal(True)
STORE, NET = 36, 32
MARGIN = STORE - NET  # voxels (= mm)


class Data:
    def __init__(s, d):
        C = pd.read_parquet(f"{d}/candidates.parquet")
        L = pd.read_parquet(f"{d}/scans.parquet")
        s.X = np.memmap(f"{d}/cand36.u8", np.uint8, "r", shape=(len(C), STORE, STORE, STORE))
        s.y = C["class"].to_numpy().astype(np.int64)
        s.scan = C.scan.to_numpy()
        s.excluded = C.excluded.to_numpy()
        s.fold = L.fold.to_numpy()
        s.n_scans = len(L)
        s.fd = os.open(f"{d}/cand36.u8", os.O_RDONLY)

    def fetch(s, idx):
        """Asks the system to read these cubes from the disk now, all at the same time. A hint only: it changes no value."""
        if len(idx) == 0:
            return
        idx = np.sort(idx)
        cut = np.where(np.diff(idx) != 1)[0] + 1
        B = STORE**3
        for a, b in zip(idx[np.r_[0, cut]], idx[np.r_[cut - 1, len(idx) - 1]]):
            os.posix_fadvise(s.fd, int(a) * B, int(b - a + 1) * B, os.POSIX_FADV_WILLNEED)

    def cands(s, scans):
        return np.where(np.isin(s.scan, scans))[0]


def to_tensor(u8, cfg):
    return (
        ((torch.from_numpy(u8).float() / 255 - cfg["norm_mean"]) / cfg["norm_sd"])
        .unsqueeze(1)
        .to(memory_format=torch.channels_last_3d)
    )


def load(D, idx, rng, cfg, strength):
    """strength None: centre crop. 'weak': random shift, cube symmetry, mild intensity change. 'strong': weak + larger contrast change + noise."""
    out = np.empty((len(idx), NET, NET, NET), np.uint8)
    D.fetch(idx)
    for k, i in enumerate(idx):
        if strength is None:
            o = (MARGIN // 2,) * 3
            out[k] = D.X[i][o[0] : o[0] + NET, o[1] : o[1] + NET, o[2] : o[2] + NET]
            continue
        o = rng.integers(0, MARGIN + 1, 3)
        c = D.X[i][o[0] : o[0] + NET, o[1] : o[1] + NET, o[2] : o[2] + NET].transpose(rng.permutation(3))
        f = rng.integers(0, 2, 3)
        out[k] = c[tuple(slice(None, None, -1) if q else slice(None) for q in f)]
    if strength is None:
        return to_tensor(out, cfg)
    a = cfg["aug"][strength]
    n = len(idx)
    g = torch.from_numpy(rng.uniform(1 - a["contrast"], 1 + a["contrast"], n)).float().view(-1, 1, 1, 1)
    b = torch.from_numpy(rng.uniform(-a["brightness"], a["brightness"], n)).float().view(-1, 1, 1, 1)
    x = torch.from_numpy(out).float() / 255
    x = (x - 0.5) * g + 0.5 + b
    if a["noise_sd"] > 0:
        x = x + torch.from_numpy(rng.standard_normal(x.shape, dtype=np.float32)) * a["noise_sd"]
    return ((x.clamp(0, 1) - cfg["norm_mean"]) / cfg["norm_sd"]).unsqueeze(1).to(memory_format=torch.channels_last_3d)


class Cycler:
    """Draws indices without replacement and reshuffles when the pool is used up."""

    def __init__(s, idx, rng):
        assert len(idx) > 0, "empty pool"
        s.idx, s.rng, s.buf = np.asarray(idx), rng, np.empty(0, int)

    def __call__(s, n):
        while len(s.buf) < n:
            s.buf = np.r_[s.buf, s.rng.permutation(s.idx)]
        r, s.buf = s.buf[:n], s.buf[n:]
        return r


class EMA:
    def __init__(s, m, decay):
        s.m, s.d, s.t = copy.deepcopy(m).eval(), decay, 0
        [p.requires_grad_(False) for p in s.m.parameters()]

    @torch.no_grad()
    def update(s, m):
        s.t += 1
        d = min(s.d, (1 + s.t) / (10 + s.t))
        for a, b in zip(s.m.state_dict().values(), m.state_dict().values()):
            a.mul_(d).add_(b, alpha=1 - d) if a.dtype.is_floating_point else a.copy_(b)


def lr_at(t, T, lr, warm):
    return (
        lr * (t + 1) / warm
        if t < warm
        else lr * (0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * (t - warm) / max(1, T - warm))))
    )


def engine(fm, cfg):
    """Scoring function: stored 8-bit cubes (n,32,32,32) -> nodule probability, with the number of cubes to pass per call. The same float32 network in every case, one thread. cfg['engine']:
    'torch', 'openvino', or 'kernel' (train_kernels/score.cpp for LiteNoduleNet3D, OpenVINO for any other network)."""
    if cfg["engine"] == "torch":
        return lambda u: fm(to_tensor(np.ascontiguousarray(u), cfg)).softmax(1)[:, 1].numpy(), 64
    if cfg["engine"] == "kernel":
        from train_kernels.scorer import scorer, supported

        if supported(fm):
            return scorer(fm, cfg["norm_mean"], cfg["norm_sd"]), 64
    assert cfg["engine"] in ("openvino", "kernel"), cfg["engine"]
    import sys, warnings

    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ov"))
    import openvino as ov, openvino.properties as pr, openvino.properties.hint as h
    from openvino.preprocess import PrePostProcessor

    B = cfg["infer_batch"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = ov.convert_model(fm, example_input=torch.zeros(B, 1, NET, NET, NET))
    mod.reshape([B, 1, NET, NET, NET])
    pp = PrePostProcessor(mod)
    pp.input().tensor().set_element_type(ov.Type.u8)
    pp.input().preprocess().convert_element_type(ov.Type.f32).scale(255.0).mean(cfg["norm_mean"]).scale(cfg["norm_sd"])
    mod = pp.build()  # the same normalisation as to_tensor, done inside the engine
    r = (
        ov.Core()
        .compile_model(
            mod,
            "CPU",
            {
                pr.inference_num_threads(): 1,
                pr.num_streams(): 1,
                h.inference_precision(): ov.Type.f32,
                h.enable_cpu_pinning(): False,
            },
        )
        .create_infer_request()
    )
    buf = np.empty((B, 1, NET, NET, NET), np.uint8)

    def run(u):
        n = len(u)
        buf[:n, 0] = u
        buf[n:] = 0
        z = r.infer({0: buf})[0][:n].astype(np.float64)
        return (1 / (1 + np.exp(z[:, 0] - z[:, 1]))).astype(np.float32)

    return run, B  # no core pinning, so that parallel runs do not share a core


def teacher(m, x, cfg):
    """Class probabilities of the weight-averaged network (evaluation mode) for prepared cubes; the same float32 network whichever engine computes it."""
    if cfg["engine"] == "kernel":
        from train_kernels.scorer import class_probabilities, supported

        fm = fused(m)
        if supported(fm):
            return class_probabilities(fm, x)
    return m(x).softmax(1)


def predict(m, D, idx, cfg):
    """Nodule probability for candidates (centre crop, no test-time augmentation). Every call first checks the scoring engine against the trained network on 64 of its candidates."""
    m.eval()
    p = np.empty(len(idx), np.float32)
    run, B = engine(fused(m), cfg)
    h = MARGIN // 2

    def crops(q):
        lo, hi = int(q.min()), int(q.max()) + 1
        raw = D.X[lo:hi][q - lo] if hi - lo < 4 * len(q) else D.X[q]
        return raw[:, h : h + NET, h : h + NET, h : h + NET]

    with torch.inference_mode():
        k = idx[np.unique(np.linspace(0, len(idx) - 1, 64).astype(int))]
        e = np.abs(
            m(load(D, k, None, cfg, None)).softmax(1)[:, 1].numpy()
            - np.concatenate([run(crops(k[i : i + B])) for i in range(0, len(k), B)])
        ).max()
        assert e < 1e-5, f"fast scoring differs from the trained network by {e}"
        A = 512  # cubes asked from the disk ahead of time
        for i in range(0, len(idx), B):
            if i % A < B:
                D.fetch(idx[i + A : i + 2 * A]) if i else D.fetch(idx[: 2 * A])
            p[i : i + B] = run(crops(idx[i : i + B]))
    assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    return p


def select_pseudo(method, p, n_expected, cfg):
    """Positions in the unlabelled pool taken as pseudo-nodules / pseudo-non-nodules, in pool order (so rounding-level score changes cannot reorder training).
    n_expected = nodule rate of the labelled scans x pool size."""
    a, b = _select(method, p, n_expected, cfg)
    return np.sort(a), np.sort(b)


def _select(method, p, n_expected, cfg):
    o = np.argsort(-p, kind="stable")
    N = len(p)
    c = cfg["pseudo"]
    if method == "pl_threshold":
        return np.where(p >= c["tau"])[0], np.where(p <= 1 - c["tau"])[0]
    if method == "pl_balanced":
        k = max(1, round(c["balanced_multiple"] * n_expected))
        return o[:k], o[N - k :]
    if method == "pl_prevalence":
        k = max(1, round(c["q"] * n_expected))
        b = round(c["band"] * n_expected)
        assert b >= k
        return o[:k], o[b:]
    raise ValueError(method)


def train(m, D, method, lab_pos, lab_neg, pool, pseudo, stage, cfg, seed, log):
    """One training stage. stage: dict(iters, lr). Every step sees cfg['batch'] cubes with labels or pseudo-labels, one quarter of them positive."""
    rng = np.random.default_rng(seed)
    T, B = stage["iters"], cfg["batch"]
    ema = EMA(m, cfg["ema_decay"])
    opt = torch.optim.AdamW(m.parameters(), lr=stage["lr"], weight_decay=cfg["weight_decay"])
    m.train()
    t0 = time.time()
    nb = B if method == "supervised" else B // 2
    n_pos = nb // 4
    LP, LN = Cycler(lab_pos, rng), Cycler(lab_neg, rng)
    if pseudo is not None:
        PP, PN = Cycler(pool[pseudo[0]], rng), Cycler(pool[pseudo[1]], rng)
    if method in ("mean_teacher", "fixmatch"):
        U = Cycler(pool, rng)
        nu = cfg["unlab_ratio"] * nb
    hist = []
    draw = lambda: np.r_[LP(n_pos), LN(nb - n_pos)]
    following = draw()
    for t in range(T):
        for g in opt.param_groups:
            g["lr"] = lr_at(t, T, stage["lr"], cfg["warmup"])
        xl = load(D, following, rng, cfg, "weak")
        yl = torch.tensor([1] * n_pos + [0] * (nb - n_pos))

        def ahead():  # all random numbers of this step are drawn: draw the labelled cubes of the next step and let the disk read them while the network trains
            if t + 1 < T:
                i = draw()
                D.fetch(i)
                return i

        if method == "supervised":
            following = ahead()
            loss = F.cross_entropy(m(xl), yl)
            lu = torch.zeros(())
        elif pseudo is not None:  # labelled half + pseudo-labelled half, equal weight
            xu = load(D, np.r_[PP(n_pos), PN(nb - n_pos)], rng, cfg, "weak")
            following = ahead()
            z = m(torch.cat([xl, xu]))
            lu = F.cross_entropy(z[nb:], yl)
            loss = F.cross_entropy(z[:nb], yl) + lu
        else:
            u = U(nu)
            xw = load(D, u, rng, cfg, "weak")
            xs = load(D, u, rng, cfg, "strong" if method == "fixmatch" else "weak")
            following = ahead()
            ramp = float(np.exp(-5 * (1 - min(1, t / (0.4 * T))) ** 2))
            z = m(torch.cat([xl, xs]))
            if method == "mean_teacher":
                with torch.no_grad():
                    q = teacher(ema.m, xw, cfg)
                lu = F.mse_loss(z[nb:].softmax(1), q) * cfg["mt_weight"] * ramp
            else:
                with torch.no_grad():
                    q = teacher(ema.m, xw, cfg)
                c, h = q.max(1)
                lu = (F.cross_entropy(z[nb:], h, reduction="none") * (c >= cfg["fixmatch_tau"])).mean() * cfg[
                    "fixmatch_weight"
                ]
            loss = F.cross_entropy(z[:nb], yl) + lu
        assert torch.isfinite(loss), f"loss diverged at step {t}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        ema.update(m)
        hist.append((loss.item(), lu.item()))
        if log and (t + 1) % 200 == 0:
            print(
                f"    {method} step {t+1}/{T} loss {np.mean([h[0] for h in hist[-100:]]):.4f} (unlabelled part {np.mean([h[1] for h in hist[-100:]]):.4f}) {time.time()-t0:.0f}s",
                flush=True,
            )
    return ema.m, hist
