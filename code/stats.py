"""Fast FROC scoring under scan weights, paired bootstrap over patients, Holm correction."""

import numpy as np
from froc import RATES


class Fast:
    """Sorts the scores once, then gives sensitivities for any scan weights. Same rules as froc.Scorer.sens (tested in test_stats.py)."""

    def __init__(s, sc, p, scans, keep=60):
        inside = np.zeros(sc.n_scans_all, bool)
        inside[scans] = True
        best = sc.nodule_scores(p)
        s.nod_scan = sc.nod_scan_all[inside[sc.nod_scan_all]]
        det = np.isfinite(best) & inside[sc.nod_scan_all]
        f = np.where(sc.is_fp & inside[sc.cscan])[0]
        k = min(len(f), keep * len(scans))
        f = f[np.argpartition(-p[f], k - 1)[:k]] if k < len(f) else f
        v = np.r_[best[det], p[f]]
        tp = np.r_[np.ones(det.sum()), np.zeros(len(f))]
        w = np.r_[sc.nod_scan_all[det], sc.cscan[f]]
        o = np.argsort(-v, kind="stable")
        s.tp, s.scan, s.scans = tp[o], w[o], np.asarray(scans)
        s.last = np.r_[np.where(np.diff(v[o]))[0], len(v) - 1]

    def sens(s, W=None, rates=RATES):
        if W is None:
            W = np.zeros(max(s.scans.max(), s.scan.max()) + 1)
            W[s.scans] = 1
        w = W[s.scan]
        fp = np.cumsum(w * (1 - s.tp))[s.last] / W[s.scans].sum()
        se = np.cumsum(w * s.tp)[s.last] / W[s.nod_scan].sum()
        assert fp[-1] > rates.max()
        return np.interp(rates, np.r_[0, fp], np.r_[0, se])

    def cpm(s, W=None):
        return s.sens(W).mean()


def patient_weights(sc, scans, B, seed):
    """B bootstrap draws of patients with replacement; every scan of a patient gets that patient's count. Rows: draws, columns: all scans."""
    pid = sc.pid[scans]
    u = np.unique(pid)
    rng = np.random.default_rng(seed)
    W = np.zeros((B, sc.n_scans_all))
    for b in range(B):
        c = np.bincount(rng.choice(u, len(u)), minlength=sc.pid.max() + 1)
        W[b, scans] = c[pid]
    return W


def summary(obs, boot):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    B = len(boot)
    return dict(
        est=float(obs),
        lo=float(lo),
        hi=float(hi),
        p=float(min(1, 2 * (1 + min((boot <= 0).sum(), (boot >= 0).sum())) / (B + 1))),
    )


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    a = np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p))))
    r = np.empty(len(p))
    r[o] = np.minimum(a, 1)
    return r
