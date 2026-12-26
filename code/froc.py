"""LUNA16 free-response scoring (same rules as the official script), vectorised, with bootstrap over patients."""

import numpy as np, pandas as pd

RATES = np.array(
    [0.125, 0.25, 0.5, 1, 2, 4, 8]
)  # false positives per scan; CPM = mean sensitivity at these seven points


class Scorer:
    def __init__(s, data_dir):
        C = pd.read_parquet(f"{data_dir}/candidates.parquet")
        A = pd.read_parquet(f"{data_dir}/nodules.parquet")
        L = pd.read_parquet(f"{data_dir}/scans.parquet")
        H = np.load(f"{data_dir}/hits.npy")
        s.nod_id, s.hit_cand = H[:, 0], H[:, 1]
        s.nod_scan_all = A.scan.to_numpy()
        s.cscan = C.scan.to_numpy()
        s.label = C["class"].to_numpy()
        s.is_fp = (C.hit.to_numpy() < 0) & ~C.excluded.to_numpy()
        s.valid = s.is_fp | (s.label == 1)
        s.n_scans_all = len(L)
        s.pid = pd.factorize(L.PatientID)[0]
        s.fold = L.fold.to_numpy()
        s.nod_diam = A.diameter_mm.to_numpy()

    def nodule_scores(s, p):
        """Best score among the candidates that hit each nodule; nodules without any candidate are absent (they only lower the ceiling)."""
        best = np.full(len(s.nod_scan_all), -np.inf)
        np.maximum.at(best, s.nod_id, p[s.hit_cand])
        return best

    def sens(s, p, scans, w=None, rates=RATES):
        """Sensitivity at the given FP rates for the listed scans. w: integer weight per scan (bootstrap); None = 1."""
        W = np.zeros(s.n_scans_all)
        W[scans] = 1 if w is None else w
        best = s.nodule_scores(p)
        nw = W[s.nod_scan_all]
        det = np.isfinite(best) & (nw > 0)
        f = s.is_fp & (W[s.cscan] > 0)
        fs, fw = p[f], W[s.cscan[f]]
        k = int(min(len(fs), 60 * len(scans)))
        # only the highest-scoring false positives matter below 8 per scan
        if k < len(fs):
            t = np.argpartition(-fs, k - 1)[:k]
            fs, fw = fs[t], fw[t]
        sc = np.r_[best[det], fs]
        tp = np.r_[nw[det], np.zeros(len(fs))]
        fp = np.r_[np.zeros(det.sum()), fw]
        o = np.argsort(-sc, kind="stable")
        sc = sc[o]
        last = np.r_[np.where(np.diff(sc))[0], len(sc) - 1]
        x = np.r_[0, np.cumsum(fp[o])[last]] / W.sum()
        y = np.r_[0, np.cumsum(tp[o])[last]] / nw.sum()
        assert x[-1] > rates.max()
        return np.interp(rates, x, y)

    def cpm(s, p, scans, w=None):
        return s.sens(p, scans, w).mean()
