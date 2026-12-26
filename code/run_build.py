"""Usage: run_build.py SCRATCH SHARD NSHARDS [LIMIT]. Writes cubes for its share of the scans into shared memory-mapped arrays."""

import sys, os, json, time, sqlite3, numpy as np, pandas as pd, torch

S = sys.argv[1]
sys.path.insert(0, S + "/work")
import build_dataset as b

b.COORDS_ARE_XY = True  # verified: contour centroids then fall 0.53 mm (median) from the LUNA16 centres
torch.set_num_threads(1)
OUT = f"{S}/data"


def cube_at(vol, spacing, z_mm, centre_mm, n, fill):
    """n^3 cube on a 1 mm grid whose geometric centre is exactly centre_mm (mm from voxel (0,0,0)). Trilinear, done axis by axis.
    z_mm: true position of every slice (mm from the first), so uneven slice gaps are handled exactly."""
    assert z_mm[0] == 0 and len(z_mm) == vol.shape[0]
    a, inside = vol, []
    for ax in range(3):
        t = centre_mm[ax] + (np.arange(n) - (n - 1) / 2) * b.SPACING_MM
        N = vol.shape[ax]
        p = np.interp(t, z_mm, np.arange(N)) if ax == 0 else t / spacing[ax]
        ok = (t >= 0) & (t <= z_mm[-1]) if ax == 0 else (p >= 0) & (p <= N - 1)
        q = np.clip(p, 0, N - 1)
        i0 = np.minimum(np.floor(q).astype(int), N - 2)
        w = (q - i0).astype(np.float32)
        lo, hi = i0.min(), i0.max() + 2
        a = a[(slice(None),) * ax + (slice(lo, hi),)] if ax == 0 else a
        inside.append(ok)
        inside_idx = (i0 - lo, w) if ax == 0 else (i0, w)
        if ax == 0:  # restrict the other two axes too before interpolating: far less memory traffic
            rng = []
            for k in (1, 2):
                pk = (centre_mm[k] + (np.arange(n) - (n - 1) / 2) * b.SPACING_MM) / spacing[k]
                qk = np.clip(pk, 0, vol.shape[k] - 1)
                l = min(int(np.floor(qk.min())), vol.shape[k] - 2)
                h = min(int(np.floor(qk.max())) + 2, vol.shape[k])
                rng.append((l, h))
            a = a[:, rng[0][0] : rng[0][1], rng[1][0] : rng[1][1]]
        else:
            inside_idx = (i0 - rng[ax - 1][0], w)
        i, w = inside_idx
        sh = [1, 1, 1]
        sh[ax] = n
        w = w.reshape(sh)
        a = np.take(a, i, axis=ax) * (1 - w) + np.take(a, np.minimum(i + 1, a.shape[ax] - 1), axis=ax) * w
    m = inside[0][:, None, None] & inside[1][None, :, None] & inside[2][None, None, :]
    return np.where(m, a, fill).astype(np.float32), float(m.mean())


def self_test():
    """The interpolator must reproduce a linear field exactly, whatever the spacing."""
    sp = np.array([2.5, 0.7, 0.62])
    g = np.meshgrid(*[np.arange(n) * s for n, s in zip((40, 160, 170), sp)], indexing="ij")
    v = (2 * g[0] - 3 * g[1] + 0.5 * g[2] + 7).astype(np.float32)
    c = np.array([47.3, 55.1, 51.9])
    q, f = cube_at(v, sp, np.arange(40) * 2.5, c, 36, 0.0)
    o = np.arange(36) - 17.5
    e = 2 * (c[0] + o)[:, None, None] - 3 * (c[1] + o)[None, :, None] + 0.5 * (c[2] + o)[None, None, :] + 7
    assert f == 1.0 and np.abs(q - e).max() < 1e-3, np.abs(q - e).max()
    zu = np.cumsum(np.r_[0, np.random.default_rng(0).uniform(0.5, 2.5, 59)])
    g = np.meshgrid(zu, np.arange(160) * 0.7, np.arange(170) * 0.62, indexing="ij")  # uneven slices
    q, f = cube_at((2 * g[0] - 3 * g[1] + 0.5 * g[2] + 7).astype(np.float32), sp, zu, c, 36, 0.0)
    assert f == 1.0 and np.abs(q - e).max() < 1e-3, np.abs(q - e).max()


def process(r):
    t0 = time.time()
    ds = b.fetch_series(http, r.uuid, r.n_files)
    t1 = time.time()
    vol, sp, og, z, info = b.load_scan(ds)
    del ds
    c = C.iloc[r.first : r.first + r.count]
    assert (c.scan == r.scan).all()
    W = c[["coordZ", "coordY", "coordX"]].to_numpy(float) - og
    frac = []
    zr = z - z[0]
    ext = np.array([zr[-1], (vol.shape[1] - 1) * sp[1], (vol.shape[2] - 1) * sp[2]])
    assert ((W > -1) & (W < ext + 1)).all(), f"candidate outside scan {r.uid}"
    for i, w in enumerate(W):
        q, f = cube_at(vol, sp, zr, w, b.CUBE, b.HU_MIN)
        X[r.first + i] = b.to_u8(q)
        frac.append(f)
    pos = c[c["class"] == 1]
    rec = []
    if len(pos):
        R = b.reader_masks(db, r.uid, z, vol.shape, info)
        RC = (
            np.array(
                [[np.interp(m["centre"][0], np.arange(len(z)), z), *(og[1:] + m["centre"][1:] * sp[1:])] for m in R]
            )
            if R
            else np.zeros((0, 3))
        )
        for p in pos.itertuples():
            n = A.loc[p.nodule]
            nc = np.array([n.coordZ, n.coordY, n.coordX])
            near = np.where(np.linalg.norm(RC - nc, axis=1) <= max(n.diameter_mm / 2, 3.0))[0] if len(RC) else []
            w = np.array([p.coordZ, p.coordY, p.coordX]) - og
            q, _ = cube_at(vol, sp, zr, w, b.POS_CUBE, b.HU_MIN)
            X48[p.pos_index] = b.to_u8(q)
            acc = np.zeros((b.POS_CUBE,) * 3, np.float32)
            if len(near):
                ks = sorted({k for j in near for k in R[j]["planes"]})
                lo, hi = max(ks[0] - 1, 0), min(ks[-1] + 2, vol.shape[0])
                mv = np.zeros((hi - lo,) + vol.shape[1:], np.float32)
                for j in near:
                    for k, f in R[j]["planes"].items():
                        mv[k - lo] += f
                assert hi - lo >= 2
                acc, _ = cube_at(mv / len(near), sp, zr[lo:hi] - zr[lo], w - np.array([zr[lo], 0, 0]), b.POS_CUBE, 0.0)
            M48[p.pos_index] = np.round(np.clip(acc, 0, 1) * 255).astype(np.uint8)
            rec.append(
                dict(
                    pos_index=int(p.pos_index),
                    nodule=int(p.nodule),
                    n_reader_masks=int(len(near)),
                    centroid_offset_mm=float(np.linalg.norm(RC[near].mean(0) - nc)) if len(near) else None,
                    ratings=[R[j]["ratings"] for j in near],
                    mask_voxels=int((acc >= 0.5).sum()),
                )
            )
    with open(log, "a") as fh:
        fh.write(
            json.dumps(
                dict(
                    scan=int(r.scan),
                    uid=r.uid,
                    spacing=sp.tolist(),
                    shape=list(vol.shape),
                    min_inside=min(frac),
                    positives=rec,
                    t_dl=round(t1 - t0, 2),
                    t_total=round(time.time() - t0, 2),
                    **info,
                )
            )
            + "\n"
        )


if __name__ == "__main__":
    self_test()
    shard, nsh = int(sys.argv[2]), int(sys.argv[3])
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    C = pd.read_parquet(f"{OUT}/candidates.parquet")
    A = pd.read_parquet(f"{OUT}/nodules.parquet")
    L = pd.read_parquet(f"{OUT}/scans.parquet")
    N, P = len(C), int((C["class"] == 1).sum())
    mm = lambda f, sh: np.memmap(f"{OUT}/{f}", np.uint8, "r+", shape=sh)
    X = mm("cand36.u8", (N,) + (b.CUBE,) * 3)
    X48 = mm("pos48.u8", (P,) + (b.POS_CUBE,) * 3)
    M48 = mm("mask48.u8", (P,) + (b.POS_CUBE,) * 3)
    log = f"{OUT}/log_{shard}.jsonl"
    done = {json.loads(l)["scan"] for l in open(log)} if os.path.exists(log) else set()
    db = sqlite3.connect(f"file:{S}/lists/pylidc_db/pylidc/pylidc.sqlite?mode=ro", uri=True)
    http = b.make_http()
    todo = L[L.shard % nsh == shard]
    todo = todo.head(limit) if limit else todo
    for r in todo.itertuples():
        if r.scan in done:
            continue
        try:
            process(r)
        except AssertionError as e:  # recorded, never hidden: every scan must end up either in the log or in this list
            open(f"{OUT}/problems_{shard}.jsonl", "a").write(
                json.dumps(dict(scan=int(r.scan), uid=r.uid, error=str(e))) + "\n"
            )
            print("PROBLEM", r.scan, e, flush=True)
    X.flush()
    X48.flush()
    M48.flush()
    print("shard", shard, "finished", flush=True)
