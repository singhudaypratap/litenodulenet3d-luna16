"""Build the LUNA16 candidate-cube dataset from the original LIDC-IDRI DICOM files (Imaging Data Commons bucket).

Coordinates: world = DICOM patient coordinates in mm (LPS), the frame used by the LUNA16 lists.
Arrays are indexed (z, y, x) with z increasing towards the head, y and x increasing with the patient axes.
Any unexpected property of a scan raises an error; nothing is skipped silently.
"""

import sys, os, io, re, json, time, sqlite3, hashlib
import numpy as np, pandas as pd, pydicom, torch, urllib3
from concurrent.futures import ThreadPoolExecutor
from skimage.draw import polygon2mask

SPACING_MM = 1.0  # isotropic grid
CUBE = 36  # stored cube edge: 32-voxel network input + 2 voxels margin on each side
POS_CUBE = 48  # larger cube for true nodules (off-centre tests need +-8 voxels)
HU_MIN, HU_MAX = -1000.0, 400.0  # lung window, stored as uint8
BUCKET = "https://idc-open-data.s3.amazonaws.com"
N_THREADS_DL = 16


def make_http():
    kw = dict(
        maxsize=N_THREADS_DL,
        ca_certs=os.environ.get("SSL_CERT_FILE"),  # None: the system certificates
        retries=urllib3.Retry(8, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504]),
        timeout=60,
    )
    px = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    return urllib3.ProxyManager(px, **kw) if px else urllib3.PoolManager(**kw)


def fetch_series(http, uid, n_expected):
    r = http.request("GET", f"{BUCKET}/?list-type=2&prefix={uid}/")
    assert r.status == 200, r.status
    keys = re.findall(r"<Key>([^<]+\.dcm)</Key>", r.data.decode())
    assert len(keys) == n_expected, f"{uid}: {len(keys)} files listed, index says {n_expected}"

    def get(k):
        q = http.request("GET", f"{BUCKET}/{k}")
        assert q.status == 200, (k, q.status)
        return q.data

    with ThreadPoolExecutor(N_THREADS_DL) as ex:
        return [pydicom.dcmread(io.BytesIO(b)) for b in ex.map(get, keys)]


def load_scan(ds):
    """Return HU volume (z,y,x) float32, spacing (dz,dy,dx) mm, origin (z,y,x) mm of voxel (0,0,0), info. Axes follow +z,+y,+x."""
    o = np.array(ds[0].ImageOrientationPatient, float)
    row, col = o[:3], o[3:]
    assert np.allclose(np.abs(row), [1, 0, 0], atol=1e-3) and np.allclose(
        np.abs(col), [0, 1, 0], atol=1e-3
    ), f"oblique scan {o}"
    for d in ds:
        assert np.allclose(np.array(d.ImageOrientationPatient, float), o, atol=1e-4) and (d.Rows, d.Columns) == (
            ds[0].Rows,
            ds[0].Columns,
        )
        assert np.allclose(np.array(d.PixelSpacing, float), np.array(ds[0].PixelSpacing, float), atol=1e-5)
        assert np.allclose(
            np.array(d.ImagePositionPatient[:2], float), np.array(ds[0].ImagePositionPatient[:2], float), atol=1e-2
        )
    ds = sorted(ds, key=lambda d: float(d.ImagePositionPatient[2]))
    z = np.array([float(d.ImagePositionPatient[2]) for d in ds])
    dz = np.diff(z)
    assert (
        dz.min() > 0
    ), "duplicate slice position"  # uneven gaps are allowed: interpolation uses the true slice positions
    vol = np.stack([d.pixel_array.astype(np.float32) * float(d.RescaleSlope) + float(d.RescaleIntercept) for d in ds])
    dy, dx = float(ds[0].PixelSpacing[0]), float(ds[0].PixelSpacing[1])
    ox, oy = float(ds[0].ImagePositionPatient[0]), float(ds[0].ImagePositionPatient[1])
    fx, fy = row[0] < 0, col[1] < 0
    if fx:
        vol = vol[:, :, ::-1]
        ox -= (vol.shape[2] - 1) * dx
    if fy:
        vol = vol[:, ::-1, :]
        oy -= (vol.shape[1] - 1) * dy
    g = lambda k: str(getattr(ds[0], k, ""))
    info = dict(
        manufacturer=g("Manufacturer"),
        model=g("ManufacturerModelName"),
        kernel=g("ConvolutionKernel"),
        kvp=g("KVP"),
        slice_thickness=g("SliceThickness"),
        contrast=g("ContrastBolusAgent"),
        sex=g("PatientSex"),
        age=g("PatientAge"),
        flip_x=bool(fx),
        flip_y=bool(fy),
        n_slices=len(ds),
        z_uneven_mm=float(dz.max() - dz.min()),
    )
    return np.ascontiguousarray(vol), np.array([dz.mean(), dy, dx]), np.array([z[0], oy, ox]), z, info


def resample(vol, spacing):
    """Separable linear interpolation onto a 1 mm grid that starts at voxel (0,0,0). Exact spacing, no size rounding."""
    t = torch.from_numpy(vol)
    for ax in (2, 1, 0):
        n = t.shape[ax]
        m = int(np.floor((n - 1) * spacing[ax] / SPACING_MM)) + 1
        p = torch.arange(m, dtype=torch.float64) * SPACING_MM / spacing[ax]
        i0 = p.floor().long().clamp(max=n - 2)
        w = (p - i0).float()
        sh = [1, 1, 1]
        sh[ax] = m
        t = torch.lerp(t.index_select(ax, i0), t.index_select(ax, i0 + 1), w.view(sh))
    return t.numpy()


def to_u8(v):
    return np.round((np.clip(v, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN) * 255).astype(np.uint8)


def crop(a, c, n):
    """n^3 cube whose centre voxel index is c (covers c-n/2 .. c+n/2-1); outside the volume it is filled with 0 (= air)."""
    out = np.zeros((n,) * 3, a.dtype)
    lo = np.asarray(c) - n // 2
    s = np.maximum(lo, 0)
    e = np.minimum(lo + n, a.shape)
    assert (e > s).all(), "cube entirely outside the scan"
    out[tuple(slice(s[i] - lo[i], e[i] - lo[i]) for i in range(3))] = a[tuple(slice(s[i], e[i]) for i in range(3))]
    return out


def reader_masks(db, series, z, shape, info):
    """One boolean mask per radiologist annotation, on the original grid. LIDC contours run just OUTSIDE the nodule, so contour pixels are excluded."""
    sid = db.execute("select id from scans where series_instance_uid=?", (series,)).fetchone()
    assert sid, series
    out = []
    for r in db.execute(
        "select id,subtlety,internalStructure,calcification,sphericity,margin,lobulation,spiculation,texture,malignancy from annotations where scan_id=?",
        sid,
    ):
        m = {}
        for inc, zp, co in db.execute(
            "select inclusion,image_z_position,coords from contours where annotation_id=? order by inclusion desc",
            (r[0],),
        ):
            k = int(np.argmin(np.abs(z - zp)))
            assert abs(z[k] - zp) < 0.5, (zp, z[k])
            p = np.array([q.split(",") for q in co.split("\n")], int)
            rc = p[:, ::-1] if COORDS_ARE_XY else p
            if info["flip_x"]:
                rc = np.c_[rc[:, 0], shape[2] - 1 - rc[:, 1]]
            if info["flip_y"]:
                rc = np.c_[shape[1] - 1 - rc[:, 0], rc[:, 1]]
            f = polygon2mask(shape[1:], rc) if len(rc) > 2 else np.zeros(shape[1:], bool)
            if inc:
                f[rc[:, 0], rc[:, 1]] = False
                m[k] = m.get(k, np.zeros(shape[1:], bool)) | f
            else:
                f[rc[:, 0], rc[:, 1]] = True
                m[k] = m.get(k, np.zeros(shape[1:], bool)) & ~f
            m.setdefault("_c", []).append((k, *rc.mean(0)))
        out.append(
            dict(
                ann=r[0],
                ratings=r[1:],
                planes={k: v for k, v in m.items() if k != "_c"},
                centre=np.array(m["_c"]).mean(0),
            )
        )
    return out


COORDS_ARE_XY = None  # set from the command line after the convention has been verified against the LUNA16 centres
