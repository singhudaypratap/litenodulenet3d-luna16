"""Which order are the contour coordinates in? Compare contour centroids with the independent LUNA16 nodule centres, under both readings."""

import sys, sqlite3, numpy as np, pandas as pd

sys.path.insert(0, sys.argv[1] + "/work")
import build_dataset as b

S = sys.argv[1]
http = b.make_http()
L = pd.read_csv(f"{S}/lists/luna_series.csv").set_index("SeriesInstanceUID")
A = pd.read_csv(f"{S}/lists/annotations.csv")
db = sqlite3.connect(f"file:{S}/lists/pylidc_db/pylidc/pylidc.sqlite?mode=ro", uri=True)
D = {True: [], False: []}
for s in A.seriesuid.drop_duplicates().sample(6, random_state=0):
    r = L.loc[s]
    v, sp, og, z, info = b.load_scan(b.fetch_series(http, r.series_aws_url.split("/")[3], r.instanceCount))
    for xy in (True, False):
        b.COORDS_ARE_XY = xy
        c = np.array([og + m["centre"] * sp for m in b.reader_masks(db, s, z, v.shape, info)])
        for a in A[A.seriesuid == s].itertuples():
            D[xy].append(np.linalg.norm(c - [a.coordZ, a.coordY, a.coordX], axis=1).min())
for xy in (True, False):
    print(
        f"coords read as {'(x,y)' if xy else '(row,col)'}: nearest contour centroid is {np.median(D[xy]):.2f} mm (median), {np.max(D[xy]):.2f} mm (max) from the LUNA16 centre, n={len(D[xy])}"
    )
