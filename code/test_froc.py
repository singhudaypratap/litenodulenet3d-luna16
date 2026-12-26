"""My scorer against the official LUNA16 script (ported to Python 3 by syntax changes only) on random scores for 60 scans."""

import sys, os, re, io, contextlib, tempfile, numpy as np, pandas as pd

S = sys.argv[1]
sys.path.insert(0, S + "/work")
from froc import Scorer, RATES

O = S + "/work/official"
port = tempfile.mkdtemp()
os.makedirs(port + "/tools")
open(port + "/tools/__init__.py", "w").close()
for f in ("noduleCADEvaluationLUNA16.py", "NoduleFinding.py", "tools/csvTools.py"):
    t = open(f"{O}/{f}").read().replace("\t", "        " if "csvTools" in f else "    ")
    t = (
        re.sub(r"^(\s*)print (?!\()(.*)$", r"\1print(\2)", t, flags=re.M)
        .replace(".iteritems()", ".items()")
        .replace("'wb'", "'w'")
        .replace('"wb"', '"w"')
        .replace("'rb'", "'r'")
        .replace('"rb"', '"r"')
        .replace("basex=2", "base=2")
        .replace("grid(b=True", "grid(True")
    )
    open(f"{port}/{f}", "w").write(t)
sys.path.insert(0, port)
import noduleCADEvaluationLUNA16 as off
from NoduleFinding import NoduleFinding

D = S + "/data"
sc = Scorer(D)
C = pd.read_parquet(D + "/candidates.parquet")
A = pd.read_parquet(D + "/nodules.parquet")
L = pd.read_parquet(D + "/scans.parquet")
E = pd.read_csv(S + "/lists/annotations_excluded.csv")
rng = np.random.default_rng(3)
scans = np.sort(rng.choice(np.where(np.isin(np.arange(888), A.scan))[0], 60, replace=False))
p = np.round(rng.normal(size=len(C)) + 2.2 * (C["class"] == 1).to_numpy(), 6)
uid = L.uid.to_numpy()
d = C[C.scan.isin(scans)]
tmp = tempfile.mkdtemp()
pd.DataFrame(
    dict(seriesuid=uid[d.scan], coordX=d.coordX, coordY=d.coordY, coordZ=d.coordZ, probability=p[d.index])
).to_csv(tmp + "/r.csv", index=False)
nod = {}
for s in scans:
    l = [
        NoduleFinding(coordX=r.coordX, coordY=r.coordY, coordZ=r.coordZ, diameter=r.diameter_mm, state="Included")
        for r in A[A.scan == s].itertuples()
    ] + [
        NoduleFinding(coordX=r.coordX, coordY=r.coordY, coordZ=r.coordZ, diameter=r.diameter_mm, state="Excluded")
        for r in E[E.seriesuid == uid[s]].itertuples()
    ]
    nod[uid[s]] = l
with contextlib.redirect_stdout(io.StringIO()):
    fps, sens, _ = off.evaluateCAD(list(uid[scans]), tmp + "/r.csv", tmp, nod, "t", performBootstrapping=False)[:3]
a, b = np.interp(RATES, fps, sens), sc.sens(p, scans)
print("official:", a.round(4), "\nmine:    ", b.round(4), "\nlargest difference:", np.abs(a - b).max())
assert np.abs(a - b).max() < 1e-9
print("PASS")
