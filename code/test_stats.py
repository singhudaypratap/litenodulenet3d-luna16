import sys, time, numpy as np

S = sys.argv[1]
sys.path.insert(0, S + "/work")
from froc import Scorer
from stats import *
from statsmodels.stats.multitest import multipletests

sc = Scorer(S + "/data")
rng = np.random.default_rng(1)
scans = np.arange(888)
p = (rng.normal(size=len(sc.label)) + 3 * (sc.label == 1)).astype(np.float32)
f = Fast(sc, p, scans)
W = patient_weights(sc, scans, 200, 7)
print("unit weights:  largest difference to the validated scorer %.1e" % np.abs(f.sens() - sc.sens(p, scans)).max())
d = max(np.abs(f.sens(W[b]) - sc.sens(p, scans, W[b][scans])).max() for b in range(5))
print("5 random patient draws: largest difference %.1e" % d)
assert d < 1e-9
t = time.time()
r = np.array([f.cpm(w) for w in W])
print(
    "200 bootstrap scores in %.1f s; CPM %.4f, bootstrap mean %.4f, sd %.4f"
    % (time.time() - t, f.cpm(), r.mean(), r.std())
)
assert abs(r.mean() - f.cpm()) < 0.01
assert (W[:, scans].sum(1) >= 850).all() and W.max() >= 4
two = np.where(np.bincount(sc.pid) == 2)[0]
i = np.where(sc.pid == two[0])[0]
assert (W[:, i[0]] == W[:, i[1]]).all()
print("the two scans of the one repeat patient always move together")
q = rng.random(6) ** 3
assert np.allclose(holm(q), multipletests(q, method="holm")[1])
print("Holm matches statsmodels\nPASS")
