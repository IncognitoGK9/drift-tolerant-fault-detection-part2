"""Template function of the least-favourable-pair scan (copied from Part I's sim_directed_scan.py, realdata_test_2026-11-06)."""
import numpy as np, sys
H = 1024; JMAX = 512; KAPPA_GRID = [1.25 * 1.26 ** i for i in range(12)]
def template(j, kappa):
    """Block start offset a (<=0, relative to e) and coefficients of v on the two linear pieces, and ||v||.
    m(p) = q for q<=0, (1-kappa) q for q>0, q = p + j, p = position relative to e (p<=0)."""
    n = int(j * (np.sqrt(kappa) + 1) * 2) + 20
    p = np.arange(-n + 1, 1); q = p + j; m = np.where(q <= 0, q, (1 - kappa) * q).astype(float)
    suf = np.cumsum(m[::-1])[::-1] / np.arange(len(m), 0, -1)
    s = int(np.argmax(suf)); c = suf[s]; a = int(p[s])
    v = m[s:] - c
    return a, c, float(np.sqrt((v ** 2).sum()))
