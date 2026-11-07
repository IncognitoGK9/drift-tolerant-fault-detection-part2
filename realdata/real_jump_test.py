"""Real-data test of the two-term law (Paper 3a-II, Theorem 2): band scan vs the same scan without bands on the 30 PV streams.
Protocol (fixed before any result was seen):
  Streams, training/deployment split, envelope (rho_-, rho_+), noise scale s and the standardisation are those of Part I (real_test.py).
  Cone coordinates z_t = y_t + rho_- t, divided by w so that normal increments lie in [0, 1]. Fault r = k w, k in {2, 3, 5}.
  Jump allowance Lambda = 20 w (L_- = L_+ = 10 w), so the predicted hiding time on the worst base is n* = Lambda/(r - w) = 20, 10, 5 days.
  Templates (per k and lag j <= J): v = -delta*, delta* the signed residual of the relaxed problem of Theorem 2(a) over a window of P steps
  before the onset (QP, Clarabel), centred by its support h(v) = max <y, v> over normal window paths of the band class (LP, HiGHS);
  the no-band arm uses the same construction with Lambda = 0 (oracle-shape cone scan). Both arms know k (Theorem 2(c) is for the true r).
  Onsets every 30 days in the deployment block; monitoring from the onset; horizon 400 days.
  Thresholds: (i) common = max training statistic of the no-band arm; (ii) own = each arm's max training statistic.
  Base arms: natural (the stream as is) and worst (base drift rho_+ added, i.e. increments w in cone coordinates).
  Fault variants: plain (fault only) and burst (fault plus the base's upward band L_+ spread over the predicted hiding time n*, i.e. the base of the
  least favourable pair of Theorem 2(a): the normal event that hides the fault happens at the onset).
  Measured: delays of the band scan and of the plain scan on both variants; paired difference band(burst) - plain(plain) per run is the two-term
  law's prediction n* = Lambda/(r - w) (worst base) or Lambda/(r - a) (natural base, a = 120-day least-squares drift after the onset clipped to
  [0, w], as in Part I); band(plain) - plain(plain) measures how much of the hiding time is paid when the base does not use its band.
Run: python3 real_jump_test.py   (DATA = folder with the prepared daily PV csv files). Writes jump_runs.csv, jump_streams.csv, jump_log.txt."""
import numpy as np, pandas as pd, glob, os, sys, time, cvxpy as cp, scipy.sparse as sp
from scipy.optimize import linprog
from scipy.signal import fftconvolve
DATA = os.environ.get("DATA", "data"); KS = [2.0, 3.0, 5.0]; LAM = 20.0; P = 100; J = int(os.environ.get("J", "256")); HOR = 400; STEP = 30; H = 90
def load(f):
    d = pd.read_csv(f); ok = d.perf_index.notna() & (~d.flag_bad_irradiance.fillna(False).astype(bool)); y = d.perf_index[ok].values
    return y[np.isfinite(y)].astype(float)
def train_est(y):                      # identical to real_test.py
    n = int(0.6 * len(y)); tr = y[:n].copy(); lo, hi = np.quantile(tr, [0.005, 0.995]); y = np.clip(y, lo, hi); tr = y[:n]
    med = pd.Series(tr).rolling(31, center=True, min_periods=11).median().values; e = tr - med; e = e[np.isfinite(e)]
    sig = 1.4826 * np.median(np.abs(e - np.median(e))); phi = float(np.clip(np.corrcoef(e[:-1], e[1:])[0, 1], 0, 0.95))
    s = sig * np.sqrt((1 + phi) / (1 - phi)); t = np.arange(H) - (H - 1) / 2; den = (t ** 2).sum()
    sl = np.array([(tr[i:i + H] * t).sum() / den for i in range(0, n - H)])
    rm, rp = max(0.0, -np.quantile(sl, 0.01)), max(0.0, np.quantile(sl, 0.99))
    return y, n, s, phi, rm / s, rp / s
def template(j, k, lam):
    """units of w: pre-onset increments >= -1, post-onset >= k - 1; band [0, lam]; returns v, support h over normal window paths, ||delta*||"""
    m = k - 1.0; t = np.arange(-P, j + 1); D = cp.Variable(len(t)); inc = cp.diff(D); post = (t[1:] >= 1)
    cons = [inc[~post] >= -1.0, inc[post] >= m]
    cp.Problem(cp.Minimize(cp.sum_squares(cp.pos(-D)) + cp.sum_squares(cp.pos(D - lam))), cons).solve(solver=cp.CLARABEL)
    d = D.value; ds = -np.maximum(-d, 0) + np.maximum(d - lam, 0); v = -ds; n = len(v)
    if np.sqrt((ds ** 2).sum()) < 1e-2: return v, 0.0, 0.0            # no evidence at this lag (inside the pause): template unused
    v = v - v.mean()                                                         # exact level invariance (optimality gives sum v = 0 up to solver tolerance)
    i, kk = np.triu_indices(n, 1); h = (kk - i).astype(float); rows = np.arange(len(i))
    A = sp.csr_matrix((np.r_[np.ones(len(i)), -np.ones(len(i))], (np.r_[rows, rows], np.r_[kk, i])), shape=(len(i), n))
    # cone coordinates in units of w: a window path rises by at most 1 per step (+ L_+ = lam/2) and falls by at most 0 per step (+ L_- = lam/2)
    Aub = sp.vstack([A, -A]); bub = np.r_[lam / 2 + 1.0 * h, lam / 2 + 0.0 * h]
    lp = linprog(-v, A_ub=Aub, b_ub=bub, bounds=[(0, 0)] + [(None, None)] * (n - 1), method="highs")
    return v, -lp.fun, float(np.sqrt((ds ** 2).sum()))
def scan(zw, TPL):
    """S[e] = max_j (<zw[window ending at e], v_j> - h_j)/||v_j|| (w-units)"""
    T = len(zw); S = np.full((T, len(TPL)), -np.inf)
    for jj, (v, h, d) in enumerate(TPL):
        if d <= 1e-9: continue
        nv = np.sqrt((v ** 2).sum()); c = fftconvolve(zw[None, :], v[None, ::-1], mode="valid", axes=1)[0]; e0 = len(v) - 1
        S[e0:, jj] = (c - h) / nv
    return S
def response(TPL, g):
    """R[d, j] = <profile, v_j>/||v_j|| for a template ending d steps after the onset, profile g(i) at i >= 0 steps after the onset (0 before)"""
    RR = np.zeros((HOR + 1, len(TPL)))
    for jj, (v, h, d) in enumerate(TPL):
        if d <= 1e-9: continue
        nv = np.sqrt((v ** 2).sum()); L = len(v)
        for dd in range(HOR + 1):
            q = L - 1 - dd; lo = max(q, 0); RR[dd, jj] = (g[lo - q:L - q] * v[lo:]).sum() / nv
    return RR
if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(DATA, "*.csv"))); t0 = time.time(); log = open("jump_log.txt", "w")
    say = lambda *a: (print(*a, flush=True), print(*a, file=log, flush=True))
    TPL = {}
    for k in KS:
        for lam in [LAM, 0.0]:
            TPL[(k, lam)] = [template(j, k, lam) for j in range(1, J + 1)]
            say(f"templates k={k} lam={lam}: {sum(1 for t in TPL[(k, lam)] if t[2] > 1e-9)} with evidence, first lag with evidence "
                f"{next((j for j, t in enumerate(TPL[(k, lam)], 1) if t[2] > 1e-9), None)} [{time.time() - t0:.0f}s]")
    g = np.arange(HOR + 600, dtype=float); RESPW = {}
    for k in KS:
        nst = LAM / (k - 1); ramp = -k * g; burst = (LAM / 2) * np.minimum(g, nst) / nst           # w-units; burst = base spends L_+ over n*
        for lam in [LAM, 0.0]: RESPW[(k, lam)] = (response(TPL[(k, lam)], ramp), response(TPL[(k, lam)], burst))
    say(f"responses done [{time.time() - t0:.0f}s]"); out = []; meta = []
    for f in files:
        name = os.path.basename(f)[:-4]; y, n, s, phi, rm, rp = train_est(load(f)); w = rm + rp; z = y / s; T = len(z); t = np.arange(T)
        meta.append(dict(stream=name, n=T, ntrain=n, s=s, phi=phi, rho_m=rm, rho_p=rp, w=w))
        for arm, extra in [("natural", 0.0), ("worst", rp)]:
            zz = z + extra * t; zw = (zz + rm * t) / w                        # cone coordinates in units of w; noise sd 1/w
            for k in KS:
                r = k * w; m = r - w; nst = LAM / (k - 1)
                S = {}; xcal = {}
                for lam in [LAM, 0.0]:
                    S[lam] = w * scan(zw, TPL[(k, lam)])                                     # noise units: Z = (<z,v> - w h)/||v||
                    xcal[lam] = float(np.nanmax(np.where(np.isfinite(S[lam][:n]), S[lam][:n], -np.inf)))
                RESP = {lam: (w * RESPW[(k, lam)][0], w * RESPW[(k, lam)][1]) for lam in [LAM, 0.0]}
                for nu in range(n + 1, T - 20, STEP):
                    hz = min(T - 1, nu + HOR); dd = np.arange(nu, hz + 1) - nu
                    seg = zz[nu:min(T, nu + 120)]; sl = np.polyfit(np.arange(len(seg)), seg, 1)[0] if len(seg) > 10 else 0.0; a = float(np.clip(sl + rm, 0, w))
                    rec = dict(stream=name, arm=arm, k=k, onset=nu, w=w, a=a, r=r, nst_worst=nst, nst_a=LAM * w / (r - a) if r > a else np.nan,
                               x_common=xcal[0.0], x_band_own=xcal[LAM], horizon=hz - nu)
                    for lam, lab in [(0.0, "plain"), (LAM, "band")]:
                        for var, add in [("", 0.0), ("_burst", 1.0)]:
                            stat = (S[lam][nu:hz + 1] + RESP[lam][0][dd] + add * RESP[lam][1][dd]).max(1)
                            for thr, x in [("common", xcal[0.0]), ("own", xcal[lam])]:
                                hit = stat > x; rec[f"delay_{lab}{var}_{thr}"] = int(dd[hit.argmax()]) if hit.any() else np.nan
                    rec["no_fault_alarm_plain"] = int((S[0.0][nu:hz + 1].max(1) > xcal[0.0]).any()); rec["no_fault_alarm_band"] = int((S[LAM][nu:hz + 1].max(1) > xcal[LAM]).any())
                    out.append(rec)
        say(f"{name[:32]:32s} T={T} w={w:.4f} rows={len(out)} [{time.time() - t0:.0f}s]")
    pd.DataFrame(out).to_csv("jump_runs.csv", index=False); pd.DataFrame(meta).to_csv("jump_streams.csv", index=False)
