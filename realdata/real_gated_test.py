"""Real-data test of the gated delta (Paper 3a-II, Theorem 5) on the 30 PV streams. Protocol fixed before any result was seen.
  Streams, split, envelope, standardisation, rate-free scan family (12 shapes, lags up to 512) and calibrated threshold x_cal (max training
  statistic, natural base) are those of Part I (real_test.py). Audit A_t = max over the family of the scan statistic on the raw (faulty) data;
  alarm when A_t > x_cal; gate level x_g = 0.75 x_cal. Faults r = k w, k in {2, 3, 5}, onsets every 30 days in the deployment block, horizon 400.
  References on the raw standardised data y (original coordinates), alpha = 0.1, started at the clean 30-day mean before the onset:
    gated delta: R_{t+1} = R_t + clip(alpha (y_t - R_t), -c, c) if A_t <= x_g else R_t, with c = w (cap at the envelope width);
    capped tracker: same without the gate; EWMA: alpha (y_t - R_t) without cap or gate.
  Absorbed amount = R^clean_t - R^fault_t (same tracker run on the clean stream), reported at the alarm and at nu + 3 k*(w), as a fraction of the
  fault size r (t - nu). Open steps N_open = number of post-onset steps with A_t <= x_g up to the alarm, compared with the bound
  tau_g (1 + 1.13/x_g) + 4, tau_g = (3 x_g^2 / r_eff^2)^(1/3) with eta = 1 and r_eff = r - sqrt(r w) (worst base) and r - sqrt(r a) (base-specific).
Run: python3 real_gated_test.py (DATA = folder with the prepared daily PV csv files; sim_directed_scan.py beside it). Writes gated_runs.csv, gated_log.txt."""
import numpy as np, pandas as pd, glob, os, sys, time
sys.argv = sys.argv[:1]; from sim_directed_scan import template
KAP = [1.25 * 1.26 ** i for i in range(12)]; KS = [2.0, 3.0, 5.0]; ALPHA = 0.1; GATE = 0.75; HOR = 400; STEP = 30; H = 90
DATA = os.environ.get("DATA", "data"); JMAX = int(os.environ.get("J", "512"))
def load(f):
    d = pd.read_csv(f); ok = d.perf_index.notna() & (~d.flag_bad_irradiance.fillna(False).astype(bool)); y = d.perf_index[ok].values
    return y[np.isfinite(y)].astype(float)
def train_est(y):
    n = int(0.6 * len(y)); tr = y[:n].copy(); lo, hi = np.quantile(tr, [0.005, 0.995]); y = np.clip(y, lo, hi); tr = y[:n]
    med = pd.Series(tr).rolling(31, center=True, min_periods=11).median().values; e = tr - med; e = e[np.isfinite(e)]
    sig = 1.4826 * np.median(np.abs(e - np.median(e))); phi = float(np.clip(np.corrcoef(e[:-1], e[1:])[0, 1], 0, 0.95))
    s = sig * np.sqrt((1 + phi) / (1 - phi)); t = np.arange(H) - (H - 1) / 2; den = (t ** 2).sum()
    sl = np.array([(tr[i:i + H] * t).sum() / den for i in range(0, n - H)])
    rm, rp = max(0.0, -np.quantile(sl, 0.01)), max(0.0, np.quantile(sl, 0.99))
    return y, n, s, phi, rm / s, rp / s
def families(J):
    return np.array([(j, kap) + template(j, kap) for kap in KAP for j in range(1, J + 1)])
def stat_matrix(x, F):
    T = len(x); idx = np.arange(T, dtype=float); S0 = np.r_[0, np.cumsum(x)]; S1 = np.r_[0, np.cumsum(x * idx)]
    e = np.arange(T); Z = np.full((T, len(F)), -np.inf, dtype=np.float32)
    for f, (j, kap, a, c, nv) in enumerate(F):
        j = int(j); a = int(a); ok = (e + a >= 0) & (e - j >= 0); ee = e[ok]; lo1, hi1, lo2 = ee + a, ee - j, ee - j + 1
        d1 = (S1[hi1 + 1] - S1[lo1]) + (-ee + j - c) * (S0[hi1 + 1] - S0[lo1])
        d2 = (1 - kap) * (S1[ee + 1] - S1[lo2]) + ((1 - kap) * (j - ee) - c) * (S0[ee + 1] - S0[lo2])
        Z[ok, f] = (d1 + d2) / nv
    return Z
def ramp_response(F, D):
    R = np.zeros((D + 1, len(F)), dtype=np.float32)
    for f, (j, kap, a, c, nv) in enumerate(F):
        j = int(j); a = int(a); p = np.arange(a, 1); q = p + j; m = np.where(q <= 0, q, (1 - kap) * q).astype(float); v = m - c
        L = len(v); i = np.arange(L, dtype=float); Sv = np.cumsum(v[::-1])[::-1]; Siv = np.cumsum((i * v)[::-1])[::-1]
        d = np.arange(D + 1); qq = L - 1 - d; ok = qq >= 0; qv = qq[ok]
        R[ok, f] = -(Siv[qv] - qv * Sv[qv]) / nv; R[~ok, f] = (-(Siv[0] - (L - 1 - d[~ok]) * Sv[0])) / nv
    return R
def track(y, open_, c, cap):
    """reference started at the mean of the 30 clean days before index 0 of y (y given from nu-30); returns R at indices 0..len(y)-1 of the post-onset part"""
    R = np.empty(len(y)); R[0] = y[:30].mean()
    for t in range(len(y) - 1):
        step = ALPHA * (y[t] - R[t])
        if cap: step = np.clip(step, -c, c)
        R[t + 1] = R[t] + (step if open_[t] else 0.0)
    return R
if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(DATA, "*.csv"))); t0 = time.time(); log = open("gated_log.txt", "w")
    say = lambda *a: (print(*a, flush=True), print(*a, file=log, flush=True))
    F = families(JMAX); R = ramp_response(F, HOR); say(f"family {len(F)} templates [{time.time() - t0:.0f}s]"); out = []
    for f in files:
        name = os.path.basename(f)[:-4]; y, n, s, phi, rm, rp = train_est(load(f)); w = rm + rp; z = y / s; T = len(z); t = np.arange(T)
        Z0 = stat_matrix(z + rm * t, F); A0 = Z0.max(1); x_cal = float(A0[:n][np.isfinite(A0[:n])].max()); x_g = GATE * x_cal
        for k in KS:
            r = k * w; reff = r - np.sqrt(r * w); kst = (6 * (x_cal ** 2 / 2) / reff ** 2) ** (1 / 3)
            tau_g = (3 * x_g ** 2 / reff ** 2) ** (1 / 3); bound = tau_g * (1 + 1.13 / x_g) + 4
            for nu in range(n + 1, T - 60, STEP):
                hz = min(T - 1, nu + HOR); dd = np.arange(nu, hz + 1) - nu
                seg = z[nu:min(T, nu + 120)]; sl = np.polyfit(np.arange(len(seg)), seg, 1)[0]; a = float(np.clip(sl + rm, 0, w))
                reff_a = r - np.sqrt(r * a) if r > a else np.nan; tau_a = (3 * x_g ** 2 / reff_a ** 2) ** (1 / 3) if r > a else np.nan
                A = (Z0[nu:hz + 1] + r * R[dd]).max(1)                      # audit on the faulty data
                hit = A > x_cal; dl = int(dd[hit.argmax()]) if hit.any() else None
                open_f = A <= x_g; open_c = A0[nu:hz + 1] <= x_g
                yc = z[nu - 30:hz + 1]; yf = yc.copy(); yf[30:] -= r * dd        # clean and faulty raw data from nu-30
                opf = np.r_[np.ones(30, bool), open_f]; opc = np.r_[np.ones(30, bool), open_c]; ones = np.ones(len(yc), bool)
                rec = dict(stream=name, k=k, onset=nu, w=w, a=a, r=r, x_cal=x_cal, x_g=x_g, kst=kst, tau_g=tau_g, bound=bound, tau_a=tau_a,
                           bound_a=tau_a * (1 + 1.13 / x_g) + 4 if r > a else np.nan, delay=dl, horizon=hz - nu)
                i_al = (30 + dl) if dl is not None else None; i_3k = 30 + min(int(3 * kst), hz - nu)
                rec["open_to_alarm"] = int(open_f[:dl + 1].sum()) if dl is not None else int(open_f.sum()); rec["open_total"] = int(open_f.sum())
                for lab, op_c, op_f, cap in [("gated", opc, opf, True), ("capped", ones, ones, True), ("ewma", ones, ones, False)]:
                    Rc = track(yc, op_c, w, cap); Rf = track(yf, op_f, w, cap); ab = Rc - Rf
                    rec[f"abs_alarm_{lab}"] = float(ab[i_al]) if i_al is not None else np.nan
                    rec[f"frac_alarm_{lab}"] = float(ab[i_al] / (r * dl)) if (i_al is not None and dl > 0) else np.nan
                    rec[f"abs_3k_{lab}"] = float(ab[i_3k]); rec[f"frac_3k_{lab}"] = float(ab[i_3k] / (r * (i_3k - 30)))
                out.append(rec)
        say(f"{name[:32]:32s} T={T} w={w:.4f} x_cal={x_cal:.1f} rows={len(out)} [{time.time() - t0:.0f}s]")
    pd.DataFrame(out).to_csv("gated_runs.csv", index=False)
