"""Check for Theorem 7 (gated delta does not absorb).
Stream (original coordinates): y_t = a_t + eps_t, sigma = 1, rho_- = rho_+ = w/2, w set so that k* = 40 at u = 15;
least favourable base rising at rho_+, fault of rate r = q w from the onset (history H = 768 steps).
Audit: rate-free LFP scan on the RAW data (12 shapes, lags <= 256), gamma = 1e4, alarm at x_gamma = sqrt(2 log(4 gamma |F|)).
Delta: R_{t+1} = R_t + clip(alpha (y_t - R_t), -c, c), frozen while the audit statistic A_t > x_g (gate).
Measured on each run: absorbed amount R_nu - R_t along the fault (i) at the alarm, (ii) at nu + 3k* if the fault were
left running; number of open post-onset steps N_open; compared with the pathwise bound c N_open and with the
tail-sum bound on E[N_open].  Also an ungated capped delta and a plain EWMA for contrast.  numpy only, ~2 min."""
import numpy as np, sys, json, time
sys.argv = sys.argv[:1]
from sim_directed_scan import template, KAPPA_GRID
from scipy.stats import norm

H, JMAX, GAMMA, XG, ALPHA = 768, 256, 1e4, 4.5, 0.1
rng = np.random.default_rng(20261107)

def family(J):
    F = []
    for kap in KAPPA_GRID:
        for j in range(1, J + 1):
            a, c, nv = template(j, kap); F.append((j, kap, a, c, nv))
    return np.array(F)

def stat_max(x, F):
    """max_f Z[e,f] for all e (template ending at e), -inf where it does not fit; x in cone coordinates."""
    T = len(x); idx = np.arange(T, dtype=float); S0 = np.r_[0, np.cumsum(x)]; S1 = np.r_[0, np.cumsum(x * idx)]
    e = np.arange(T); best = np.full(T, -np.inf)
    for (j, kap, a, c, nv) in F:
        j = int(j); a = int(a); ok = (e + a >= 0) & (e - j >= 0); ee = e[ok]
        lo1, hi1, lo2 = ee + a, ee - j, ee - j + 1
        d1 = (S1[hi1 + 1] - S1[lo1]) + (-ee + j - c) * (S0[hi1 + 1] - S0[lo1])
        d2 = (1 - kap) * (S1[ee + 1] - S1[lo2]) + ((1 - kap) * (j - ee) - c) * (S0[ee + 1] - S0[lo2])
        best[ok] = np.maximum(best[ok], (d1 + d2) / nv)
    return best

def deltas(y, A, c, xg, gate):
    """capped (and gated) tracker; returns R path and open-step indicator"""
    R = np.zeros(len(y)); R[0] = y[0]; opened = np.zeros(len(y), bool)
    for t in range(len(y) - 1):
        op = (not gate) or (A[t] <= xg)
        opened[t] = op
        R[t + 1] = R[t] + (np.clip(ALPHA * (y[t] - R[t]), -c, c) if op else 0.0)
    return R, opened

F = family(JMAX); nF = len(F); x_gam = np.sqrt(2 * np.log(4 * GAMMA * nF))
res = {}
for q in [2.0, 4.0]:
    w = np.sqrt(6 * 15 / (40 ** 3 * q * (np.sqrt(q) - 1) ** 2)); r = q * w; rho = w / 2
    reff = r - np.sqrt(r * w); kst = (6 * np.log(GAMMA) / reff ** 2) ** (1 / 3)
    T = H + int(6 * kst) + 50; t = np.arange(T); nu = H
    a = rho * t - r * np.clip(t - nu, 0, None)                       # LF base rising at rho_+, fault from nu
    # tau_g: smallest i with sqrt(E(i)) >= x_g, E(i) = ||v_{i,q}||^2 (oracle shape), and the tail-sum bound on E[N_open]
    Ei = w ** 2 * np.array([template(i, q)[2] ** 2 for i in range(1, 400)])   # E(i) in data units (templates use w=1)
    tau_g = int(np.argmax(np.sqrt(Ei) >= XG)) + 1                       # exact-E crossing
    tau_lead = (3 * XG ** 2 / reff ** 2) ** (1 / 3)                     # Theorem 7(b): leading form (I = 1)
    tail = sum(np.exp(-0.5 * (np.sqrt(Ei[i - 1]) - XG) ** 2) for i in range(tau_g, 400))
    thm_bound = tau_lead * (1 + 1.13 / XG) + 4
    rows = []
    t0 = time.time()
    for run in range(300):
        y = a + rng.standard_normal(T); z = y + rho * t                 # cone coordinates for the audit
        A = stat_max(z, F)
        al = np.nonzero(A[nu:] > x_gam)[0]; d_alarm = int(al[0]) if len(al) else None
        out = {}
        for name, c, gate in [("gated_c0.5", 0.5, True), ("gated_c0.2", 0.2, True), ("capped_c0.5", 0.5, False), ("ewma", np.inf, False)]:
            R, op = deltas(y, A, c, XG, gate)
            nopen = int(op[nu:nu + 3 * int(kst)].sum())
            abs_alarm = float(R[nu] - R[nu + d_alarm]) if d_alarm is not None else np.nan
            abs_late = float(R[nu] - R[nu + 3 * int(kst)])
            out[name] = dict(abs_alarm=abs_alarm, abs_late=abs_late, nopen=nopen, bound=(c * nopen if np.isfinite(c) else np.inf))
        rows.append(dict(d_alarm=d_alarm, **out))
    det = [x for x in rows if x["d_alarm"] is not None]
    summ = dict(q=q, w=w, r=r, kstar=kst, x_gamma=float(x_gam), x_g=XG, tau_g=tau_g, tau_g_leading=float(tau_lead), tail_sum_E_Nopen=float(tau_g + tail), theorem_bound=float(thm_bound),
                detected=len(det) / len(rows), mean_delay=float(np.mean([x["d_alarm"] for x in det])))
    for name in ["gated_c0.5", "gated_c0.2", "capped_c0.5", "ewma"]:
        summ[name] = dict(
            mean_abs_at_alarm=float(np.nanmean([x[name]["abs_alarm"] for x in rows])),
            mean_abs_at_3kstar=float(np.mean([x[name]["abs_late"] for x in rows])),
            fault_size_at_3kstar=float(r * 3 * int(kst)),
            mean_nopen=float(np.mean([x[name]["nopen"] for x in rows])),
            max_nopen=int(max(x[name]["nopen"] for x in rows)),
            pathwise_bound_violations=int(sum(x[name]["abs_late"] > x[name]["bound"] + 1e-9 for x in rows)))
    res[str(q)] = summ
    print(f"q={q}: w={w:.4f} r={r:.4f} k*={kst:.1f} x_gamma={x_gam:.2f} x_g={XG} tau_g={tau_g} (leading form {tau_lead:.1f}); tail sum {tau_g+tail:.1f}; Theorem 7(b) bound {thm_bound:.1f}; "
          f"detected {summ['detected']:.3f}, mean delay {summ['mean_delay']:.1f}  [{time.time()-t0:.0f}s]")
    for name in ["gated_c0.5", "gated_c0.2", "capped_c0.5", "ewma"]:
        s = summ[name]
        print(f"   {name:12s}: absorbed at alarm {s['mean_abs_at_alarm']:.3f}; at nu+3k* {s['mean_abs_at_3kstar']:.3f} of fault {s['fault_size_at_3kstar']:.3f} "
              f"({100*s['mean_abs_at_3kstar']/s['fault_size_at_3kstar']:.0f}%); open steps mean {s['mean_nopen']:.1f} max {s['max_nopen']}; "
              f"pathwise bound violations {s['pathwise_bound_violations']}")
json.dump(res, open("check_T7_gated.json", "w"), indent=1); print("OK")
