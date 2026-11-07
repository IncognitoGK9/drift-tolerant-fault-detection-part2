"""Row 5: typical streams vs the worst case.  Base drift (in cone coordinates) has slope a (0 <= a <= w) instead of the worst case a = w.
Scans: (A) template for the worst base (shape r/w), (B) template matched to the base (shape r/a), (C) rate-free grid.
Prediction: Corollary 2, effective rate r - sqrt(r a)."""
import numpy as np, json, time
from vtwin_sim import *
w = 0.02; gamma = 1e6; RUNS = 600
def grid(g, b0=1.25, bmax=17.0):
    out, b = [], b0
    while b <= bmax: out.append(b); b *= g
    return out
def run_gen(templates, mean_fn, H, Tmax, nruns, seed, x):
    rng = np.random.default_rng(seed); t0 = H - 200; Ttot = H + Tmax; delays = []; pre = 0; cens = 0
    for _ in range(nruns):
        z = mean_fn(rng, H, Ttot) + rng.standard_normal(Ttot)
        S = np.full(Ttot - t0, -np.inf)
        for (j, b, P, vr) in templates:
            np.maximum(S, fftconvolve(z[t0 - P + 1:], vr, mode='valid'), out=S)
        hit = np.nonzero(S > x)[0]
        if len(hit) == 0: cens += 1; continue
        ta = hit[0] + t0
        if ta < H: pre += 1; continue
        delays.append(ta - H + 1)
    d = np.array(delays, float)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))), pre, cens
def const_base(a, r):
    def f(rng, H, T):
        t = np.arange(T); return np.where(t <= H, a * t, a * H + (a - r) * (t - H))
    return f
def switching_base(r, mean_len=40, mode="uniform"):
    def f(rng, H, T):
        s = np.empty(T); i = 0
        while i < T:
            L = rng.geometric(1.0 / mean_len)
            if mode == "uniform": sl = rng.uniform(0, w)
            else: sl = 0.5 * w if rng.random() < 0.8 else rng.uniform(0, w)   # mostly flat (symmetric envelope), occasional drift
            s[i:i + L] = sl; i += L
        t = np.arange(T); sl_path = s[:T].copy(); sl_path[t > H] -= r
        return np.cumsum(sl_path) - sl_path[0]
    return f
import os
res = json.load(open('row5.json')) if os.path.exists('row5.json') else []
done = {(r['q'], str(r['frac'])) for r in res}
def predicted(r, a): return kstar_a(r, a)
def kstar_a(r, a, gamma=gamma, I=1.0):
    re = r - np.sqrt(r * a) if a > 0 else r
    return (6 * np.log(gamma) / (I * re ** 2)) ** (1 / 3)
for q in [2.0, 4.0]:
    r = q * w
    kw = kstar_a(r, w); k0 = kstar_a(r, 0.0)
    lags = geometric_lags(int(1.9 * kw), ratio=1.05)
    for frac in [1.0, 0.5, 0.25]:
        if (q, str(frac)) in done: continue
        a = frac * w; t0 = time.time()
        row = dict(q=q, frac=frac, k_worst=kw, k_fixed=k0, k_pred=kstar_a(r, a))
        for name, betas in [("A_worst_template", [q]), ("B_matched_template", [r / a]), ("C_rate_free_grid", grid(1.26))]:
            tm = build_templates(lags, betas); Pm = max(t[2] for t in tm)
            H = Pm + 200; Tmax = int(4 * kw)
            x = gauss_threshold(gamma, len(tm))
            m, se, pre, cens = run_gen(tm, const_base(a, r), H, Tmax, RUNS, 5, x)
            row[name] = dict(mean=m, se=se, pre=pre, cens=cens, ntempl=len(tm))
        res.append(row); json.dump(res, open('row5.json', 'w'), indent=1)
        print("const", q, frac, round(time.time() - t0, 1), "s", {k: round(v['mean'], 1) for k, v in row.items() if isinstance(v, dict)}, round(row['k_pred'], 1), flush=True)
    for mode in ["uniform", "mostly_flat"]:
        if (q, mode) in done: continue
        t0 = time.time()
        a_mean = 0.5 * w if mode == "uniform" else (0.8 * 0.5 + 0.2 * 0.5) * w
        row = dict(q=q, frac=mode, k_worst=kw, k_fixed=k0, k_pred=kstar_a(r, a_mean))
        for name, betas in [("A_worst_template", [q]), ("C_rate_free_grid", grid(1.26))]:
            tm = build_templates(lags, betas); Pm = max(t[2] for t in tm)
            H = Pm + 200; Tmax = int(4 * kw)
            x = gauss_threshold(gamma, len(tm))
            m, se, pre, cens = run_gen(tm, switching_base(r, mode=mode), H, Tmax, RUNS, 6, x)
            row[name] = dict(mean=m, se=se, pre=pre, cens=cens, ntempl=len(tm))
        res.append(row); json.dump(res, open('row5.json', 'w'), indent=1)
        print("switch", q, mode, round(time.time() - t0, 1), "s", {k: round(v['mean'], 1) for k, v in row.items() if isinstance(v, dict)}, flush=True)
print("DONE", flush=True)
