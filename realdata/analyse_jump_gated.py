"""Summaries of jump_runs.csv (Theorem 2 on real streams) and gated_runs.csv (Theorem 5 on real streams). Run beside the csv files:
python3 analyse_jump_gated.py > jump_gated_output.txt"""
import numpy as np, pandas as pd
def q(x, f=1): x = x.dropna(); return f"{x.median():.{f}f} [{x.quantile(.25):.{f}f}, {x.quantile(.75):.{f}f}] (n={len(x)})" if len(x) else "n=0"
J = pd.read_csv("jump_runs.csv"); print("=== Level jumps (Theorem 2): band scan vs plain scan, common threshold = plain scan's calibrated threshold; days ===")
print("streams", J.stream.nunique(), "runs", len(J), "(stream x arm x k x onset); Lambda = 20 w, L_+ = L_- = 10 w")
for arm in ["worst", "natural"]:
    for k, g in J[J.arm == arm].groupby("k"):
        pred = g.nst_worst if arm == "worst" else g.nst_a
        d_bb = g.delay_band_burst_common - g.delay_plain_common; d_bp = g.delay_band_common - g.delay_plain_common
        d_pb = g.delay_plain_burst_common - g.delay_plain_common; d_own = g.delay_band_burst_own - g.delay_plain_own
        print(f"{arm:8s} k={k:g}: n* {q(pred)} | band(burst)-plain {q(d_bb)} ratio {q(d_bb / pred, 2)} | band(plain)-plain {q(d_bp)} ratio {q(d_bp / pred, 2)} "
              f"| plain(burst)-plain {q(d_pb)} | own thresholds: band(burst)-plain {q(d_own)}")
        print(f"          delays: plain {q(g.delay_plain_common)} band {q(g.delay_band_common)} band+burst {q(g.delay_band_burst_common)} plain+burst {q(g.delay_plain_burst_common)}; "
              f"detected plain {g.delay_plain_common.notna().mean():.2f} band+burst {g.delay_band_burst_common.notna().mean():.2f}; x_common {g.x_common.median():.1f} x_band_own {g.x_band_own.median():.1f}; "
              f"no-fault alarm within 400 days: plain {g.no_fault_alarm_plain.mean():.2f} band {g.no_fault_alarm_band.mean():.2f}")
    s = J[J.arm == arm].copy(); pred = s.nst_worst if arm == "worst" else s.nst_a
    s["rb"] = (s.delay_band_burst_common - s.delay_plain_common) / pred; s["rp"] = (s.delay_band_common - s.delay_plain_common) / pred
    ps = s.groupby(["stream", "k"])[["rb", "rp"]].median()
    for k in sorted(s.k.unique()): print(f"   per-stream median ratio k={k:g}: with burst {q(ps.xs(k, level='k').rb, 2)}; without burst {q(ps.xs(k, level='k').rp, 2)}")
G = pd.read_csv("gated_runs.csv"); print("\n=== Gated delta (Theorem 5): natural base, calibrated alarm x_cal, gate x_g = 0.75 x_cal, cap c = w, alpha = 0.1 ===")
print("streams", G.stream.nunique(), "runs", len(G), "x_cal median", round(G.x_cal.median(), 1), "x_g median", round(G.x_g.median(), 1))
for k, g in G.groupby("k"):
    print(f"k={k:g}: delay {q(g.delay)}, k*(w) {q(g.kst)}, detected {g.delay.notna().mean():.2f}")
    print(f"   open steps to alarm {q(g.open_to_alarm)} mean {g.open_to_alarm.mean():.1f} max {g.open_to_alarm.max()}; bound(w) {q(g.bound)}; bound(a) {q(g.bound_a)}; tau_g(w) {q(g.tau_g)}; "
          f"share of runs > bound(w) {(g.open_to_alarm > g.bound).mean():.3f}, > bound(a) {(g.open_to_alarm > g.bound_a).mean():.3f}")
    for lab in ["gated", "capped", "ewma"]:
        print(f"   {lab:7s} absorbed fraction at alarm {q(g[f'frac_alarm_{lab}'], 2)}; at nu+3k* {q(g[f'frac_3k_{lab}'], 2)}; absorbed units at alarm {q(g[f'abs_alarm_{lab}'])}; at nu+3k* {q(g[f'abs_3k_{lab}'])}")
ps = G.groupby(["stream", "k"]).agg(mo=("open_to_alarm", "mean"), b=("bound", "median"), ba=("bound_a", "median"))
print("per-stream mean open steps > bound(w): share", (ps.mo > ps.b).mean().round(3), "; > bound(a):", (ps.mo > ps.ba).mean().round(3))
print("w (noise units/day):", G.w.describe()[["min", "50%", "max"]].round(3).to_dict(), " a:", G.a.describe()[["min", "50%", "max"]].round(3).to_dict())
