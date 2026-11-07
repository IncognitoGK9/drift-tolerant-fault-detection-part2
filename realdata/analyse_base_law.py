"""Part II, Theorem 1 (law for a narrower base class) on the existing real runs (no new runs).
Natural-base PV runs, calibrated threshold, detected, r/w in {1.5,2,3,5,10}: bin by the base's own drift a/w and
report the median ratio measured/predicted for the a-specific effective-rate formula, the worst-case (a=w) formula
and the margin formula, with the run counts. Also the per-stream fit difference per bin."""
import numpy as np, pandas as pd
d = pd.read_csv("real_runs.csv")  # copy realdata/real_runs.csv from drift-tolerant-fault-detection-part1
f = d[(d.thr=="calibrated") & d.k.isin(["1.5","2.0","3.0","5.0","10.0"]) & (d.alarm==1)].copy()
f["k"]=f.k.astype(float); f["u"]=f.x**2/2
kst=lambda re,u: (6*u/re**2)**(1/3)
f["pred_worst"]=kst(f.r-np.sqrt(f.r*f.w), f.u)           # a = w
f["ratio_a"]=f.delay.clip(lower=1)/f.pred_eff; f["ratio_w"]=f.delay.clip(lower=1)/f.pred_worst; f["ratio_m"]=f.delay.clip(lower=1)/f.pred_margin
bins=[-0.01,0.25,0.5,0.75,1.01]; labels=["0-0.25","0.25-0.5","0.5-0.75","0.75-1"]
out=[]
for kind in ["pv","wind"]:
    g=f[(f.kind==kind)&(f.arm=="natural")].copy(); g["bin"]=pd.cut(g.a/g.w,bins,labels=labels)
    out.append(f"{kind} natural base, calibrated threshold, detected runs: n={len(g)}, streams={g.stream.nunique()}")
    for b,h in g.groupby("bin",observed=True):
        out.append(f"  a/w {b:9s} n={len(h):5d} streams={h.stream.nunique():3d}  median ratio: a-specific {h.ratio_a.median():.2f}  worst-case(a=w) {h.ratio_w.median():.2f}  margin {h.ratio_m.median():.2f}  | IQR a-specific {h.ratio_a.quantile(.25):.2f}-{h.ratio_a.quantile(.75):.2f}")
    # Spearman-free check: does measured delay fall with a as the a-specific law predicts? median delay by bin at r/w=2
    h2=g[g.k==2.0]
    out.append("  r/w=2 median measured delay by bin: " + ", ".join(f"{b}: {hh.delay.median():.0f} (pred a-specific {hh.pred_eff.median():.0f}, worst {hh.pred_worst.median():.0f})" for b,hh in h2.groupby("bin",observed=True)))
print("\n".join(out)); open("base_law_output.txt","w").write("\n".join(out)+"\n")
