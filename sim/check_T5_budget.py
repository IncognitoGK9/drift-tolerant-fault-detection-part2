"""Check for Theorem 5 (slow-fault budget, two-speed envelope).
Class: |a_{t+h}-a_t| <= phi(h) = min(L + rho h, B + rho_inf h) for all t, h>=1 (symmetric).  w = 2 rho, w_inf = 2 rho_inf.
Claim: for w_inf < r <= w, the evidence curve E(k) = inf over base b and twin x in the class of sum_{t<=k}(x_t-f_t)^2,
f = b - r(t)_+, equals the pure-cone curve of width w_inf shifted by the hiding time n* = 2B/(r - w_inf):
E_0^{w_inf}(k - n*) <= E(k) <= E_0^{w_inf}(k - n*) + 2B(r - w_inf)   (discrete two-term law).
Exact QP in cvxpy (Clarabel), all pairwise envelope constraints.  ~1-2 min."""
import numpy as np, cvxpy as cp, scipy.sparse as sps, json, time
from vtwin_sim import qp_evidence, reff

def phi(h, L, rho, B, rinf): return np.minimum(L + rho * h, B + rinf * h)

def E_cap(k, r, L, rho, B, rinf, N):
    ts = np.arange(-N, k + 1); n = len(ts)
    x = cp.Variable(n); b = cp.Variable(n)
    f = b - r * np.clip(ts, 0, None)
    rows, cols, vals, rhs = [], [], [], []
    m = 0
    for i in range(n):
        for j in range(i + 1, n):
            h = j - i; ph = phi(h, L, rho, B, rinf)
            rows += [m, m]; cols += [j, i]; vals += [1.0, -1.0]; rhs.append(ph); m += 1
    A = sps.csr_matrix((vals, (rows, cols)), shape=(m, n)); rhs = np.array(rhs)
    cons = [A @ x <= rhs, -(A @ x) <= rhs, A @ b <= rhs, -(A @ b) <= rhs, x[0] == 0, b[0] == 0]
    prob = cp.Problem(cp.Minimize(cp.sum_squares(x - f)), cons)
    prob.solve(solver=cp.CLARABEL)
    return float(prob.value), np.array(x.value), np.array(b.value), ts

L, rho, B, rinf = 0.2, 0.05, 1.0, 0.005
w, winf = 2 * rho, 2 * rinf
out = []
print(f"envelope: L={L} rho={rho} B={B} rho_inf={rinf}  -> w={w}, w_inf={winf}")
print("--- slow range w_inf < r <= w ---")
for r in [0.03, 0.05, 0.10]:
    nst = 2 * B / (r - winf)
    for kk in [10, 20, 40]:
        k = int(round(nst)) + kk
        t0 = time.time(); E, xv, bv, ts = E_cap(k, r, L, rho, B, rinf, N=int(2 * kk * (np.sqrt(r / winf) - 1)) + 60)
        E0lo = qp_evidence(k - int(np.ceil(nst - 1e-9)), r, rinf, rinf)   # pure cone of width w_inf, horizon k - ceil(n*)
        E0 = qp_evidence(k - int(np.floor(nst + 1e-9)), r, rinf, rinf)    # horizon k - floor(n*)
        slack = 2 * B * (r - winf)
        lead = reff(r, winf) ** 2 * kk ** 3 / 3
        # where does the gap x-f first exceed 1e-6? (hiding time check)
        gap = xv - (bv - r * np.clip(ts, 0, None)); post = ts >= 0
        z = np.abs(gap[post]) < 1e-3; best = cur = 0
        for v in z: cur = cur + 1 if v else 0; best = max(best, cur)
        ok = (E0lo - 1e-4 <= E <= E0 + slack + 1e-4)
        print(f"  r={r} (r/w={r/w:.2f}, r/w_inf={r/winf:.0f}) n*={nst:.1f} k={k}: E_cap={E:.4f}  E0(k-ceil n*)={E0lo:.4f}  E0(k-floor n*)+2Bm={E0+slack:.4f} "
              f"lead={lead:.4f}  longest post-onset zero-gap stretch={best} (n*={nst:.1f})  in bracket: {ok}  [{time.time()-t0:.0f}s]")
        out.append(dict(r=r, k=k, nst=nst, E=E, E0lo=E0lo, E0=E0, slack=slack, lead=lead, pause_len=best, ok=bool(ok)))
        assert ok
print("--- fast fault r > w (short envelope binds first): E_cap >= E_0^w(k - Lambda/m) and >= E_0^{w_inf}(k - n*_inf) ---")
for r in [0.2]:
    m = r - w; nst_s = 2 * L / m; nst_l = 2 * B / (r - winf)
    for k in [8, 14, 20]:
        E, xv, bv, ts = E_cap(k, r, L, rho, B, rinf, N=80)
        Es = qp_evidence(max(k - int(round(nst_s)), 1), r, rho, rho) if k > nst_s else 0.0
        El = qp_evidence(max(k - int(round(nst_l)), 1), r, rinf, rinf) if k > nst_l else 0.0
        print(f"  r={r} Lambda/m={nst_s:.1f} n*_inf={nst_l:.1f} k={k}: E_cap={E:.4f}  E_0^w(k-Lambda/m)={Es:.4f}  E_0^winf(k-n*inf)={El:.4f}")
        out.append(dict(r=r, k=k, E=E, E_short=Es, E_long=El))
        assert E >= max(Es, El) - 1e-4
json.dump(out, open("check_T5_budget.json", "w"), indent=1); print("OK")
