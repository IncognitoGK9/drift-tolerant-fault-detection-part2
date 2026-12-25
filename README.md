# Drift-Tolerant Fault Detection — Part II: level jumps, slow faults and adaptive references

> **Now one paper.** Parts I and II have been merged into "How Slow Is Too Slow? The Price of Tolerating Drift in Sequential Fault Detection." The experiments of the merged paper, with a table that links each result to its script, are in [`merged_paper/`](https://github.com/IncognitoGK9/drift-tolerant-fault-detection-part1/tree/main/merged_paper) in the part 1 repository. The text below describes the second part as it was before the merger. Its level-jump simulation is used in the merged paper; its real-data tables, the drift budget and the narrower-base results are not.

Code, fixed seeds and saved outputs for the paper

> **Z. Ombiro, B. Shibwabo and A. M. Abdelmoniem, "How Slow Is Too Slow? II. Level Jumps, Slow Faults and Adaptive References in Drift-Tolerant Sequential Fault Detection,"** manuscript, 2026.
> Strathmore University, Nairobi, Kenya; Queen Mary University of London, UK. Corresponding author: Zablon Ombiro (zablon.ombiro@strathmore.edu).

Companion paper and code: **Part I** — the blind spot, the effective-rate delay law and the least-favourable-pair scan — https://github.com/IncognitoGK9/drift-tolerant-fault-detection-part1

---

## 1. Where Part II starts

Part I showed that a sequential detector which tolerates normal drift of width `w` cannot see a fault slower than `w`, and that just above this blind spot the minimax detection delay is `k* = (6 log γ / (I r_eff²))^{1/3}` with the effective rate `r_eff = r − √(r w)`, attained by a scan. Part II extends this to the situations a deployed monitor actually meets: streams that use only part of the allowance, normal level jumps, slow faults that must be accepted day by day but not for ever, and references that are themselves updated from the data.

## 2. Results and what checks them

| Result in the paper | Statement (informal) | Checked by |
|---|---|---|
| **Thm 1 — narrower base class** | If the stream's own drift stays within `a < w`, the minimax delay is governed by `r − √(r a)`; the Part I scan collects this gain without being told `a`. | `sim/run_row5.py` (Table I row 1); `realdata/analyse_base_law.py` (Table II) |
| **Thm 2 — level jumps** | If normal behaviour may also jump by `Λ`, a hiding time `n* = Λ/(r − w)` adds to `k*` (two-term law). Hiding uses the margin `r − w`, accumulation the effective rate; both are exact for an explicit least favourable pair, and a band scan that knows `r` attains the law. | `sim/sim_band_scan.py` (Table I row 2); `realdata/real_jump_test.py` (Table III, top) |
| **Thm 3 — slow faults under a drift budget** | With a long-horizon drift budget `B` (long-run width `w∞ < w`), faults with `w∞ < r ≤ w` become detectable after a hiding time `2B/(r − w∞)` at the long-run effective rate. | `sim/check_T5_budget.py` (Table I row 3) |
| **Lemma 1 — what a predictor is worth** | A frozen predictor replaces `w` by the width of its residual, with an explicit delay ratio. | analytic (no code) |
| **Thm 4 — adaptive references** | A rate-limited reference absorbs at most its rate `c_R` per step and can follow the fault entirely; a moving-average reference needs a threshold that creeps like `√log γ`. | analytic; contrast arms in `sim/check_T7_gated.py` and `realdata/real_gated_test.py` |
| **Thm 5 — the gated delta** | A speed-capped reference that freezes whenever the scan's audit exceeds a gate level absorbs only a **bounded** amount of the fault: `E[N_open] ≤ τ_g(1 + 1.13/x_g) + 4` open steps. | `sim/check_T7_gated.py` (Table I row 4); `realdata/real_gated_test.py` (Table III, bottom) |
| **Props 1–2** | Explicit finite-γ constant for the scan; dependent Gaussian noise. | analytic |

**Numbering note.** Some script docstrings use the numbering of an earlier internal draft: "Corollary 2" = Thm 1 here; "Theorem 3(d)" = Thm 2(c); "Theorem 5" (budget) = Thm 3; "Theorem 7" (gated delta) = Thm 5.

## 3. Key numbers you should get

- **Level jumps (simulation):** the band scan is slower than the plain scan by 30.0, 30.1 and 30.0 steps at γ = 10⁴, 10⁶, 10¹² — the predicted hiding time `n* = 30`, exactly.
- **Budget (exact QP):** `E(k)` equals the shifted long-run curve to four decimals with a zero-gap pause of exactly `n*` steps.
- **Gated delta (simulation):** absorbs 14–19% of the fault and stops; the ungated capped tracker and the EWMA absorb 65–78% by `ν + 3k*`; mean open steps 33 against the bound 47.9.
- **Real PV streams:** the `a`-specific formula predicts the delay with a pooled median ratio of 0.99 (worst case 0.76, margin 1.21). With the normal jump at the onset, the band scan's extra delay equals the predicted hiding time (per-stream median ratio 0.93–0.99 natural base, 0.86–1.00 worst base). The gated delta's absorption is the same at the alarm and at `ν + 3k*`, while the ungated cap and the EWMA keep absorbing. Where predictions fail (top drift band; equal-level comparison of the jump law), the paper says so and why.

## 4. Repository layout

```
drift-tolerant-fault-detection-part2/
├── README.md, LICENSE (MIT), requirements.txt
├── sim/                         simulation checks (Table I)
│   ├── vtwin_sim.py             helper module from Part I (V-twin geometry, exact QP, scans)
│   ├── sim_directed_scan.py     helper module from Part I (scan templates, shape grid)
│   ├── run_row5.py              row 1: typical streams (base drift a = w, w/2, w/4 and random) → row5.json
│   ├── sim_band_scan.py         row 2: band scan vs. plain scan, Λ = 1.8, n* = 30, 2,000 runs → band_scan.csv, band_scan_output.txt
│   ├── check_T5_budget.py       row 3: exact QP over base and twin for the two-speed envelope → check_T5_budget.json, .out
│   └── check_T7_gated.py        row 4: gated delta vs. capped tracker vs. EWMA → check_T7_gated.json, .out
└── realdata/                    faults injected into the 30 PV streams (Tables II–III)
    ├── analyse_base_law.py      Table II: Thm 1 on Part I's per-run results (needs real_runs.csv, see §5) → base_law_output.txt
    ├── real_jump_test.py        Table III top: band scan (Λ = 20w) vs. plain scan, fault alone and with the base's band burst
    │                            → jump_runs.csv, jump_streams.csv, jump_log.txt
    ├── real_gated_test.py       Table III bottom: gated delta (gate 0.75·x_cal, cap c_R = w, α = 0.1) vs. capped tracker vs. EWMA
    │                            → gated_runs.csv, gated_log.txt
    ├── analyse_jump_gated.py    summaries behind Table III → jump_gated_output.txt
    └── sim_directed_scan.py     template function of the Part I scan (used by real_gated_test.py)
```

Every real-data script states its protocol in its docstring; protocols were fixed before any result was seen.

## 5. Reproducing the paper

```bash
git clone https://github.com/IncognitoGK9/drift-tolerant-fault-detection-part2
cd drift-tolerant-fault-detection-part2
python3 -m pip install -r requirements.txt
```

**Simulation (Table I)** — from `sim/`:

| Command | Produces | Run length |
|---|---|---|
| `python3 run_row5.py` | `row5.json` (row 1) | 600 runs per cell |
| `python3 sim_band_scan.py` | `band_scan.csv` (row 2) | about 5 min (script's own estimate) |
| `python3 check_T5_budget.py` | `check_T5_budget.out` (row 3) | about 1–2 min |
| `python3 check_T7_gated.py` | `check_T7_gated.out` (row 4) | about 2 min |

**Real data (Tables II–III)** — from `realdata/`:

```bash
# Table II (no raw data needed): copy Part I's per-run results here first
curl -LO https://raw.githubusercontent.com/IncognitoGK9/drift-tolerant-fault-detection-part1/main/realdata/real_runs.csv
python3 analyse_base_law.py

# Table III summaries from the saved per-run results (no raw data needed)
python3 analyse_jump_gated.py > jump_gated_output.txt

# Full re-runs from the raw streams (see §6 for the data)
DATA=/path/to/prepared/daily python3 real_jump_test.py    # about 6 min on a laptop CPU
DATA=/path/to/prepared/daily python3 real_gated_test.py   # about 1 min
```

The saved outputs are those reported in the paper. The real-data tests are deterministic (no random numbers); the simulations fix their seeds.

## 6. Data

Same public sources as Part I, **not redistributed here** (providers' terms apply):

| Source | Used here | Where |
|---|---|---|
| DKA Solar Centre (DKASC) | 7 PV systems | https://dkasolarcentre.com.au |
| NREL PVDAQ | system 2107, 23 inverters | https://openei.org/wiki/PVDAQ |
| CARE wind-turbine data set (Gück et al., 2024) | Table II wind rows (via Part I's `real_runs.csv`) | see the paper's references |

`DATA` must point to a folder holding one daily CSV per PV stream with columns `perf_index` and `flag_bad_irradiance` (the 30 streams of Part I). Streams, training/deployment split (60/40), noise scale, drift envelope and calibrated thresholds are computed exactly as in Part I's `real_test.py`.

## 7. Requirements

Python 3.10+, `numpy`, `pandas`, `scipy`, `scikit-learn`; `cvxpy` with the Clarabel solver for `sim_band_scan.py`, `check_T5_budget.py` and `real_jump_test.py` (scipy's HiGHS is used for the linear programmes). See `requirements.txt`. No GPU.

## 8. Citation

```bibtex
@unpublished{ombiro2026howslowII,
  author = {Ombiro, Zablon and Shibwabo, Bernard and Abdelmoniem, Ahmed M.},
  title  = {How Slow Is Too Slow? {II}. Level Jumps, Slow Faults and Adaptive References in Drift-Tolerant Sequential Fault Detection},
  note   = {Manuscript},
  year   = {2026}
}
```
Please also cite Part I (see its repository).

## 9. Licence and contact

Code: MIT (see `LICENSE`). Data: their providers' terms. Questions: Zablon Ombiro, zablon.ombiro@strathmore.edu.
