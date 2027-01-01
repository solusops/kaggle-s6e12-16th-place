# Ensembling, Post-Processing & Complete Negative-Results Post-Mortem

This document catalogs **every ensembling, stacking, and post-processing strategy** we tested — validated against all **159 scored Kaggle submissions** (`Public + Private LB` in [`results/all_159_submissions.csv`](../results/all_159_submissions.csv)).

---

## Part A: What Actually Transferred on Private LB

### 1. Strict 100%-Own Exact `SKF5-42` Clean Track (`A2`) — Winner (`0.83912` Private)
- **Recipe:** Start from our own exact `SKF5-42` Level-2 base (`A2_rebuilt_319b_local`, `0.83911` Priv) and add tiny, **zero-fit**, cubic-orthogonalized non-linear disagreement gates:
  - `orth_z3(-|e_PFN|)` (`0.005 SD`) + 3-family gate (`A2_rebuilt_clean_absPFN_g3`: **`0.83912` Private**, sole 12th equivalent, only `-9u` Pub→Priv drop).
  - Adding `|TabICL − V19|`, `#408` Small swap, and signed-sqrt across 8 own families (`A2_rebuilt_clean_own5f_v2`: **`0.83910` Private**, submitted Track 2 final).
- **Why it won the shakeup:** Zero public models (which suffered from public-LB selection/ES leakage), zero 10-fold models, zero L2 re-fitting in the final stage.

### 2. Negative-Weight Error Cancellation (`antiQ` & `antiCb`)
- Standard non-negative ensembling ignores models whose value comes from **negative weights** (canceling correlated systematic bias in the base ensemble).
- Reversing `TFLM41 K32 QuadOnly` (`antiQ`) lifted `0.83926 → 0.83927` Public (`0.83909` Private) and gave `+1.02u` across `5/5` folds (`731,649` net ranking pairs fixed).
- Applying the exact same principle to `#394v2_cb_hybrid` (`-0.008 SD`) added `+1.48u` OOF (`z = +3.60`, `5/5` folds, `sdR = 1.003`, zero test shrinkage).

### 3. Tiny Cubic-Orthogonalized Within-Row Evidence (`income7` — `0.83910` Private)
- Our submitted Track 1 final (`A1_27u_CB008_V33_income7`, **`0.83910` Private**, `+6u` over Dec 30 `Sub5` `0.83904`) combined four fixed-scale terms totaling only **1.24% of base standard deviation**:
  1. `antiCb` (`-0.008 SD` on `#394v2_cb_hybrid`)
  2. `extra27` (`0.6x` extension of `antiQ + absPFN`)
  3. `TabPFN-4 V33_Compact_All4Scales`
  4. `income7`: within-row `monthly_income` LLR mean of 2 new full-vocab backbones (`#408 Small`, `#408 Neo`) minus mean of 5 older backbones (`#391D`, `#393 L/M/S/Neo`), cubic-orthogonalized against the parent score per fold and scaled to `0.003 SD`.
- Total deployment parity stayed rock solid: `sdR = 0.979`, `rankR = 0.934`, median/95th test rank move = `453 / 1,615` rows.

### 4. Gross-Exposure Capping (`A1_27u_income7_plus_HPVTEcap` — `0.83910` Private)
- Testing the exact HPVTE 10-fold dipole hypothesis (`k9` HPVTE mean minus `V19` and minus low-depth GAM mean) with **gross 10-fold exposure hard-capped at `0.4%`** (`0.002 SD` each) kept Private LB completely intact at **`0.83910`**, whereas uncapped `C2–C7` crashed `-5u` to `-21u`.

---

## Part B: Complete Catalog of Negative Results (What Failed & Exact Proof)

Every single negative result below was verified either in strict nested CV or directly on Private LB:

| Experiment / Idea | Local OOF Result | Actual Private LB | Root Cause of Failure |
|---|---|---|---|
| **`C2–C7` 10-Fold Dipoles & Local-Band Direct-AUC Ridge** (18 files) | `+10.5u` to **`+32.1u`** (`5/5` folds, `7/7` ID, passed rare-row check!) | **`0.83889 – 0.83904`** (**`-5u` to `-21u` collapse!**) | Normalizing tiny differences of `0.995+`-correlated 10-fold models on a 5-fold OOF grid created **349.6% gross 10-fold exposure** (`+189% / -160%`). Fold-overlap leak vanished on test, turning the step into `-23u` pure variance. Even **zero-L2 `C4`** crashed `-11u` (`0.83899`). |
| **`A2_v3` OwnParAUC Fitted Ridge** (157 strictly clean own `SKF5-42` models) | **`+11.19u`** vs Sub2 (`5/5·5/5·5/5`, `7/7` ID, `sdR=1.083`) | **`0.83906`** (`-4u` vs `A2_v2`, `-6u` vs `A2_absPFN_g3`) | Even with 100% own exact `SKF5-42` models and noise-covariance parity penalty, fitting 157 linear weights on a saturated base (`0.8380+`) overfit the OOF residual (`-18.5u` shuffle noise cost; `+1.56u` shuffled-label placebo). |
| **Greedy OOF Selection over 130+ Structured Operators** (`D2`) | `+5.65u/fold` on selection folds `0–2` | Held-out folds `3–4`: **`-0.28u/fold`** | Multiple-testing selection bias across `260` term-sign pairs; killed before submission. |
| **Two-Stage Sequential Residual Stacking (`C5` / `C6` `s10_2`)** | `+15.7u` vs `C4` | **`0.83889 – 0.83895`** | Reusing Stage-1 OOF predictions to sort/center Stage-2 bands created nested OOF reuse; Powell exact-AUC reweighting gave Stage-2 a negative weight to cancel Stage-1 noise. |
| **Logloss Newton L2 Meta-Stacker** | `-0.78u` nested | Not submitted | BCE over-weights tail probability calibration (`|z| > 2`) instead of pairwise ranking near the decision boundary. |
| **Shallow LightGBM (`max_depth=2`) Residual Meta** | `-0.025u`, `rkR = 0.022` | Not submitted | Tree splits on residuals collapsed test rank movement by 98%. |
| **Raw-Feature Subpopulation Routing** (610 tests) | `-1.2u` to `-4.2u` nested | Not submitted | Interaction routing overfit fold-specific feature pockets. |
| **Correlation-Clustering Base Pools** | `-0.68u` nested | Not submitted | Merging `0.999`-correlated depth/reg pairs destroyed legitimate bandpass differences. |
| **TabPFN-4 Seed Bagging / Higher `n_estimators`** | Hurt in stack | Not submitted | Extra TabPFN seeds collapsed ensemble diversity vs single-seed distinct label-free views. |
| **Public-Bank Heavy Blends (`Sub5`, `A1_26u_antiQ_local`)** | Highest Public (`0.83924 – 0.83928`) | `0.83904 – 0.83908` (`-20u` shakeup!) | Public LB overfitting / ES-leakage in public banks caused 2x larger Pub→Priv drop than pure own `A2` (`-9u`). |

---

## Diagnostic Checklist That Saved Us (And What Didn't)

- **Worked reliably as early warnings:**
  - **Gross exposure audit** (`sum(|w_i|)` in standardized score space, including fixed normalized differences) — immediately caught the `349.6%` C5 blowup.
  - **Shuffled-step pure-noise cost** (`AUC(base + perm(step)*sdR) - AUC(base)`) — immediately predicted C5's `-12u..-23u` downside and flagged `A2_v3`'s `-18.5u` exposure.
  - **Shuffled-label placebo** (`+1.56u` on `C7` ridge) — proved single-pass local-band ridge still had non-zero null inflation.
  - **Holdout fold split (`0–2` select → `3–4` eval)** — immediately exposed `D2`'s `+5.65u → -0.28u` selection bias.
- **Failed to catch 10-fold leakage (do NOT rely on alone):**
  - `5/5` fold wins across `SKF42 / rs7 / rs2026`, `7/7` ID block wins, strongly negative `reverse` (`-55u` to `-70u`), and rare-vs-common support checks — **all passed on `C4–C6` even as Private LB collapsed `-11u` to `-21u`!**
