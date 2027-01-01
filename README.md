# 16th Place (0.83910 Private / 0.83912 Clean Track): 5 Orthogonal Families, 414 Models & a 159-Sub Shakeup Post-Mortem

**Kaggle Playground Series S6E12 — Predicting Employee Attrition (ROC-AUC) · 16th / 3,524 (Top 0.45%)**

Two different final submissions tied at **`0.83910` Private** (`A1_27u_CB008_V33_income7` and 100%-own `A2_rebuilt_clean_own5f_v2`). Late-scoring all **94 unsubmitted candidates** (**159 total**) showed that our unselected 100%-own clean track (`A2_rebuilt_clean_absPFN_g3`) hit **`0.83912` Private (sole 12th equivalent)** — while every 10-fold dipole stack (`+10u..+32u` OOF) crashed **`-5u..-21u` Private**.

Because I also learned from and built alongside community shares during the competition, I open-sourced my Dec 30 endgame models and stackers mid-sprint so others could benefit too (it was awesome seeing `@aravindantr` stack them to jump to 36th), and I'm now releasing the full Dec 31 clean OOF/test bank, scripts, and post-mortem figures as well.

---

## Public Artifacts (Exact `SKF5-42` Split)

- **GitHub (scripts, figures, 159-sub table & full docs):** https://github.com/solusops/kaggle-s6e12-16th-place

| Kaggle Dataset | Contents | Best Private |
|---|---|---:|
| [**Clean Flagship OOF & Test Bank**](https://www.kaggle.com/datasets/anshumansingh001/s6e12-16th-place-clean-oof-bank) | **23 own `SKF5-42` L1 backbones** + 5 winning ensembles + `folds_skf5_42.npy` + 159-sub CSV | **0.83910–0.83912** |
| [**GAM-Offset NNs (`#383`) & Gated Post-Proc (`#385`)**](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-r383-r385) | 3-seed PLR-SwiGLU ResMLP & TabM-k16 + gated DirectAUC *(cited in 36th)* | 0.83906–0.83907 |
| [**Two-Track Stacker Arms (`#375v2`) & GLM-Start Trees (`#380`)**](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-final-375v2-and-380) | 5 stacking arms on Clean & MaxGain + `#380` shallow tree checkpoints | 0.83904–0.83907 |
| [**RankGauss** (`361v3-rg`)](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-361v3-22u-rg-5f) & [**RankLogit** (`361v3-rl`)](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-361v3-22u-rl-5f) | 25 L2/L3 meta-variants × 5 folds each *(cited in 36th)* | 0.83906 |

---

## 1. 20-Day Trajectory (`0.83872 → 0.83912` Private, +40u)

Abandoning public blends for a strict own `SKF5-42` spine jumped Private LB **+21u** on Dec 17 (`0.83876 → 0.83897`). Multi-order GPT-2 + MLM/RTD SSL drove another **+9u** (`0.83907`), and final-day zero-fit orthogonal steps closed it out at **`0.83910` (16th)** / **`0.83912` (12th)**.

![20-Day Competition Trajectory](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig4_20day_trajectory.png)

---

## 2. Five Orthogonal Model Families & Cross-Family Diversity

- **Role 1 (100% label-free inputs to TabPFN-4):** Stage-1 original-5k generative LLRs & surprisal forensics (`#410/#412/#415`), 1 seed/view, `n_estimators=2`, full `699,689`-row test context.
- **Role 2 (L1 Diversity):** Multi-order GPT-2 S/M/L & GPT-Neo (`#345/#391D/#393/#408`), M23 BCE masked transformer (`#411`), GAM-offset ResMLP/TabM (`#383`), 7-backbone Field-LLR hybrids (`#394/#394v2`), ultra-shallow GLM-start trees (`#380`), and TabICL-v2 (`559k` ctx).

![Flagship Own Exact SKF5-42 L1 Backbones](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig3_flagship_backbones.png)

![Cross-Family Spearman Diversity and 414 Model Inventory](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig5_diversity_and_model_inventory.png)

---

## 3. Shakeup Anatomy Across 159 Scored Submissions

Our 100%-own clean track (`A2`) dropped only **9–11u** Public→Private (`0.83921 → 0.83912`), while public-bank blends dropped **16–20u** and all 18 `C2–C7` 10-fold stacks collapsed (`0.83889–0.83904`).

![Public vs Private LB Shakeup Across 159 Submissions](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig1_public_vs_private_shakeup.png)

| Submission | Track | Public | **Private** | Drop | Note |
|---|---|---:|---:|---:|---|
| `A2_rebuilt_clean_absPFN_g3` | 100% Own `SKF5-42` (zero-fit) | 0.83921 | **0.83912** | −9u | Best overall (12th equiv.) |
| `A1_27u_CB008_V33_income7` | Incremental MaxGain (`1.2%` SD) | 0.83926 | **0.83910** | −16u | **Submitted Final (16th)** |
| `A2_rebuilt_clean_own5f_v2` | 100% Own `SKF5-42` (zero-fit) | 0.83921 | **0.83910** | −11u | **Submitted Final (16th)** |
| `A1_27u_income7_plus_HPVTEcap` | MaxGain + **0.4% capped** 10f | 0.83926 | **0.83910** | −16u | Capped 10f did 0 harm |
| `A2_rebuilt_clean_own5f_v3` | Own `SKF5-42` + OwnParAUC ridge | 0.83915 | 0.83906 | −9u | Fitted ridge hurt −4u..−6u |
| `A1_27u_C4_Clean_ZeroL2_Super` | Zero-L2 10f dipoles (`+16.4u` OOF) | 0.83909 | 0.83899 | −10u | −11u Private collapse |
| `A1_27u_C5plusGPU_MaxGain` | Fitted 10f+5f (`+21.9u` OOF) | 0.83915 | 0.83895 | −20u | Exploration sub (−15u) |
| `A1_27u_C6_MaxGain_MultiScale` | Multi-scale (`+32.1u` OOF) | 0.83908 | **0.83889** | −19u | −21u Private collapse |

---

## 4. Why `+32u` OOF Meant `−21u` Private (Hidden 349.6% Gross Exposure)

Normalizing differences of `0.995+`-correlated 10-fold predictions on a 5-fold OOF grid hid **349.6% gross 10-fold exposure** inside a `+28.8%` net weight — causing a **`-0.72u` Private drop per `+1u` OOF**. Capping gross exposure to **0.4%** (`income7 + HPVTEcap`) held steady at `0.83910`, and a simple **shuffled-step pure-noise test** flagged every failing candidate in advance.

![OOF Gain vs Actual Private LB Delta](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig2_oof_vs_private_postmortem.png)

![Gross 10-Fold Exposure and Shuffle Pure-Noise Cost](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig6_exposure_and_noise_cost.png)

---

## 5. Rules Carrying Forward

1. **Cap gross exposure `Σ|w|` across every stage** (including fixed zero-fit differences).
2. **Never let 10-fold OOFs touch a 5-fold selection loop**, even without fitting L2 weights.
3. **Keep a strictly 100%-own exact-split Clean Track alive to the finish line.**

---

## 6. Compute & Spend Breakdown

| Resource | Cost (USD) | Share | Role |
|---|---:|---:|---|
| **Vast.ai GPU Instances** (RTX 5090 / A100) | **$111.94** | 86.9% | Generative GPT-2/Neo (`#345/#391D/#393/#408/#410`), M23 (`#411`), `#383` NNs, `#394v2` hybrids |
| **Vast.ai Bandwidth** | **$9.24** | 7.2% | Dataset & checkpoint relays between GPU instances and Kaggle |
| **Vast.ai Storage** | **$7.61** | 5.9% | Persistent volume checkpoints across Dec 25–31 |
| **Total Paid Compute (Dec 21 – Jan 1)** | **$128.79** | **100%** | Supplemented by free Colab L4/A100 & local RTX 3060 (TabPFN-4 & `#391` runs; zero Modal spend in finals) |

![Vast.ai Compute Spend Breakdown](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig7_compute_breakdown.png)

**Full Technical Docs:** [`01_FULL_TRAJECTORY.md`](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/docs/01_FULL_TRAJECTORY.md) · [`02_MODELS_AND_STRATEGIES.md`](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/docs/02_MODELS_AND_STRATEGIES.md) · [`03_STACKING_AND_NEGATIVE_RESULTS.md`](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/docs/03_STACKING_AND_NEGATIVE_RESULTS.md) · [`POSTMORTEM_SCORES.md`](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/results/POSTMORTEM_SCORES.md) · [`Vast.ai Billing Screenshot`](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/figures/fig4_vast_compute_bill.png)
