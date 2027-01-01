# Playground Series S6E12 — 16th Place (0.83910 / 0.83912 Private)

**Predicting Employee Attrition (ROC-AUC) — 16th / 3,524 teams (Top 0.45%)**  
*Unselected 100%-own clean track (`A2_rebuilt_clean_absPFN_g3`) scored **0.83912 Private** (sole 12th equivalent, 1e-5 behind 9th).*

This repository shares the training scripts, zero-fit orthogonal ensembling code, public Kaggle OOF/test banks, and a 159-submission Public-vs-Private post-mortem from our `$128.79` Vast.ai sprint.

---

## Public Kaggle Datasets

All 5 public datasets share the exact same 5-fold stratified split (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`):

| Dataset | Contents | Best Private LB |
|---|---|---:|
| [**S6E12 16th Place Clean OOF & Test Bank**](https://www.kaggle.com/datasets/anshumansingh001/s6e12-16th-place-clean-oof-bank) | **23 curated own `SKF5-42` L1 backbones** (TabPFN-4 `V1/V2/V19/V33`, TabICL-v2, GPT-2 S/M/L, GPT-Neo-125M, M23 BCE, `#383` GAM-offset ResMLP & TabM, `#394/#394v2` Field-LLR hybrids, `#380` GLM-start trees) + winning ensembles + `folds_skf5_42.npy` + 159-sub post-mortem | **0.83910 – 0.83912** |
| [**S6E12 GAM-Offset Neural Nets & Gated Post-Proc (`r383-r385`)**](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-r383-r385) | 3-seed `#383` GAM-offset PLR-SwiGLU ResMLP & TabM-k16 + `#385` income-gated / EB DirectAUC *(cited in 36th-place writeup)* | 0.83906 – 0.83907 |
| [**S6E12 Two-Track Stacker Arms & GLM-Start Trees (`375v2-380`)**](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-final-375v2-and-380) | 5 stacking arms (`BlendMT`, `DirectAUC`, `Bagged HillClimb`, `LAPS`, `ZeroDOF`) on Clean & MaxGain tracks + `#380` checkpoints | 0.83904 – 0.83907 |
| [**S6E12 RankGauss 5-Fold Endgame Stacker Suite (`361v3-rg`)**](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-361v3-22u-rg-5f) | 25 RankGauss L2/L3 meta-ensemble variants across 5 folds *(cited in 36th-place writeup)* | 0.83906 |
| [**S6E12 RankLogit 5-Fold Endgame Stacker Suite (`361v3-rl`)**](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-361v3-22u-rl-5f) | 25 RankLogit L2/L3 meta-ensemble variants across 5 folds *(cited in 36th-place writeup)* | 0.83906 |

---

## Core Architecture & Findings

### 1. Shakeup Anatomy Across 159 Scored Submissions
We ran two parallel tracks throughout the final week:
- **Track 2 Clean (`A2`):** strictly 100% own exact `SKF5-42` models, zero public models, zero 10-fold models, zero L2/L3 fitting on the final steps.
- **Track 1 MaxGain (`A1`):** incremental, capped-exposure steps on top of our live anchor using new GPU backbones (`#394v2`, `TabPFN-4 V33`, 7-backbone full-vocab income LLRs).

![Public vs Private LB Shakeup Across 159 Submissions](figures/fig1_public_vs_private_shakeup.png)

On Public LB, `A2` trailed `A1` by `5–7u` (`0.83921` vs `0.83926–0.83928`). On Private LB, `A2` dropped only `9–11u` while public-bank blends dropped `16–20u`:

| Submission | Track | Public LB | **Private LB** | Pub→Priv Drop | Status |
|---|---|---:|---:|---:|---|
| `A2_rebuilt_clean_absPFN_g3.csv` | 100% Own `SKF5-42` (zero-fit) | 0.83921 | **0.83912** | −9u | Post-mortem (12th equiv.) |
| `A2_frozen_local.csv` | 100% Own `SKF5-42` | 0.83923 | **0.83911** | −12u | Post-mortem |
| `A1_27u_CB008_V33_income7.csv` | Incremental MaxGain | 0.83926 | **0.83910** | −16u | **Submitted Final (16th)** |
| `A2_rebuilt_clean_own5f_v2.csv` | 100% Own `SKF5-42` (zero-fit) | 0.83921 | **0.83910** | −11u | **Submitted Final (16th)** |
| `A1_27u_income7_plus_HPVTEcap.csv` | MaxGain + 0.4% capped 10f | 0.83926 | **0.83910** | −16u | Post-mortem |
| `A1_26u_antiQ_absPFN_g3.csv` | Live `27u` anchor | 0.83927 | 0.83909 | −18u | Submitted |
| `A1_26u_antiQ_local.csv` | Highest Public LB | **0.83928** | 0.83908 | −20u | Post-mortem |
| `A2_rebuilt_clean_own5f_v3.csv` | Own `SKF5-42` + OwnParAUC ridge | 0.83915 | 0.83906 | −9u | Post-mortem (fitted ridge hurt −4u) |
| `A1_27u_C4_Clean_ZeroL2_Super.csv` | Zero-L2 10f dipoles (`+16.4u` OOF) | 0.83909 | 0.83899 | −10u | Post-mortem (−11u collapse) |
| `A1_27u_C5plusGPU_MaxGain.csv` | Fitted 10f+5f ParAUC (`+21.9u` OOF) | 0.83915 | 0.83895 | −20u | Submitted exploration (−15u) |
| `A1_27u_C6_MaxGain_MultiScale.csv` | Multi-scale 10f+5f (`+32.1u` OOF) | 0.83908 | **0.83889** | −19u | Post-mortem (−21u collapse) |

---

### 2. Why +32u OOF Meant −21u Private LB (The 10-Fold Exposure Post-Mortem)
Between 02:30 and 04:40 IST on the final night, we explored common-mode dipoles and local-band Direct-AUC ridge (`C2–C7`) using public 10-fold models evaluated on our 5-fold `SKF5-42` split. Every single variant looked extraordinary on OOF (`+10u` to `+32u`, `5/5` folds, `7/7` ID blocks, strongest on common rows) — and **every single one collapsed on Private LB (`−0.72u` Private per `+1u` OOF)**.

![OOF Gain vs Actual Private LB Delta](figures/fig2_oof_vs_private_postmortem.png)

Reverse-engineering `build_C5_final_candidates.py` explained the failure completely:
- Normalizing differences between highly correlated 10-fold predictions (`corr > 0.995`) to prescribed standard deviations created **349.6% gross 10-fold exposure** (`+189.2%` positive / `−160.4%` negative) hidden inside a benign-looking `+28.8%` net weight.
- Even **zero-L2-fit `C4`** (`0.83899` Private) crashed `−11u` because selecting and normalizing 10-fold differences on a 5-fold OOF grid amplifies fold-overlap leakage and test-time variance.
- By contrast, capping 10-fold gross exposure to **0.4%** (`A1_27u_income7_plus_HPVTEcap.csv`) kept Private LB intact at `0.83910`.

---

### 3. Five Truly Orthogonal Model Families & `$128.79` Compute Budget
Every clean L1 model respected strict role separation:
- **Role 1 (100% label-free inputs to TabPFN-4):** zero competition OOFs, zero competition target encoding, only original-5k generative LLRs and surprisal forensics (`#410`, `build_role1_synthetic_forensics.py`), single seed + `n_estimators=2` + full `699,689`-row context at test time.
- **Role 2 (L1 ensemble diversity):** generative multi-order GPT-2/GPT-Neo storytellers (`#391D`, `#393`, `#408`), M23 masked-field BCE transformer (`#411`), GAM-offset neural nets (`#383`, `#394`, `#394v2`), TabICL-v2 (`559k` context), and ultra-shallow GLM-start trees (`#380`).

![Flagship Models and Compute Breakdown](figures/fig3_flagship_models_and_compute.png)

Total Vast.ai spend from Dec 21 to Jan 1 was **$128.79** (`$111.94` GPU, `$9.24` bandwidth, `$7.61` storage — see [`figures/fig4_vast_compute_bill.png`](figures/fig4_vast_compute_bill.png)), supplemented by free Colab L4/A100 sessions and a local RTX 3060.

---

## Repository Structure

```text
├── figures/
│   ├── fig1_public_vs_private_shakeup.png      # 159-submission Public vs Private shakeup
│   ├── fig2_oof_vs_private_postmortem.png      # OOF gain vs Private LB collapse (-0.72u/u)
│   ├── fig3_flagship_models_and_compute.png    # 11 flagship backbones + $128.79 Vast breakdown
│   └── fig4_vast_compute_bill.png              # Vast.ai billing verification screenshot
├── results/
│   ├── all_159_submissions.csv                 # Every official + post-mortem scored submission
│   ├── l1_model_catalog.csv                    # 23 published SKF5-42 L1 models (OOF AUC + stdR)
│   ├── winning_ensembles_catalog.csv           # Top ensembles (0.83909–0.83912 Private)
│   ├── leaderboard_top50.csv                   # Final competition top-50 snapshot
│   └── POSTMORTEM_SCORES.md                    # Complete sorted tables & notes
└── src/
    ├── models/                                 # Training & Role-1 feature scripts (391–415)
    ├── stacking/                               # Winning zero-fit incremental & A2 builders
    └── postmortem/                             # Figure generator & negative-result C5/C7 scripts
```

## License
Code is released under the [MIT License](LICENSE); Kaggle datasets are released under **CC0-1.0**.
