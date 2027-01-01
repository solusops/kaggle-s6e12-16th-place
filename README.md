# 16th Place (0.83910 Private / 0.83912 Unselected Clean Track): $128.79, 5 Orthogonal Families, and a 159-Submission Shakeup Post-Mortem

**Kaggle Playground Series S6E12 — Predicting Employee Attrition (ROC-AUC) — 16th / 3,524 teams (Top 0.45%)**

I finished **16th / 3,524** (`0.83910` Private) with two completely different final submissions that tied to five decimal places:

- **Track 1 (Incremental MaxGain):** `A1_27u_CB008_V33_income7` — `0.83926` Public → **`0.83910` Private**
- **Track 2 (100% Own Exact `SKF5-42`, zero public models):** `A2_rebuilt_clean_own5f_v2` — `0.83921` Public → **`0.83910` Private**

After the deadline I late-scored **94 unsubmitted candidates** (bringing our full scored record to **159 submissions**) and uncovered two results worth sharing openly:

1. Our **100% own, zero-fit clean track (`A2_rebuilt_clean_absPFN_g3`)** scored **`0.83912` Private** (`0.83921` Public — only a `-9u` shakeup drop), which would have been **sole 12th** and `1e-5` behind 9th.
2. Every single **10-fold dipole / local-band Direct-AUC stack (`C2–C7`)** we built on the final night gained `+10u` to `+32u` on 5-fold OOF and **lost `-5u` to `-21u` on Private LB** — a linear slope of **`-0.72u` Private for every `+1u` OOF**.

I spent **$128.79** on Vast.ai (`$111.94` GPU, `$9.24` bandwidth, `$7.61` storage) over the final 10 days alongside free Colab L4/A100 sessions and a local RTX 3060. Since the compute is already paid for — and four of my Dec 30 relay datasets accidentally went public anyway and ended up helping `@aravindantr` jump to 36th — I cleaned up the entire pipeline and released the real Dec 31 work properly.

---

## Public Artifacts (All Aligned on Exact `SKF5-42`)

- **GitHub (all training scripts, stacking builders, 159-sub table & high-res figures):** https://github.com/solusops/kaggle-s6e12-16th-place

| Kaggle Dataset | Contents | Best Private LB |
|---|---|---:|
| [**S6E12 16th Place Clean OOF & Test Bank**](https://www.kaggle.com/datasets/anshumansingh001/s6e12-16th-place-clean-oof-bank) | **23 curated own `SKF5-42` L1 backbones** (TabPFN-4 `V1/V2/V19/V33`, TabICL-v2, GPT-2 S/M/L, GPT-Neo-125M, M23 BCE, `#383` GAM-offset ResMLP & TabM, `#394/#394v2` Field-LLR hybrids, `#380` GLM-start trees) + winning ensembles + `folds_skf5_42.npy` + 159-sub post-mortem | **0.83910 – 0.83912** |
| [**S6E12 GAM-Offset Neural Nets & Gated Post-Proc (`r383-r385`)**](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-r383-r385) | 3-seed `#383` GAM-offset PLR-SwiGLU ResMLP & TabM-k16 + `#385` income-gated / EB DirectAUC *(cited in 36th-place writeup)* | 0.83906 – 0.83907 |
| [**S6E12 Two-Track Stacker Arms & GLM-Start Trees (`375v2-380`)**](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-final-375v2-and-380) | 5 stacking arms (`BlendMT`, `DirectAUC`, `Bagged HillClimb`, `LAPS`, `ZeroDOF`) on Clean & MaxGain tracks + `#380` checkpoints | 0.83904 – 0.83907 |
| [**S6E12 RankGauss 5-Fold Endgame Stacker Suite (`361v3-rg`)**](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-361v3-22u-rg-5f) | 25 RankGauss L2/L3 meta-ensemble variants across 5 folds *(cited in 36th-place writeup)* | 0.83906 |
| [**S6E12 RankLogit 5-Fold Endgame Stacker Suite (`361v3-rl`)**](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-361v3-22u-rl-5f) | 25 RankLogit L2/L3 meta-ensemble variants across 5 folds *(cited in 36th-place writeup)* | 0.83906 |

---

## 1. Strict Role Separation & Five Orthogonal Model Families

The single best engineering decision we made was splitting the pipeline into two hard roles:

- **Role 1 (100% label-free inputs to TabPFN-4):** Zero competition OOFs, zero competition target encoding, zero ridge bloat. Instead, we fed TabPFN-4 compact views built from **Stage-1 original-5k generative LLRs and per-field surprisal forensics** (`#410`, `#412`, `#415`). Every TabPFN-4 view used `n_estimators=2`, a single seed per distinct view (`V1`, `V2`, `V19`, `V33_Compact_All4Scales`), and the **full 699,689-row context** at test time. Bagging extra TabPFN seeds actually hurt in stacking, while distinct label-free views helped.
- **Role 2 (L1 Diversity Across 5 Genuine Families):**
  1. **Foundation / ICL:** TabPFN-4 (`V1`, `V2`, `V19` `0.83669`, `V33` `0.83579` with `sp(V19)=0.99415`) and TabICL-v2 (`559k` context, `0.83281`).
  2. **Multi-Order Generative & Masked Transformers:** GPT-2 Small/Medium/Large (`#345`, `#391D`, `#393`, `#408` exact English storyteller), GPT-Neo-125M, and M23 BCE masked-field transformer (`#411`). Varying serialization orders and objectives (`target-first`, `target-anywhere`, random `K=8`) beat repeated seeds by a wide margin.
  3. **GAM-Offset Neural Architectures:** `#383` PLR-SwiGLU ResMLP (`0.83708`) and TabM-k16 (`0.83717`) trained on top of an out-of-fold GAM offset prior, plus `#394` cross-backbone field-LLR disagreement TabM (`0.83721`) and `#394v2` 7-backbone hybrids.
  4. **Ultra-Shallow GLM-Start Trees (`#380`):** depth-2/3 XGBoost, LightGBM, and CatBoost initialized from regularized linear offsets (`0.83713`).
  5. **Core Tabular GBDTs + FT/Seq Transformers** (`0.83727 – 0.83747`).

![Flagship Models and Compute Breakdown](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig3_flagship_models_and_compute.png)

All 23 curated backbones are in the flagship Kaggle dataset with `test_std / oof_std` verified inside `[0.95, 1.02]`.

---

## 2. Shakeup Anatomy: Why Pure Exact `SKF5-42` Beat Public-Bank Stacks

![Public vs Private LB Shakeup Across 159 Submissions](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig1_public_vs_private_shakeup.png)

On Public LB, our 100%-own clean track (`A2`) trailed `A1` MaxGain by `5–7u` (`0.83921` vs `0.83926–0.83928`). On Private LB, `A2` dropped only `9–11u` while public-bank blends dropped `16–20u`:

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

Once the base ensemble hit `0.83909` Private, aggressive L2/L3 re-fitting stopped helping — **even on 100% own exact 5-fold models** (`A2_v3` gained `+11.19u` OOF via OwnParAUC ridge and dropped `-4u` to `-6u` on Private LB). What actually transferred were tiny, fixed-scale, cubic-orthogonalized steps:

- On **Track 2 (`A2`)**: orthogonal `|e_PFN|` + 3-family gate (`0.83912` Private).
- On **Track 1 (`A1_27u_CB008_V33_income7`, `0.83910` Private, `+6u` over Dec 30 `Sub5` `0.83904`)**: four small steps totaling **1.2% of base SD** — signed anti-weight (`-0.008 SD`) on `#394v2_cb_hybrid`, a `0.6x` extension of the already-transferred `antiQ + absPFN` steps, `TabPFN-4 V33_Compact_All4Scales`, and the within-row `monthly_income` LLR difference (mean of 2 new full-vocab backbones minus mean of 5 older backbones, `0.003 SD`, cubic-orthogonalized per fold). Every step held `sdR = 0.979` and `rankR = 0.934`.

---

## 3. The Expensive Lesson: How +32u OOF Became −21u Private LB

![OOF Gain vs Actual Private LB Delta](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig2_oof_vs_private_postmortem.png)

In the final hours we built a family of `C2–C7` candidates using common-mode dipoles and local-band Direct-AUC ridge across public 10-fold models evaluated on our 5-fold `SKF5-42` split. They passed every local diagnostic we ran: `+16.4u` to `+32.1u` OOF, `5/5` folds across `SKF42 / rs7 / rs2026`, `7/7` ID blocks, strongest on the commonest 20% of rows, and even **zero fitted L2 weights** on `C4_Clean_ZeroL2_Super`.

We spent one exploration slot on `C5plusGPU_MaxGain` (`+21.9u` OOF) at 04:40 IST. It dropped **`-12u` on Public LB (`0.83915`)** and **`-14u` on Private LB (`0.83895`)**. Post-mortem scoring all 18 `C2–C7` variants revealed why even zero-L2 `C4` (`0.83899` Private) crashed:

- Reverse-engineering the effective standardized weights revealed **349.6% gross 10-fold exposure** (`+189.2%` positive / `-160.4%` negative) hidden inside a benign `+28.8%` net weight.
- Normalizing differences between `0.995+`-correlated 10-fold predictions (`A - B`) to fixed standard deviations multiplies tiny fold-overlap errors by 20x–50x. On test rows, where fold overlap vanishes, that amplified difference becomes pure variance (`-23u` pure-noise penalty in shuffle tests).
- When we tested the exact same HPVTE 10-fold hypothesis with **gross exposure hard-capped at 0.4%** (`A1_27u_income7_plus_HPVTEcap`), Private LB held completely steady at **`0.83910`**.

---

## 4. Takeaways I'm Carrying Forward

1. **Enforce gross exposure caps across every stage — including fixed zero-fit differences.** Net weight lies when correlated models cancel.
2. **Never let a 10-fold OOF touch a 5-fold selection loop**, even without fitting L2 weights.
3. **Keep a strictly 100%-own exact-split Clean Track alive to the finish line.** Public-bank blends lost `16–20u` Public→Private; our pure `SKF5-42` track lost only `9–11u` and quietly beat every MaxGain stack on Private LB.
4. **Add an automated unauthenticated `HTTP 404` check after every `kaggle datasets create`.** Learned that one the hard way on Dec 30!

---

## Repository Structure & Deep-Dive Docs

**Full Technical Documentation:**
- [**`docs/01_FULL_TRAJECTORY.md`**](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/docs/01_FULL_TRAJECTORY.md) — Complete Act I–VI chronological timeline (Dec 12 → Jan 1, `0.83872 → 0.83912` Private across 65 official + 94 post-mortem submissions).
- [**`docs/02_MODELS_AND_STRATEGIES.md`**](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/docs/02_MODELS_AND_STRATEGIES.md) — All 7 model families (414 clean own `SKF5-42` models across 264 experiment runs), Role-1 synthetic forensics, and per-family bagging/parity rules.
- [**`docs/03_STACKING_AND_NEGATIVE_RESULTS.md`**](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/docs/03_STACKING_AND_NEGATIVE_RESULTS.md) — Every stacking/post-processing method, negative-weight cancellation, and complete negative-results table with exact Private LB proof.

```text
├── docs/
│   ├── 01_FULL_TRAJECTORY.md                   # Complete 20-day chronological progression
│   ├── 02_MODELS_AND_STRATEGIES.md             # All 7 model families, Role 1/2 & bagging rules
│   └── 03_STACKING_AND_NEGATIVE_RESULTS.md     # Stacking wins, C2–C7 failure proof & diagnostics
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

*Code: [MIT License](LICENSE) · Datasets: CC0-1.0*
