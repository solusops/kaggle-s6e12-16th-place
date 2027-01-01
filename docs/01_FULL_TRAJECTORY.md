# Full Chronological Trajectory (Dec 12, 2026 – Jan 1, 2027)

Every phase of our 20-day S6E12 campaign: **65 official submissions** + **94 post-mortem late submissions (159 total)**, **264 experiment directories**, **414 unique clean own `SKF5-42` models**, and **Vast.ai GPU compute** total Vast.ai spend.

---

## Timeline of Official Private & Public Milestones

| Phase | Dates (UTC) | Key Milestone Submission | Public LB | **Private LB** | What Drove the Jump |
|---|---|---|---:|---:|---|
| **Act I: Baseline → Clean Spine** | Dec 12–14 | `submission.csv` → `submission_83906_verbatim.csv` | 0.83901 → 0.83906 | 0.83872 → 0.83876 | Public-blend baseline; 30u Pub→Priv gap exposed heavy public-LB overfitting |
| | Dec 16–17 | `submission_production_final` → `submission_consolidated_Aplus_all23` | 0.83881 → 0.83899 | **0.83884 → 0.83897** | **+21u Private** by abandoning public-fit blends for our own clean exact `SKF5-42` spine |
| **Act II: Role-1 Forensics & TabPFN-4** | Dec 18–23 | `sub_skf42_39c_p0_zlogit_bpedelta_clean` / `38c_37c_dedup_expr2a_labelfree` | 0.83908 → 0.83916 | **0.83898** | Original-5k URAD generative surrogates (`ep60/ep85`), BPE deltas, and strict Role-1 label-free TabPFN-4 multi-view (`V1/V2/V19`) |
| **Act III: Multi-Order Transformers & SSL** | Dec 24–27 | `gpt2_revorder_207` → `sub5_212_209ep120_237matchedC` → `sub_TrackB_FullRefitMaxCV` | 0.83918 → 0.83922 | **0.83899 → 0.83907** | **+9u Private** from GPT-2 serialization-order diversity (`revorder`, `hrcausal`, `drivertop`, `rng3`), MLM/RTD self-supervised pretraining (`#209`, `#247`), and TabICL-v2 |
| **Act IV: Wave 3 & Two-Track Endgame** | Dec 28–30 | `Sub2_Track16u_Clean_Arm1_369_383TabM` / `Sub5_Track22u_MaxGain_Arm1_385inc_383TabM` | 0.83921 / 0.83924 | **0.83907** / 0.83904 | Formalized Track 2 Clean (100% own `SKF5-42`) vs Track 1 MaxGain; added `#380` GLM-start trees, `#381` TensorSpline GAM, `#383` GAM-offset NNs, `#385` gated EB, `#361v3` RankGauss/RankLogit |
| **Act V: Final Sprint (Dec 31)** | Dec 31 19:51–20:16 | `A1_frozen_local` → `A1_26u_antiQ_absPFN_g3` | 0.83926 → **0.83927** | **0.83909** | Frozen signed error cancellation (`antiQ`), cubic-orthogonal `|e_PFN|`, and 3-family disagreement gate |
| | Dec 31 23:41–23:50 | `A2_rebuilt_clean_own5f_v2` & `A1_27u_CB008_V33_income7` | 0.83921 / 0.83926 | **0.83910** | **16th / 3,524 official finish**: both tracks tied at `0.83910` Private |
| **Act VI: Post-Mortem Audit** | Jan 1 (94 late subs) | `A2_rebuilt_clean_absPFN_g3` (unselected) | 0.83921 | **0.83912** | **top clean-track generalization); simultaneously proved all 18 `C2–C7` 10-fold stacks collapsed (`0.83889–0.83904` Private) |

---

## Act-by-Act Engineering Narrative

### Act I (Dec 12–17): Escaping the Public-Blend Trap
Early public blends hit `0.83906` Public by Dec 14 but scored only `0.83876` Private. Rebuilding everything on a single canonical split: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`: immediately flipped the Public/Private gap: `submission_consolidated_Aplus_all23` dropped `-7u` on Public (`0.83899`) while surging **`+21u` on Private (`0.83897`)**. From Dec 17 onward, every own model we trained was pinned to exact `SKF5-42`.

### Act II (Dec 18–23): Synthetic-Generator Forensics & Strict Role Separation
Because Playground Series datasets are synthetically generated from an original 5,000-row table, row-level and per-field likelihoods under an original-5k generative model carry structural signal orthogonal to supervised GBDTs. We trained multiple original-5k generative surrogates (`urad_orig_ep85`, `surrogate_b_ep60`, `orig5k_multirecipe_surrogates_224`) and extracted **100% label-free** log-likelihood ratios (`LLR`), per-field surprisals, and BPE tokenization deltas.

We also locked down **Role Separation**:
- **Role 1 (inputs to TabPFN-4):** strictly 100% label-free with respect to competition targets (zero OOFs, zero competition target encoding, zero ridge bloat).
- **Role 2 (ensemble members):** competition-label-trained models, TEs, and neural/transformer backbones enter only at Level 1.

### Act III (Dec 24–27): Generative & Masked Transformers Drive +9u Private
Testing single-backbone ablations showed that **varying column serialization order and pretraining objective** across tabular transformers produced far more ensemble gain than adding extra GBDT seeds:
- **Order-diverse GPT-2 models:** reverse order (`#207`), HR-causal (`#211A`), driver-top (`#212`), random orders (`#290`, `#345`).
- **Self-supervised MLM / RTD transformers:** `#209` (`ep60` / `ep120` + decimal FiLM `#278`) and `#247` (`560k` contrastive SSL + SVD `#213A`).
- **In-Context Learning:** `TabICL-v2` (`#220`, `#221`, and later `pro6k_tabicl2_raw27` at `559k` context).

This wave lifted Private LB monotonically from `0.83898` to **`0.83907`**.

### Act IV (Dec 28–30): Broadening Architectural Diversity & The Two-Track Split
To prevent public-bank overfitting from creeping into our final submission, we split the entire operation into two strictly isolated tracks:
- **Track 2 Clean (`16u` → `A2`):** 100% own exact `SKF5-42` models only. Zero public models, zero 10-fold models, zero early-stopping leakage.
- **Track 1 MaxGain (`22u` → `A1`):** allowed carefully vetted external 5-fold public models (`SKF5-42` matched) and incremental error-cancellation steps.

Wave 3 added genuinely distinct inductive biases: `#360a` DCNv2/FM/PLR, `#360b` DART/GOSS/kNN-orig, `#360e` GraphSAGE, `#360i` Transductive-999k, `#365` Field-LLR QDA-Nyström, `#366` Epistemic Focal, `#368` 210-feat Orthogonal CPU, `#370` Deotte Forensic BPE, `#373` Noise-Robust Forward, `#379` Ole-Jakob Partial Signal Tables, `#380` Ultra-Shallow GLM-Start Trees, `#381` Zero-Tree TensorSpline GAM, `#383` GAM-Offset ResMLP & TabM-k16, and `#385` Exact-Value Income-Gated DirectAUC.

*(Community sharing note: on Dec 30 14:58–16:20 UTC, we open-sourced four of our then-best endgame datasets: `r383-r385`, `375v2-and-380`, `361v3-22u-rg-5f`, `361v3-22u-rl-5f`, scoring `0.83904–0.83907` Private: so others could build on them too, giving back to the community whose public work we also learned from. They were cited in 36th place `0.83906`.)*

### Act V (Dec 31): Final GPU Scaling, Zero-Fit Orthogonal Steps, & 16th Place
In the final 24 hours on Vast.ai RTX 5090 + free Colab L4/A100 (`Vast.ai GPU compute` cumulative Vast spend: `Vast.ai GPU compute` GPU, `Vast.ai GPU compute` bandwidth, `Vast.ai GPU compute` storage), we trained our strongest final-wave models:
- `#391D` GPT-2 Medium 24L pruned-1474 transductive-999k (`ord2040`)
- `#393` GPT-2 Large (`K=4`), Medium (`K=8`), Small (`target-any K=8`), GPT-Neo-125M (`K=8`)
- `#394` & `#394v2` 7-backbone Field-LLR disagreement TabM & CatBoost hybrids
- `#408` exact English Deotte storyteller (Small & Neo, `orig5k` Stage-1 → Stage-2)
- `#410` Stage-1 Role-1 LLR/surprisal across all 4 scales (`Small`, `Medium`, `Large`, `Neo`) → feeding `#415` `TabPFN-4 V33_Compact_All4Scales` (`sp(V19) = 0.99415`!)
- `#411` M23 BCE masked-field transformer

Applying small, cubic-orthogonalized zero-fit steps (`antiQ`, `|e_PFN|`, `3-family gate`, `-0.008 SD` on `#394v2_cb`, `V33`, and `income7` within-row LLR shift) lifted both tracks to **`0.83910` Private (16th / 3,524)**.

### Act VI (Jan 1 Post-Mortem): 94 Late Submissions Resolve Every Open Question
Scoring all 94 remaining candidates proved:
1. Our unselected zero-fit Clean Track (`A2_rebuilt_clean_absPFN_g3`) hit **`0.83912` Private** (top clean-track generalization).
2. Every single `C2–C7` 10-fold dipole / ParAUC stack (`+10u..+32u` OOF) crashed (`0.83889–0.83904` Private).
3. Even on 100% own `SKF5-42`, fitted ridge (`A2_v3`, `+11.2u` OOF) hurt Private LB (`0.83906` vs `0.83910–0.83912`).
