# Complete Model Families, Feature Views & Training Strategies

Across the competition we trained and logged **414 unique clean own `SKF5-42` models** spanning **7 distinct inductive-bias families** (264 experiment directories). Our flagship public Kaggle dataset ([`s6e12-16th-place-clean-oof-bank`](https://www.kaggle.com/datasets/anshumansingh001/s6e12-16th-place-clean-oof-bank)) publishes the **23 cleanest, highest-diversity L1 backbones** ready for direct benchmarking.

---

## Bagging, Context & Parity Standards (By Family)

We enforced strict per-family training and OOF→Test parity rules (`std(test)/std(oof)` verified within `±4%`, zero single-seed full-data refits except TabPFN-4):

| Family | Seed / Bagging Rule | Test Inference Rule | Key Lesson Learned |
|---|---|---|---|
| **TabPFN-4** | **1 seed per distinct view**, `n_estimators=2` (NEVER bag seeds or sweep `n_estimators` — extra seeds hurt in stacking!) | Single fit with full **`699,689`-row context** | Distinct **label-free Role-1 views** (`V1`, `V2`, `V19`, `V33`) beat seed bagging every time |
| **Generative & Masked Transformers** (`GPT-2`, `GPT-Neo`, `M23`, `GenTF`) | 1 seed per distinct serialization order / objective (`target-first`, `target-anywhere`, random `K=8`, `ord2040`, BCE masked) | 5-fold model averaging (`test_folds.mean(0)`) | **Highest-ROI diversity family**; order & objective diversity beat repeated seeds |
| **Deep Tabular NNs** (`TabM`, `ResMLP`, `RealMLP`, `HALNet`, `FT`) | 2–3 seeds averaged into **one** member column | 5-fold × 3-seed averaging | Training on top of an OOF **GAM offset prior** (`#383`) gave massive solo + ensemble lift |
| **GBDTs** (`XGB`, `LGB`, `CatBoost`) | 5-fold averaging (or 3 seeds averaged into **one** column; never enter multiple seeds as separate L2 cols) | 5-fold averaging | **Ultra-shallow GLM-start trees (`#380`: depth 2/3, 4 leaves)** added orthogonal diversity to deep trees |
| **Linear / GAM / GAR / QDA / Spline** | Deterministic (or 5-inner-seed ridge average for GAR) | 5-fold averaging | Clean low-variance anchors (`#381` TensorSpline GAM, `#365` QDA-Nyström, `#379` partial tables) |

---

## Detailed Inventory of All 7 Families

### Family 1: Foundation / In-Context Learning (`TabPFN-4` & `TabICL-v2` — 24+ runs)
- **Strict Role-1 Guard:** Zero competition OOFs, zero competition target encoding, zero Ridge `hinge_*`/`oh_*` bloat. Every input feature is 100% label-free with respect to competition targets.
- **Role-1 Synthetic Forensics (`build_role1_synthetic_forensics.py`, `#410`, `#412`, `#415`):**
  - Pretrained Stage-1 generative models on the original 5,000-row table across 4 scales (`GPT-2 Small`, `Medium`, `Large`, `GPT-Neo-125M`).
  - Extracted label-free per-row LLR, per-order NLL statistics, and per-field surprisal/LLR tables across all 999,556 train+test rows.
  - Built compact orthogonal feature views (`V1`, `V2`, `V19`, `V20`, `V21_zerollm`, `V33_Compact_All4Scales`).
- **Flagship Published Models:**
  - `tabpfn4_v1_699k` (`0.83669`), `tabpfn4_v19_699k` (`0.83669`), `tabpfn4_v2_699k` (`0.83657`), `tabpfn4_v33_all4scales` (`0.83579`, `sp(V19) = 0.99415` — strong diversity!).
  - `tabicl2_raw27_559k` (`0.83281`, `stdR = 0.9995`, 559k context) — weaker solo but high disagreement signal (`|TabICL − V19|`).

### Family 2: Generative Tabular Transformers (`GPT-2` & `GPT-Neo` — 53 unique models)
- **Core Idea:** Serialize each employee row into structured tokens or English sentences (following Deotte's S6E10 storyteller recipe), pretrain Stage-1 on original 5k (or transductive 999k unlabeled rows), fine-tune Stage-2 on competition folds, and score both class log-likelihood ratios and **per-field LLRs** across `K` column permutations.
- **Key Runs:**
  - `#207 / #211A / #212 / #290 / #345`: Multi-order bank (`revorder`, `hrcausal`, `drivertop`, `rng3–5`, `gpt2_multiorder_core` = `0.83747`).
  - `#391D`: Pruned-1474 vocab GPT-2 Medium 24L transductive-999k (`ord2040`, `391_gptneo_storyteller_k24_fieldllr.py`).
  - `#393`: 4-backbone suite — `GPT-2 Large` (`target-first K=4`), `GPT-2 Medium` (`target-first K=8`), `GPT-2 Small` (`target-anywhere K=8`), `GPT-Neo-125M` (`target-first K=8`).
  - `#408`: Exact full-vocab English storyteller (`Small` & `Neo`, `orig5k` Stage-1 → Stage-2, random `K=8`, `408_exact_deotte_storyteller_gpu.py`).
  - `#390`: Semi-supervised GenPure 8L-384 marginal-likelihood transformer (partial folds banked before Colab reclaim).

### Family 3: Masked / RTD / Self-Supervised Transformers (25 unique models)
- `#209 / #245 / #247 / #278`: MLM + Replaced Token Detection (RTD) pretraining on `560k–999k` rows (`ep60` & `ep120`), contrastive SSL (`#247a`), SVD projections (`#213A`), and decimal FiLM conditioning (`#278`).
- `#411`: Exact M23 BCE masked-field transformer (`411_deotte_m23_bce_masked_transformer.py`) — strong non-linear agreement signal with `#394v2`.

### Family 4: Deep Tabular Neural Networks & GAM-Offset Architectures (45 unique models)
- **`#383` GAM-Offset Neural Nets (published in `s6e12-endgame-r383-r385` & flagship bank):**
  - Fit an out-of-fold regularized GAM prior inside each fold, then train neural architectures on top of the GAM logit offset (3 seeds averaged):
  - `gam_offset_plr_swiglu_383` (`0.83708`, `stdR = 1.0000`)
  - `gam_offset_tabm_k16_383` (`0.83717`, `stdR = 1.0000`)
- **`#394` & `#394v2` Cross-Backbone Field-LLR Hybrids:**
  - Fed per-field LLR matrices and cross-backbone disagreements from 7 generative transformers (`#408 Small/Neo`, `#391D`, `#393 L/M/S/Neo`) into TabM (`#394` `0.83721`, `#394v2_tabm` `0.83449`) and CatBoost (`#394v2_cb` `0.83680`).
  - Crucially, `#394v2_cb` and the 7-backbone `monthly_income` LLR difference became two of the four winning steps in our final `0.83910` `income7` submission.
- **Other Neural Explorations:** `FT-Transformer` (`0.83737`), `Seq-Transformer` (`0.83582`), `HALNet`, `DCNv2`, `RealMLP`, `GraphSAGE` (`#360e`), `ModernNCA` (`#388`, partial folds banked on Colab A100).

### Family 5: GBDTs & Ultra-Shallow GLM-Start Trees (80 unique models)
- **Core Tabular GBDTs (`0.83727`):** XGBoost, LightGBM, CatBoost on engineered interaction, frequency, and OOF TE features.
- **`#380` Ultra-Shallow GLM-Start Trees (`0.83713`):** Depth-2 XGBoost, 4-leaf LightGBM, and depth-3 CatBoost (`masaya764069` recipe) boosted from regularized linear base margins — high stability and low variance.
- **Specialized GBDT Objectives:** DART/GOSS (`#360b`), Epistemic Focal (`#366`), 210-feat Orthogonal (`#368`), Forensic BPE (`#370`), Noise-Robust Forward (`#373`), Copula XGB (`#403`), EM LGB (`#402`).

### Family 6: Linear, GAM, GAR, QDA, Spline & Partial-Signal Tables (25 unique models)
- `#381` Zero-Tree TensorSpline BCE GAM (`0.83699`)
- `#365` Field-LLR QDA-Nyström
- `#379` Partial Signal Tables (decimal staircase NB, BPE income residual NB, exact-value residual NB)
- `#348` GAR LLR Ridge

### Family 7: Synthetic-Generator / Pairwise Forensic Models
- URAD multi-recipe surrogates (`#224`, `#347`), exact-value integer-step Empirical-Bayes (`#385`), and cross-order LLR variance probes (`#323`, `#330a`).
