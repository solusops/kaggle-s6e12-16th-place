# 16th Place (Solo) in S6E12: Capturing The Signal

*First Kaggle competition, solo Top 20 (16th / 3,524), with a strictly 100%-own zero-public-models track matching our best finish.*

## Results & Companion Artifacts

- **Final Rank:** **16th / 3,524 (Solo, Top 0.45%)** in Kaggle Playground Series S6E12 (*Predicting Employee Attrition*).
- **Two Independent Final Tracks Tied:** Our **100%-Own Zero-Public-Models Track** (strictly trained from scratch on one exact 5-fold split) matched our **Incremental Max-Gain Track** to five decimal places.
- **Open-Sourced for the Community:** Because I learned so much from public discussions and shared ideas during my first competition, I open-sourced our Dec 30 endgame models and stackers mid-sprint so others could build on them too (great seeing `@aravindantr` use them for 36th), and I am now releasing the full clean model bank, training scripts, and companion notebook.

**Links (all datasets share the exact same 5-fold stratified split):**
- **Companion Notebook (attached to this writeup & in repo):** [`s6e12_16th_place_capturing_the_signal.ipynb`](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/notebooks/s6e12_16th_place_capturing_the_signal.ipynb)
- **GitHub Repository (all scripts, figures & deep-dive docs):** https://github.com/solusops/kaggle-s6e12-16th-place
- **Clean Flagship OOF & Test Bank (23 orthogonal L1 backbones + final ensembles):** https://www.kaggle.com/datasets/anshumansingh001/s6e12-16th-place-clean-oof-bank
- **GAM-Offset Neural Nets & Gated Post-Processing:** https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-r383-r385
- **Two-Track Stacker Arms & Ultra-Shallow GLM-Start Trees:** https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-final-375v2-and-380
- **5-Fold Meta-Ensemble Suites:** [RankGauss](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-361v3-22u-rg-5f) · [RankLogit](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-361v3-22u-rl-5f)

---

## 1. The 20-Day Trajectory

Every meaningful leap came from adding a genuinely different model family or tightening validation hygiene, rather than squeezing extra trees out of the same feature table. Switching from early blends to a strict unified 5-fold spine drove the first major jump, multi-order generative transformers and self-supervised pretraining drove the second, and tiny zero-fit orthogonal gates carried us into the Top 20.

![20-Day Modeling Trajectory](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig1_trajectory.png)

---

## 2. Five Orthogonal Model Families & Strict Role Separation

We split the pipeline into two strict roles so foundation models never saw leaky target features:

- **Role 1 (100% Label-Free Inputs to TabPFN-4):** Zero out-of-fold predictions and zero competition target encoding. We pretrained Stage-1 generative models on the original reference table across four model scales, extracted label-free row log-likelihood ratios and per-field surprisals, and fed compact orthogonal views into **TabPFN-4** (single seed per distinct view, full 699k training context at test time).
- **Role 2 (Level-1 Diversity Across Five Distinct Families):**
  1. **Foundation & In-Context Learning:** Multi-view TabPFN-4 and TabICL-v2.
  2. **Multi-Order Generative & Masked Transformers:** GPT-2 Small, Medium, and Large, GPT-Neo-125M, English storyteller serializations, and a masked-field BCE transformer. Varying column serialization order and objective beat extra random seeds every time.
  3. **GAM-Offset Deep Tabular Neural Nets:** 3-seed PLR-SwiGLU ResMLP and TabM trained on top of an out-of-fold regularized GAM logit prior, plus cross-backbone field-LLR neural hybrids.
  4. **Ultra-Shallow GLM-Start Trees:** Depth-2 XGBoost, 4-leaf LightGBM, and depth-3 CatBoost boosted from regularized linear offsets.
  5. **Core Tabular GBDTs & Sequence/FT Transformers.**

![Flagship Own Exact 5-Fold Backbones](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig2_flagship_families.png)

![Cross-Family Spearman Diversity and 414 Model Inventory](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig3_diversity_and_inventory.png)

---

## 3. What Transferred vs What Overfit

Once our five-family base matured, aggressive Level-2 re-fitting stopped generalizing, even on strictly clean own 5-fold models. Three lightweight, fixed-scale strategies transferred cleanly:

- **Zero-Fit Orthogonal Disagreement Gates:** Cubic-orthogonalized disagreement signals between foundation models (TabPFN-4 / TabICL-v2) and the core ensemble gave our cleanest gains on the zero-public track.
- **Negative-Weight Error Cancellation:** Standard non-negative blending misses models whose value comes from canceling correlated systematic bias. Small negative weights on specific correlated backbones improved out-of-fold ranking pairs without inflating test variance.
- **Within-Row Field Evidence Shifts:** Comparing per-field `monthly_income` log-likelihood ratios between full-vocab generative backbones and pruned-vocab backbones added an orthogonal lift when cubic-orthogonalized per fold.

By contrast, testing common-mode dipoles and local-band Direct-AUC ridge across 10-fold models evaluated on our 5-fold grid looked huge on CV yet regressed on unseen test data. Reverse-engineering the effective weights showed that normalizing differences of highly correlated 10-fold models hid **350% gross 10-fold exposure** inside a modest net weight. Hard-capping gross 10-fold exposure to **0.4%** eliminated the regression, and a simple **shuffled-step pure-noise test** flagged every over-leveraged candidate ahead of time.

![Strategy Post-Mortem: Small Zero-Fit Steps vs High-Leverage Stacking](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig4_strategy_postmortem.png)

![Gross 10-Fold Exposure and Shuffle Pure-Noise Cost](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig5_exposure_and_noise.png)

---

## 4. GPU Fleet, Acceleration & Practical Tradeoffs

Running generative transformers, neural nets, and foundation models on 1M total rows as a solo competitor meant treating hardware efficiency as a first-class engineering problem across three compute tiers:

- **Vast.ai RTX 5090 (32 GB Blackwell) & A100 (40 / 80 GB):** Heavy generative transformers (GPT-2 Small/Medium/Large, GPT-Neo-125M, exact English Storytellers), Stage-1 original-5k LLR/surprisal scorers, M23 BCE masked transformer, GAM-offset neural nets, and 7-backbone Field-LLR hybrids.
- **Free Colab A100-40GB & L4 (24 GB):** Auxiliary multi-order Storyteller folds, ModernNCA, GenPure semi-supervised transformer, and TabICL-v2 runs, protected by automated event-driven checkpoint banking to Kaggle datasets so session reclaims lost zero finished folds.
- **Local RTX 3060 (12 GB) & CPU:** Label-free TabPFN-4 multi-view inference, ultra-shallow GLM-start trees, and fast parity/noise-cost stacking audits.

**Key Acceleration Settings & Tradeoffs:**
- **Mixed Precision & Kernel Fusion (`bf16` + `TF32` + `torch.compile` + SDPA Flash Attention):** Cut GPT-2 training and scoring wall-clock by over 2x on RTX 5090 and A100 while keeping peak VRAM strictly under 90%.
- **Pruned 1474 Vocab vs Full English Vocab:** Pruning vocabulary to 1,474 domain tokens unlocked fast 24-layer GPT-2 Medium training across all 999k transductive rows; full English vocabulary traded speed for richer numerical tokenization on income and tenure fields.
- **Scoring Order Count `K` & Batch Sizing (`score_batch = 512 to 1024`):** On Colab L4, reducing scoring orders from `K=6` to `K=4` with TF32 cut per-fold scoring from ~90 minutes (risking the 2-hour session timeout) to ~55 minutes with full rank parity.
- **TabPFN-4 Single-Seed Discipline (`n_estimators=2`):** Avoiding seed bagging made TabPFN-4 4x faster and actually improved ensemble diversity compared to bagged seeds.
- **Float32 CPU Gram Vectorization:** Keeping `(1M x 400+)` audit and stacking matrices in `float32` halved RAM footprint (`2.7 GB -> 1.3 GB`) for instant local iteration.

![Multi-Tier GPU Fleet and Acceleration Engineering](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig6_gpu_fleet_and_acceleration.png)

---

## 5. Conclusion & Honest Limitations

By the final day we had all the real materials ready: five genuinely orthogonal model families, label-free Stage-1 generative forensics, multi-view TabPFN-4, GAM-offset neural nets, and multi-order generative transformers. The honest truth is that **we simply ran out of time at the end to properly tune and combine them**.

The biggest limitation was self-inflicted earlier in the month: too much time and GPU runway went into early-stopping (ES) leakage variants, mixed-fold or no-provenance public banks, and uncapped 10-fold dipole experiments. Only after expensive runs did I diagnose those leaks, disassemble the contaminated stacks, and rebuild cleanly from scratch on exact 5-fold validation. That cleanup saved our finish and gave us a Top 20 solo zero-public track, but it left very little clock to optimize our strongest late-landing models.

For my next competition, the blueprint is clear from Day 1: lock one canonical split, enforce gross exposure caps across every stage (even zero-fit steps), verify provenance before touching any external prediction, and keep a strictly clean 100%-own track running from start to finish.

---

## 6. Thank You

As a first-time Kaggle competitor, none of this would have happened without the generosity of this community:

- **Chris Deotte, Psi, gezi, narsil, Isaiah Pressman, and Maciej Sypetkowski:** Your past writeups, tabular transformer insights, and validation discipline shaped almost every major architectural bet we made.
- **GoodPJW (`goodpjw2008`), Altan, Ole-Jakob, Masaya Kawamata, Darius Afshar (`dariushafshar`), vedant26s, next2060, megayak, sarath02003, dhananjayk2609, and lucifer19:** Thank you for pushing S6E12 forward with open discussions, GLM-start shallow tree recipes, fixed-order generative transformers, masked pretraining ideas, and honest CV/LB benchmarks.
- **My friend on the leaderboard:** Thank you for sharing your CV-to-LB gap diagnostic rule when I needed a reality check against inflated stacks.
- **And `@aravindantr`:** Great seeing our open-sourced Dec 30 models put to good use in your 36th-place writeup.

**Full Deep-Dive Docs:** [`01_FULL_TRAJECTORY.md`](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/docs/01_FULL_TRAJECTORY.md) · [`02_MODELS_AND_STRATEGIES.md`](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/docs/02_MODELS_AND_STRATEGIES.md) · [`03_STACKING_AND_NEGATIVE_RESULTS.md`](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/docs/03_STACKING_AND_NEGATIVE_RESULTS.md) · [`POSTMORTEM_SCORES.md`](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/results/POSTMORTEM_SCORES.md)
