# 16th Place (12th Unselected): Five Orthogonal Families, Zero-Fit Gates, and the 350% Leverage Trap

**Kaggle Playground Series S6E12: Predicting Employee Attrition**

## Results & Public Artifacts

- **Official Finish:** **16th / 3,524** (Top 0.45%), with two completely different final tracks tying to five decimal places: our **100%-Own Exact 5-Fold Clean Track** and our **Incremental Max-Gain Track**.
- **Unselected Best:** Our zero-fit **100%-Own Clean Track** (orthogonal disagreement gates on pure own 5-fold models) finished at **12th-place equivalent** in post-competition evaluation.
- **Open-Sourced Community Release:** Because I learned heavily from community shares throughout the competition, I open-sourced our Dec 30 endgame models and stackers mid-sprint so others could build on them too (great seeing `@aravindantr` stack them to 36th), and I am now releasing the full clean Dec 31 model bank, training scripts, and figures.

**Links (all datasets share the exact same 5-fold stratified split):**
- **GitHub (scripts, figures & full technical docs):** https://github.com/solusops/kaggle-s6e12-16th-place
- **Clean Flagship OOF & Test Bank (23 orthogonal L1 backbones + final ensembles):** https://www.kaggle.com/datasets/anshumansingh001/s6e12-16th-place-clean-oof-bank
- **GAM-Offset Neural Nets & Gated Post-Processing:** https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-r383-r385
- **Two-Track Stacker Arms & Ultra-Shallow GLM-Start Trees:** https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-final-375v2-and-380
- **5-Fold Meta-Ensemble Suites:** [RankGauss](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-361v3-22u-rg-5f) · [RankLogit](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-361v3-22u-rl-5f)

---

## 1. The 20-Day Trajectory

Every meaningful leap came from adding a genuinely different model family or cleaning up validation discipline, rather than squeezing extra trees out of the same feature table. Moving off early blends onto a strict unified 5-fold spine drove the first major jump, multi-order generative transformers and self-supervised pretraining drove the second, and tiny zero-fit orthogonal gates closed out the final push.

![20-Day Modeling Trajectory](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig1_trajectory.png)

---

## 2. Five Orthogonal Model Families & Strict Role Separation

We split the pipeline into two strict roles so foundation models never saw leaky target features:

- **Role 1 (100% Label-Free Inputs to TabPFN-4):** Zero out-of-fold predictions and zero competition target encoding. We pretrained Stage-1 generative models on the original reference table across four model scales, extracted label-free row log-likelihood ratios and per-field surprisals, and fed compact orthogonal views into **TabPFN-4** (single seed per distinct view, full 699k training context at test time).
- **Role 2 (L1 Diversity Across Five Distinct Families):**
  1. **Foundation & In-Context Learning:** Multi-view TabPFN-4 and TabICL-v2.
  2. **Multi-Order Generative & Masked Transformers:** GPT-2 Small, Medium, and Large, GPT-Neo-125M, English storyteller serializations, and a masked-field BCE transformer. Varying column order and training objective beat extra random seeds every time.
  3. **GAM-Offset Deep Tabular Neural Nets:** 3-seed PLR-SwiGLU ResMLP and TabM trained on top of an out-of-fold regularized GAM logit prior, plus cross-backbone field-LLR neural hybrids.
  4. **Ultra-Shallow GLM-Start Trees:** Depth-2 XGBoost, 4-leaf LightGBM, and depth-3 CatBoost boosted from regularized linear offsets.
  5. **Core Tabular GBDTs & Sequence/FT Transformers.**

![Flagship Own Exact 5-Fold Backbones](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig2_flagship_families.png)

![Cross-Family Spearman Diversity and 414 Model Inventory](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig3_diversity_and_inventory.png)

---

## 3. What Transferred: Small Zero-Fit Gates & Negative Error Cancellation

Once our five-family base matured, aggressive Level-2 re-fitting stopped generalizing, even when restricted strictly to our own exact 5-fold models. Three lightweight, fixed-scale strategies did transfer cleanly:

- **Zero-Fit Orthogonal Disagreement Gates:** Cubic-orthogonalized disagreement signals between foundation models (TabPFN-4 / TabICL-v2) and the core ensemble gave our cleanest generalization gains on the 100%-own track.
- **Negative-Weight Error Cancellation:** Standard non-negative blending ignores models whose value comes from canceling systematic bias. Assigning small negative weights to specific correlated backbones consistently improved out-of-fold ranking pairs without inflating test variance.
- **Within-Row Field Evidence Shifts:** Comparing per-field `monthly_income` log-likelihood ratios between newer full-vocab generative backbones and earlier pruned-vocab backbones added a small, orthogonal signal when cubic-orthogonalized per fold.

![Strategy Post-Mortem: Small Zero-Fit Steps vs High-Leverage Stacking](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig4_strategy_postmortem.png)

---

## 4. The 350% Leverage Trap (What Failed and Why)

On the final night we tested common-mode dipoles and local-band Direct-AUC ridge across 10-fold models evaluated on our 5-fold grid. Every variant looked remarkable on cross-validation and passed fold-consistency checks, yet **every single uncapped variant regressed on unseen test data**.

Reverse-engineering the effective weights explained why: normalizing differences between highly correlated 10-fold predictions hid **350% gross 10-fold exposure** inside a modest net weight. On unseen rows where fold overlap disappears, those multiplied differences turn into pure variance. When we capped gross 10-fold exposure to **0.4%**, the regression disappeared completely. A simple **shuffled-step pure-noise test** flagged every over-leveraged candidate in advance.

![Gross 10-Fold Exposure and Shuffle Pure-Noise Cost](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig5_exposure_and_noise.png)

---

## 5. Three Rules Carrying Forward

1. **Cap gross exposure across every stage**, including fixed zero-fit differences between correlated models.
2. **Keep 10-fold predictions out of 5-fold selection loops**, even without fitting stacker weights.
3. **Always keep a strictly 100%-own exact-split Clean Track running to the finish line.**

---

## 6. Compute Breakdown

![Vast.ai Compute Spend Breakdown (~$130)](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig6_vast_spend_pie.png)

**Full Documentation & Scripts:** [`01_FULL_TRAJECTORY.md`](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/docs/01_FULL_TRAJECTORY.md) · [`02_MODELS_AND_STRATEGIES.md`](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/docs/02_MODELS_AND_STRATEGIES.md) · [`03_STACKING_AND_NEGATIVE_RESULTS.md`](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/docs/03_STACKING_AND_NEGATIVE_RESULTS.md) · [`POSTMORTEM_SCORES.md`](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/results/POSTMORTEM_SCORES.md)
