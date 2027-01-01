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

## 3. Our Late-Endgame Algorithm: Zero-Fit Orthogonal Gating & Error Cancellation

Once our five-family base matured, every conventional Level-2 stacker (ridge, logistic regression, hill climbing, neural meta-learners) stalled or overfit, even on strictly clean own 5-fold models. With strong families correlated at `0.994` to `0.998`, fitting unconstrained meta-weights hits the classic Bates-Granger forecast combination puzzle: inverting a near-singular error covariance matrix amplifies estimation noise into massive offsetting positive and negative weights that memorize fold artifacts.

What unlocked our late-stage boost was a personally developed, label-free ensembling method built around four tight primitives and a hard safety gate:

```python
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

def orth_cubic(v, z, segments):
    """Strip monotonic calibration warp independently inside each fold and test."""
    out = np.empty_like(v, dtype=np.float64)
    for j in segments:
        X = np.column_stack([np.ones(len(j)), z[j], z[j] ** 2, z[j] ** 3])
        out[j] = v[j] - X @ np.linalg.lstsq(X, v[j], rcond=None)[0]
    return out

def scale_step(v, n_train, scale=0.005):
    return scale * v / max(v[:n_train].std(), 1e-12)

def trust_gate(m, z, peers, segments, n_train, scale=0.005):
    """Zero-fit uncertainty gate: down-weight model m specifically where peers disagree."""
    out = np.empty_like(z, dtype=np.float64)
    for j in segments:
        e = m[j] - z[j]
        spread = np.column_stack([p[j] - z[j] for p in peers]).std(axis=1)
        g = -e * spread
        X = np.column_stack([np.ones(len(j)), e])
        out[j] = g - X @ np.linalg.lstsq(X, g, rcond=None)[0]
    return scale_step(out, n_train, scale)

def negative_cancel(m, z, n_train, scale=0.006):
    """Fixed-scale negative weight to cancel correlated systematic bias without covariance blowup."""
    return scale_step(-(m - z), n_train, scale)

def audit_step(y, z, step, fold_idx):
    """Gate every step by 5-fold consistency, OOF-to-test parity, and pure-noise cost."""
    n = len(y)
    base_auc = roc_auc_score(y, z[:n])
    delta_u = (roc_auc_score(y, z[:n] + step[:n]) - base_auc) * 1e5
    fold_u = [(roc_auc_score(y[j], z[j] + step[j]) - roc_auc_score(y[j], z[j])) * 1e5 for j in fold_idx]
    sdr = step[n:].std() / max(step[:n].std(), 1e-12)
    rank_oof = (rankdata(z[:n] + step[:n]) - rankdata(z[:n])) / n
    rank_tst = (rankdata(z[n:] + step[n:]) - rankdata(z[n:])) / (len(z) - n)
    rank_r = rank_tst.std() / max(rank_oof.std(), 1e-12)
    rng = np.random.default_rng(42)
    noise_u = (roc_auc_score(y, z[:n] + rng.permutation(step[:n]) * sdr) - base_auc) * 1e5
    return dict(delta_u=delta_u, folds=fold_u, sdR=sdr, rankR=rank_r, pure_noise_u=noise_u)
```

**Why this method worked and gave consistent gains:**

- **Cubic Orthogonalization Isolates Pure Within-Iso-Score Ranking Signal (`orth_cubic`):** ROC-AUC is invariant to any strictly monotonic transform of the base score `z`. Raw disagreement signals like `|TabICL - TabPFN|` or committee spread are naturally curved along `z` (models agree in the extreme tails and disagree near the decision boundary `z ~ 0`). Adding them raw mostly warps calibration and injects variance. Projecting out `[1, z, z^2, z^3]` separately per fold and on test removes all rank-redundant curve warp and leaves only the component that **reorders tied-score rows** by cross-family agreement, while preserving near-1.00 OOF-to-test scale parity (`sdR = 0.97` to `1.01`).
- **Zero-Fit Trust Gating Spends Zero Label Degrees of Freedom (`trust_gate`):** Standard blending assigns every model one static global weight across all 700k employees. Gating a model's deviation `(m - z)` by cross-family committee spread `-(m - z) * spread` and residualizing out linear `(m - z)` dynamically shifts trust away from overconfident outliers only on contested rows. Because zero target labels are used to construct the direction, it cannot overfit a meta-learner.
- **Fixed-Scale Negative-Weight Error Cancellation (`negative_cancel`):** Under Bates-Granger correlated-error theory, subtracting a small fraction of a correlated backbone acts like a hedge that cancels shared systematic error whenever `Cov(e_model, e_ensemble) > 0`. Conventional non-negative blenders (`w >= 0`) miss this completely, while unconstrained OLS/ridge blenders blow up from covariance noise. Locking the step to a tiny fixed standard deviation (`0.005` to `0.008` OOF SD) captured clean error cancellation across all 5/5 folds (`+1.05u`, `sdR = 1.006` on our 100%-own zero-public track) with zero instability.
- **Within-Row Cross-Vocabulary Field-LLR Evidence Shifts:** Comparing per-field `monthly_income` log-likelihood ratios between full-English-vocab Stage-1 generative backbones and pruned-vocab (1,474-token) backbones, strictly within each row with zero target pooling and cubic-orthogonalized per fold (`0.003` SD), extracted subtle tokenizer-dependent conditional-density cues that neither trees nor a single tokenizer saw alone.
- **Shuffled-Step Pure-Noise Cost Gate (`audit_step`):** Near an AUC optimum, random noise of scale `sigma` costs `O(sigma^2)` ROC-AUC. Replacing any candidate step with a row-shuffled copy scaled by `sdR` measures the exact downside if the step fails to transfer. This single check exposed why high-leverage 10-fold dipole and Direct-AUC stackers collapsed on unseen test data: normalizing differences between highly correlated 10-fold models hid **350% gross 10-fold exposure** and carried `-33u` to `-79u` of pure-noise risk. By contrast, our zero-fit orthogonal steps carried under `-2u` of pure-noise risk while gaining `+1.65u` across all 5/5 folds (`sdR = 1.034`), and hard-capping gross 10-fold exposure to **0.4%** eliminated the regression completely.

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
