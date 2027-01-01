# 16th Place (Solo) in S6E12: Capturing The Signal

*First Kaggle competition, solo top 20 (16th / 3,524), with a zero-public-models track matching my best finish.*

## In short

I finished 16th out of 3,524 solo in my first Kaggle competition. Two independent final submissions tied at the same rank: a blend that included public predictions, and a strictly zero-public track trained from scratch on one shared `StratifiedKFold(5, shuffle=True, random_state=42)` split.

Because I learned a lot from public discussions and shared predictions during the month, I open-sourced my December 30 models and stacks mid-run so others could build on them too. Seeing those models help in the final writeups of Michael Jan (6th), Masaya Kawamata (19th), Alen Sheriyazdanov (22nd), and `@aravindantr` (36th) was a great way to wrap up.

Links (all datasets use the same 5-fold split):
- Companion notebook (full runnable code): [`s6e12_16th_place_capturing_the_signal.ipynb`](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/notebooks/s6e12_16th_place_capturing_the_signal.ipynb)
- GitHub repository (scripts, figures, and longer notes): https://github.com/solusops/kaggle-s6e12-16th-place
- Clean 5-fold OOF and test bank (23 models + final ensembles): https://www.kaggle.com/datasets/anshumansingh001/s6e12-16th-place-clean-oof-bank
- December 30 open-sourced sets: [GAM-offset neural nets & gated stacks](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-r383-r385) · [stacker arms & shallow GLM-start trees](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-final-375v2-and-380) · [RankGauss 5-fold suite](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-361v3-22u-rg-5f) · [RankLogit 5-fold suite](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-361v3-22u-rl-5f)

## How the run unfolded

Early gains came from moving onto one unified 5-fold split and adding non-tree families. Mid-month gains came from multi-order generative transformers and self-supervised pretraining on the original 5,000-row table. Near the end, fitted stackers stalled, and small fixed-scale orthogonal corrections pushed the score into the top 20.

![20-Day Modeling Trajectory](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig1_trajectory.png)

## Five model families

I kept a hard wall between TabPFN inputs and label-trained models. TabPFN-4 only saw label-free features: raw columns plus row log-likelihood ratios and per-field surprisals from generative models pretrained on the original 5,000-row table alone. Zero out-of-fold predictions and zero competition target encodings went in. Each distinct feature view ran with a single seed (`n_estimators=2`) and used all 699,689 training rows as context at test time.

On the supervised side, I trained five separate families on the same 5 folds:

1. Foundation and in-context models: multi-view TabPFN-4 and TabICL-v2.
2. Multi-order generative and masked transformers: GPT-2 Small, Medium, and Large, GPT-Neo-125M, plain-English storyteller serializations, and a masked-field BCE transformer. Changing column order and objective helped much more than adding seeds.
3. GAM-offset neural nets: 3-seed PLR-SwiGLU ResMLP and TabM trained as residuals over an out-of-fold regularized GAM logit, plus cross-backbone field-LLR hybrids.
4. Shallow GLM-start trees: depth-2 XGBoost, 4-leaf LightGBM, and depth-3 CatBoost boosted from a regularized linear margin.
5. Core tabular GBDTs and sequence/FT transformers.

![Own Exact 5-Fold Backbones](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig2_flagship_families.png)

![Cross-Family Spearman Diversity and 414 Model Inventory](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig3_diversity_and_inventory.png)

## Late-stage ensembling without fitting weights

Once the five-family base matured, ordinary Level-2 stackers stopped helping. Ridge, logistic regression, hill climbing, and neural meta-learners all flattened out or overfit, even on strictly clean 5-fold OOFs. When strong models sit at 0.994 to 0.998 rank correlation, fitting unconstrained meta-weights inverts a near-singular error covariance matrix and turns estimation noise into huge offsetting weights.

In the last two days I switched to a zero-fit residual method built around four steps and a shuffle check (runnable implementation in the companion notebook):

```python
# Computed independently per fold on OOF and on test, using zero target labels.

# 1. Cubic orthogonalization: strip monotonic warp along base score z
v_orth = v - fit_poly3(v, on=z)

# 2. Disagreement trust gate: down-weight model m where peers disagree
e = m - z
g = -(e * std(peers - z))
step_gate = scale_sd(g - fit_linear(g, on=e), sd=0.005)

# 3. Fixed-scale negative cancel: hedge correlated bias without fitting covariance
step_cancel = scale_sd(-(m - z), sd=0.006)

# 4. Pure-noise check: measure AUC loss if the step turns out to be pure noise on test
noise_cost = auc(y, z + shuffle(step_oof) * (std(step_test) / std(step_oof))) - auc(y, z)
```

Why this worked:

- Cubic orthogonalization isolates rank order inside tied score bands. ROC-AUC ignores any monotonic warp of `z`, and raw disagreement terms like `|TabICL - TabPFN|` bend along `z` (models agree in the tails and split near `z = 0`). Projecting out `[1, z, z^2, z^3]` per fold and on test removes that curve warp, keeps OOF-to-test scale near `1.00`, and only reorders rows with similar base scores.
- Trust gating shifts weight away from outliers without spending label degrees of freedom. Gating `(m - z)` by committee spread reduces a model's influence on contested rows while using zero target labels to build the direction.
- Tiny fixed negative weights cancel shared error safely. When a model shares systematic bias with the base ensemble (`Cov(e_model, e_base) > 0`), subtracting a small fraction lifts AUC. Non-negative blenders miss this and free ridge fits blow up on collinear columns; locking the scale to `0.005` to `0.008` OOF SD gave `+1.05u` across all 5 folds (`sdR = 1.006`) on the zero-public track.
- Cross-vocabulary field-LLR shifts add tokenizer signal. Comparing a row's `monthly_income` log-likelihood ratio between full-English-vocab and pruned-vocab (1,474-token) Stage-1 models, cubic-orthogonalized at `0.003` SD, captured density cues missed by trees and single-tokenizer models.
- The shuffle check catches hidden leverage early. Near an AUC peak, random noise of scale `sigma` costs `O(sigma^2)` AUC. Shuffling a step and scaling by `sdR = std(test) / std(oof)` measures the exact downside if it fails to transfer. That test explained why our uncapped 10-fold dipole and Direct-AUC stackers failed: normalizing differences between correlated 10-fold models hid 350% gross 10-fold exposure and carried `-33u` to `-79u` of pure-noise risk. Our zero-fit steps carried under `-2u` of noise risk while adding `+1.65u` across all 5 folds (`sdR = 1.034`), and capping gross 10-fold exposure at 0.4% removed the collapse completely.

![Strategy Post-Mortem: Small Zero-Fit Steps vs High-Leverage Stacking](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig4_strategy_postmortem.png)

![Gross 10-Fold Exposure and Shuffle Pure-Noise Cost](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig5_exposure_and_noise.png)

## Hardware and speed tradeoffs

I split workloads across three tiers: Vast.ai RTX 5090 (32 GB) and A100 (40/80 GB) for generative transformers, Stage-1 scorers, the masked transformer, and GAM-offset neural nets; free Colab A100 and L4 (24 GB) for extra storyteller folds, ModernNCA, semi-supervised GPT-2, and TabICL-v2; and a local RTX 3060 (12 GB) plus CPU for TabPFN-4 views, shallow GLM-start trees, and stacking audits.

| Setting | Speedup / Benefit | Tradeoff |
|---|---|---|
| `bf16` + `TF32` + `torch.compile` + SDPA | Over 2x faster GPT-2 training and scoring on RTX 5090 and A100 | Kept VRAM under 90%, required fixed tensor shapes |
| Pruned 1,474-token vocab vs full English vocab | Trained 24-layer GPT-2 Medium across all 999k rows fast | Full English vocab was slower but gave richer digit splits on income and tenure |
| `K = 4` vs `K = 6` scoring orders (`batch = 512..1024`) | Cut Colab L4 per-fold scoring from ~90 min to ~55 min | Safely cleared the 2-hour session cutoff with virtually identical ranks |
| TabPFN-4 single seed (`n_estimators = 2`) | 4x faster on the local RTX 3060 | Bagging seeds hurt stack diversity anyway, so single seed won on both speed and score |
| `float32` stacking matrices + auto checkpoint sync | Halved local RAM (`2.7 GB` to `1.3 GB`) and lost zero Colab folds | Tiny numerical margin, negligible vs `float64` |

![Multi-Tier GPU Fleet and Acceleration Engineering](https://raw.githubusercontent.com/solusops/kaggle-s6e12-16th-place/main/figures/fig6_gpu_fleet_and_acceleration.png)

## What held me back

By the final day I had the materials ready: five diverse model families, label-free Stage-1 forensics, multi-view TabPFN-4, GAM-offset neural nets, and multi-order generative transformers. I simply ran out of time at the end to tune and combine them properly.

Most of that lost time happened earlier in the month. I spent too many runs on early-stopping leakage variants, mixed-fold or unverified public banks, and uncapped 10-fold stacks. Only after expensive runs did I catch those leaks, tear the contaminated stacks apart, and rebuild from scratch on exact 5-fold validation. The rebuild saved the finish and gave me a solo zero-public track in the top 20, but left very little clock for the strongest late models.

Next time I will lock one split on day one, cap gross exposure at every stage (even for fixed-weight steps), check provenance before touching any external OOF, and keep a clean zero-public track running from start to finish.

## Thanks

For a first competition, I owe a lot to people who shared openly:

- Chris Deotte, Psi, gezi, narsil, Isaiah Pressman, and Maciej Sypetkowski, whose past writeups and tabular transformer ideas shaped almost every major bet here.
- GoodPJW (`goodpjw2008`), Altan, Ole-Jakob, Masaya Kawamata, Darius Afshar (`dariushafshar`), vedant26s, next2060, megayak, sarath02003, dhananjayk2609, and lucifer19 for open discussions, shallow GLM-start tree recipes, fixed-order generative transformers, and CV benchmarks.
- My friend on the leaderboard, for sharing his CV-to-LB gap rule when I needed a sanity check against overfit stacks.
- Michael Jan, Masaya Kawamata, Alen Sheriyazdanov, and `@aravindantr`, for the mentions and for putting my December 30 models to good use.

Longer notes and logs: [`01_FULL_TRAJECTORY.md`](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/docs/01_FULL_TRAJECTORY.md) · [`02_MODELS_AND_STRATEGIES.md`](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/docs/02_MODELS_AND_STRATEGIES.md) · [`03_STACKING_AND_NEGATIVE_RESULTS.md`](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/docs/03_STACKING_AND_NEGATIVE_RESULTS.md) · [`POSTMORTEM_SCORES.md`](https://github.com/solusops/kaggle-s6e12-16th-place/blob/main/results/POSTMORTEM_SCORES.md)
