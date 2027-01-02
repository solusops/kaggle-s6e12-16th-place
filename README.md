# 16th Place (Solo) in S6E12: Capturing The Signal

*First Kaggle competition, solo top 20 (16th / 3,524), with a zero-public-models track matching my best finish.*

## In short

I finished 16th out of 3,524 solo in my first Kaggle competition. Two separate final picks tied at the same rank: a blend using public models, and a strictly zero-public track trained from scratch on one shared `StratifiedKFold(5, shuffle=True, random_state=42)` split.

Because I learned a lot from public discussions during the month, I open-sourced my December 30 models and stacks mid-run so others could use them too. It was great seeing them help in the final writeups of Michael Jan (6th), Masaya Kawamata (19th), Alen Sheriyazdanov (22nd), and `@aravindantr` (36th).

- Companion notebook (full runnable code): [`s6e12_16th_place_capturing_the_signal.ipynb`](https://github.com/SolusOppa/kaggle-s6e12-16th-place/blob/main/notebooks/s6e12_16th_place_capturing_the_signal.ipynb)
- GitHub repo (scripts, figures, and full notes): https://github.com/SolusOppa/kaggle-s6e12-16th-place
- Clean 5-fold OOF and test bank (23 models + final ensembles): https://www.kaggle.com/datasets/anshumansingh001/s6e12-16th-place-clean-oof-bank
- December 30 open-sourced datasets: [GAM-offset neural nets & gated stacks](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-r383-r385) · [stacker arms & shallow GLM-start trees](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-final-375v2-and-380) · [RankGauss 5-fold](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-361v3-22u-rg-5f) · [RankLogit 5-fold](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-361v3-22u-rl-5f)

## How the run unfolded

Early gains came from moving to one unified 5-fold split and adding non-tree families. Mid-month gains came from multi-order generative transformers and pretraining on the original 5,000-row table. In the last two days, fitted stackers stalled, and small fixed-scale orthogonal steps carried the score into the top 20.

![20-Day Modeling Trajectory](https://raw.githubusercontent.com/SolusOppa/kaggle-s6e12-16th-place/main/figures/fig1_trajectory.png)

## Five model families

TabPFN-4 never saw a single competition label feature: no OOFs and no target encoding. It only took raw columns plus label-free row log-likelihood ratios and per-field surprisals from generative models pretrained on the original 5,000 rows alone. Each view used one seed (`n_estimators=2`) and all 699,689 training rows as context at test time.

Across the same 5 folds, I trained five separate families:

1. In-context foundation models: multi-view TabPFN-4 and TabICL-v2.
2. Multi-order generative and masked transformers: GPT-2 Small/Medium/Large, GPT-Neo-125M, plain-English storyteller runs, and a masked-field BCE transformer. Changing column order and objective beat adding seeds every time.
3. GAM-offset neural nets: 3-seed PLR-SwiGLU ResMLP and TabM trained as residuals on an OOF regularized GAM logit, plus cross-backbone field-LLR hybrids.
4. Shallow GLM-start trees: depth-2 XGBoost, 4-leaf LightGBM, and depth-3 CatBoost boosted from a linear margin.
5. Core tabular GBDTs and sequence/FT transformers.

![Own Exact 5-Fold Backbones](https://raw.githubusercontent.com/SolusOppa/kaggle-s6e12-16th-place/main/figures/fig2_flagship_families.png)

![Cross-Family Spearman Diversity and 414 Model Inventory](https://raw.githubusercontent.com/SolusOppa/kaggle-s6e12-16th-place/main/figures/fig3_diversity_and_inventory.png)

## Late-stage ensembling without fitting weights

Once the five-family base matured, ridge, logistic regression, hill climbing, and neural stackers all stalled or overfit. When strong models sit at 0.994 to 0.998 rank correlation, fitting unconstrained meta-weights inverts a near-singular error covariance matrix and amplifies noise into large offsetting weights.

In the last two days I switched to a zero-fit residual method built from four small steps and a shuffle check (full code in the companion notebook):

```python
# Computed per fold on OOF and separately on test, with zero labels.
v_orth      = v - fit_poly3(v, on=z)                         # 1. strip warp along z
step_gate   = scale_sd(resid( -(m - z) * std(peers - z) ), 0.005)  # 2. peer-spread gate
step_cancel = scale_sd( -(m - z), 0.006 )                    # 3. fixed negative hedge
noise_cost  = auc(y, z + shuffle(step_oof) * sdR) - auc(y, z)      # 4. pure-noise check
```

Why it worked:

- Stripping `[1, z, z^2, z^3]` per fold and on test removes rank-redundant curve warp from signals like `|TabICL - TabPFN|` and cross-vocab `monthly_income` LLR shifts, so they only reorder rows with similar base scores `z`.
- Weighting `(m - z)` by peer disagreement shifts influence away from outliers on contested rows without spending a single label degree of freedom.
- Subtracting a tiny fixed fraction (`0.005` to `0.008` OOF SD) of a correlated backbone cancels shared bias without fitting an unstable covariance inverse (`+1.05u` across 5/5 folds, `sdR = 1.006` on the zero-public track).
- Near an AUC peak, random noise of scale `sigma` costs `O(sigma^2)`. Shuffling a step and scaling by `sdR = std(test) / std(oof)` caught why uncapped 10-fold stacks collapsed: normalizing tight differences hid 350% gross 10-fold exposure (`-33u` to `-79u` noise risk). Our zero-fit steps carried under `-2u` risk for `+1.65u` across 5/5 folds (`sdR = 1.034`), and capping 10-fold exposure at 0.4% fixed the collapse.

![Strategy Post-Mortem: Small Zero-Fit Steps vs High-Leverage Stacking](https://raw.githubusercontent.com/SolusOppa/kaggle-s6e12-16th-place/main/figures/fig4_strategy_postmortem.png)

![Gross 10-Fold Exposure and Shuffle Pure-Noise Cost](https://raw.githubusercontent.com/SolusOppa/kaggle-s6e12-16th-place/main/figures/fig5_exposure_and_noise.png)

## Hardware and speed tradeoffs

Work ran across three tiers: Vast.ai RTX 5090 (32 GB) and A100 (40/80 GB) for generative transformers, Stage-1 scorers, and GAM-offset nets; free Colab A100 and L4 (24 GB) for extra storyteller folds, ModernNCA, semi-supervised GPT-2, and TabICL-v2; and a local RTX 3060 (12 GB) + CPU for TabPFN-4, shallow trees, and audits.

| Setting | Gain | Tradeoff |
|---|---|---|
| `bf16` + `TF32` + `torch.compile` + SDPA | >2x faster GPT-2 on 5090/A100 | Kept VRAM <90%, fixed tensor shapes |
| 1,474-token pruned vs full English vocab | Fast 24-layer GPT-2 Medium on 999k rows | Full vocab was slower but kept finer income/tenure digit splits |
| `K = 4` vs `K = 6` orders (`batch = 512..1024`) | Colab L4 scoring cut from ~90m to ~55m | Cleared the 2h timeout with matching ranks |
| TabPFN-4 single seed (`n_estimators = 2`) | 4x faster on local RTX 3060 | Bagging seeds hurt stack diversity anyway |
| `float32` stacking + auto checkpoint sync | Halved local RAM (`1.3 GB`), zero lost Colab folds | Negligible precision diff vs `float64` |

![Multi-Tier GPU Fleet and Acceleration Engineering](https://raw.githubusercontent.com/SolusOppa/kaggle-s6e12-16th-place/main/figures/fig6_gpu_fleet_and_acceleration.png)

## What held me back

By the last day I had the pieces ready, just not enough clock left to tune and combine them well. Most of the wasted time happened earlier in the month on early-stopping leakage variants, mixed-fold or unverified public banks, and uncapped 10-fold stacks. Catching those leaks after expensive runs forced a full teardown and clean 5-fold rebuild from scratch. That rebuild saved the finish and gave me a solo zero-public top-20 track, but left almost no runway for the strongest late models.

## Thanks

- Chris Deotte, Psi, gezi, narsil, Isaiah Pressman, and Maciej Sypetkowski, whose past writeups and tabular transformer work shaped most of my choices.
- GoodPJW (`goodpjw2008`), Altan, Ole-Jakob, Masaya Kawamata, Darius Afshar (`dariushafshar`), vedant26s, next2060, megayak, sarath02003, dhananjayk2609, and lucifer19 for open discussions, shallow GLM-start trees, fixed-order GPT-2 runs, and honest CV benchmarks.
- My friend on the leaderboard, for his CV-to-LB gap sanity check against overfit stacks.
- Michael Jan, Masaya Kawamata, Alen Sheriyazdanov, and `@aravindantr`, for the kind mentions and for putting my December 30 models to good use.

Full notes and logs: [`01_FULL_TRAJECTORY.md`](https://github.com/SolusOppa/kaggle-s6e12-16th-place/blob/main/docs/01_FULL_TRAJECTORY.md) · [`02_MODELS_AND_STRATEGIES.md`](https://github.com/SolusOppa/kaggle-s6e12-16th-place/blob/main/docs/02_MODELS_AND_STRATEGIES.md) · [`03_STACKING_AND_NEGATIVE_RESULTS.md`](https://github.com/SolusOppa/kaggle-s6e12-16th-place/blob/main/docs/03_STACKING_AND_NEGATIVE_RESULTS.md) · [`POSTMORTEM_SCORES.md`](https://github.com/SolusOppa/kaggle-s6e12-16th-place/blob/main/results/POSTMORTEM_SCORES.md)
