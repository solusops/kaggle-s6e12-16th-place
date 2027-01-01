#!/usr/bin/env python3
"""Build 100% competition-target-free Role-1 Synthetic-Forensic features (~39 cols) for TabPFN-4 & carriers.

Strictly ZERO competition target labels (uses ONLY RAW27 of train+test and external orig5k):
  1. adv_log_p_orig: 5-fold domain classifier log-odds P(orig5k | x) vs synthetic (train+test), using 27 raw cols.
  2. orig_d1, orig_d5, orig_d10, orig_d30, orig_d1_over_d10, orig_d5_over_d30: exact distance to nearest orig5k rows
     in standardized 20-numeric + 7-one-hot-categorical space (weighted L2).
  3. orig_wknn10_y, orig_wknn30_y, orig_wknn100_y, orig_wknn30_std: Gaussian/IDW-weighted external orig5k attrition rate
     among nearest orig5k neighbors (zero competition labels!).
  4. orig_exact_lo_{col} (27 cols): smoothed external orig5k exact-value log-odds (m=10) + orig_unseen_exact_count +
     orig_exact_lo_sum + orig_exact_lo_std.
Outputs float32 arrays to agy_memory/night_20261224/role1_synthetic_forensics/.
"""
from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors

R = Path(r"I:\competitions\employee_attrition")
OUT = R / "agy_memory" / "night_20261224" / "role1_synthetic_forensics"
OUT.mkdir(parents=True, exist_ok=True)

RAW27 = [
    "age", "job_level", "monthly_income", "stock_option_level", "salary_hike_pct", "years_at_company",
    "total_working_years", "years_since_promotion", "num_prior_companies", "commute_minutes",
    "overtime_hours_per_week", "business_travel_days_per_year", "training_hours", "manager_support_score",
    "burnout_score", "engagement_score", "work_life_balance_score", "performance_rating", "last_review_score",
    "perceived_ai_job_risk", "gender", "marital_status", "education_level", "department", "job_role",
    "work_mode", "uses_ai_tools_at_work",
]
NUM20 = RAW27[:20]
CAT7 = RAW27[20:]


def main():
    t0 = time.time()
    tr = pd.read_csv(R / "data_raw" / "train.csv", usecols=RAW27)
    te = pd.read_csv(R / "data_raw" / "test.csv", usecols=RAW27)
    og = pd.read_csv(R / "_tmp" / "vast_bundle_346" / "bundle_346" / "orig5k" / "employee_attrition_hr_2026.csv")
    assert len(tr) == 699_689 and len(te) == 299_867 and len(og) == 5000
    y_og_raw = og["attrition"].astype(str).str.strip().str.lower()
    y_og = y_og_raw.map({"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0}).astype(np.float64).to_numpy()
    assert np.isfinite(y_og).all()
    og_x = og[RAW27].copy()

    # Align categorical codes across orig + train + test (strictly label-free wrt competition)
    all_df = pd.concat([og_x, tr, te], axis=0, ignore_index=True)
    for c in CAT7:
        s = all_df[c].astype(str)
        levels = sorted(s.unique().tolist())
        mp = {v: i for i, v in enumerate(levels)}
        all_df[c] = s.map(mp).astype(np.int32)
    for c in NUM20:
        all_df[c] = all_df[c].astype(np.float32)

    N_og, N_tr, N_te = len(og_x), len(tr), len(te)
    X_all_lgb = all_df.copy()
    for c in CAT7:
        X_all_lgb[c] = X_all_lgb[c].astype("category")

    # 1. Adversarial P(orig5k | x) via 5-fold LightGBM (orig=1 vs syn=0, ZERO competition labels!)
    y_dom = np.zeros(len(all_df), dtype=np.int8)
    y_dom[:N_og] = 1
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    adv_oof = np.zeros(len(all_df), dtype=np.float64)
    for fold, (ti, vi) in enumerate(skf.split(np.zeros(len(all_df)), y_dom)):
        clf = lgb.LGBMClassifier(
            n_estimators=250, learning_rate=0.05, num_leaves=31, min_child_samples=50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
            class_weight="balanced", n_jobs=8, random_state=42 + fold, verbose=-1,
        )
        clf.fit(X_all_lgb.iloc[ti], y_dom[ti])
        p = np.clip(clf.predict_proba(X_all_lgb.iloc[vi])[:, 1], 1e-6, 1 - 1e-6)
        adv_oof[vi] = np.log(p / (1.0 - p))
    adv_auc = float(roc_auc_score(y_dom, adv_oof))
    print(f"[1/3] adv_log_p_orig domain AUC={adv_auc:.5f} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Exact orig5k kNN distances + external orig5k weighted-kNN attrition probability
    num_all = all_df[NUM20].to_numpy(dtype=np.float32)
    mu = num_all[:N_og].mean(axis=0, keepdims=True)
    sd = np.maximum(num_all[:N_og].std(axis=0, keepdims=True), 1e-6)
    num_z = (num_all - mu) / sd
    cat_oh_list = []
    for c in CAT7:
        v = all_df[c].to_numpy(dtype=np.int32)
        k = int(v.max()) + 1
        oh = np.zeros((len(v), k), dtype=np.float32)
        oh[np.arange(len(v)), v] = 0.70710678  # Hamming mismatch = 1.0 squared distance
        cat_oh_list.append(oh)
    Z_all = np.concatenate([num_z] + cat_oh_list, axis=1).astype(np.float32)
    nn = NearestNeighbors(n_neighbors=100, algorithm="brute", metric="euclidean", n_jobs=8)
    nn.fit(Z_all[:N_og])

    N_comp = N_tr + N_te
    Z_comp = Z_all[N_og:]
    d1 = np.empty(N_comp, dtype=np.float32)
    d5 = np.empty(N_comp, dtype=np.float32)
    d10 = np.empty(N_comp, dtype=np.float32)
    d30 = np.empty(N_comp, dtype=np.float32)
    w10 = np.empty(N_comp, dtype=np.float32)
    w30 = np.empty(N_comp, dtype=np.float32)
    w100 = np.empty(N_comp, dtype=np.float32)
    w30_std = np.empty(N_comp, dtype=np.float32)

    bs = 25000
    for s in range(0, N_comp, bs):
        e = min(s + bs, N_comp)
        dists, idxs = nn.kneighbors(Z_comp[s:e], n_neighbors=100)
        d1[s:e] = dists[:, 0]
        d5[s:e] = dists[:, 4]
        d10[s:e] = dists[:, 9]
        d30[s:e] = dists[:, 29]
        yn = y_og[idxs]
        w = 1.0 / (dists + 0.25)
        w10[s:e] = (w[:, :10] * yn[:, :10]).sum(axis=1) / w[:, :10].sum(axis=1)
        w30_m = (w[:, :30] * yn[:, :30]).sum(axis=1) / w[:, :30].sum(axis=1)
        w30[s:e] = w30_m
        w30_std[s:e] = np.sqrt(np.maximum(((w[:, :30] * (yn[:, :30] - w30_m[:, None]) ** 2).sum(axis=1) / w[:, :30].sum(axis=1)), 0.0))
        w100[s:e] = (w * yn).sum(axis=1) / w.sum(axis=1)
    print(f"[2/3] orig5k kNN-100 done ({time.time()-t0:.1f}s)", flush=True)

    # 3. Smoothed external orig5k exact-value log-odds (27 cols, m=10) + unseen count + summary
    prior = float(y_og.mean())
    prior_lo = float(np.log(prior / (1.0 - prior)))
    m_smooth = 10.0
    lo_cols = []
    unseen_cnt = np.zeros(N_comp, dtype=np.float32)
    comp_raw = pd.concat([tr, te], axis=0, ignore_index=True)
    for c in RAW27:
        og_s = og_x[c].astype(str)
        grp = pd.DataFrame({"k": og_s, "y": y_og}).groupby("k")["y"].agg(["count", "sum"])
        p_sm = np.clip((grp["sum"] + m_smooth * prior) / (grp["count"] + m_smooth), 1e-5, 1 - 1e-5)
        lo_map = np.log(p_sm / (1.0 - p_sm)).to_dict()
        cs = comp_raw[c].astype(str)
        unseen_cnt += (~cs.isin(lo_map)).to_numpy(dtype=np.float32)
        lo_cols.append(cs.map(lo_map).fillna(prior_lo).to_numpy(dtype=np.float32))
    lo_mat = np.column_stack(lo_cols).astype(np.float32)

    cols = [
        ("adv_log_p_orig", adv_oof[N_og:].astype(np.float32)),
        ("orig_d1", d1),
        ("orig_d5", d5),
        ("orig_d10", d10),
        ("orig_d30", d30),
        ("orig_d1_over_d10", (d1 / np.maximum(d10, 1e-4)).astype(np.float32)),
        ("orig_d5_over_d30", (d5 / np.maximum(d30, 1e-4)).astype(np.float32)),
        ("orig_wknn10_y", w10),
        ("orig_wknn30_y", w30),
        ("orig_wknn100_y", w100),
        ("orig_wknn30_std", w30_std),
        ("orig_unseen_exact_count", unseen_cnt),
        ("orig_exact_lo_sum", lo_mat.sum(axis=1).astype(np.float32)),
        ("orig_exact_lo_std", lo_mat.std(axis=1).astype(np.float32)),
    ]
    for i, c in enumerate(RAW27):
        cols.append((f"orig_exact_lo__{c}", lo_mat[:, i]))

    names = [k for k, _ in cols]
    X_all_out = np.column_stack([v for _, v in cols]).astype(np.float32)
    assert np.isfinite(X_all_out).all()
    X_tr_out = X_all_out[:N_tr]
    X_te_out = X_all_out[N_tr:]
    np.save(OUT / "role1_forensics_train.npy", X_tr_out)
    np.save(OUT / "role1_forensics_test.npy", X_te_out)

    # Post-hoc sanity only (does not affect features!)
    y_comp = np.load(R / "_tmp" / "vast_bundle_346" / "bundle_346" / "y_train.npy")
    diag = {}
    for idx, nm in enumerate(names[:14]):
        std_r = float(X_te_out[:, idx].std() / max(X_tr_out[:, idx].std(), 1e-12))
        auc_v = float(roc_auc_score(y_comp, X_tr_out[:, idx]))
        diag[nm] = {"auc_posthoc": round(max(auc_v, 1 - auc_v), 5), "stdR": round(std_r, 4)}
    man = {
        "n_train": N_tr, "n_test": N_te, "n_features": len(names),
        "feature_names": names, "adv_domain_auc": adv_auc,
        "uses_competition_labels": False, "label_free": True,
        "diagnostics_posthoc": diag,
    }
    (OUT / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"[3/3] SAVED {X_tr_out.shape} / {X_te_out.shape} in {time.time()-t0:.1f}s", flush=True)
    for k, v in diag.items():
        print(f"  {k:26s} posthoc_auc={v['auc_posthoc']:.5f} stdR={v['stdR']:.4f}")


if __name__ == "__main__":
    main()
