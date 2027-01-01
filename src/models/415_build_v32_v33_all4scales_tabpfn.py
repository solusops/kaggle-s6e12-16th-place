#!/usr/bin/env python3
"""Build V32_All4Scales_Super & V33_Compact_All4Scales (ALL 4 #410 50k scales: Small+Neo+Med+Large) + FREE CPU proxy gate."""
from __future__ import annotations
import time
from pathlib import Path
import lightgbm as lgb
import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

t0 = time.time()
R = Path(r"I:\competitions\employee_attrition")
D = R / "agy_memory/night_20261224"
OUT = D / "v19_50k_tabpfn_views_412"
y = np.load(R / "_tmp/vast_bundle_346/bundle_346/y_train.npy")
folds = np.load(R / "banks/darius_super/folds_skf5_seed42.npy")
va = folds == 0
tr = ~va


def ld(sc, pfx):
    d = D / "role1_410_50k" / sc
    return {k: (np.load(d / f"{pfx}_train_{k}.npy").astype(np.float32),
                np.load(d / f"{pfx}_test_{k}.npy").astype(np.float32))
            for k in ("row_llr", "field_llr", "field_surprisal", "nll_stats")}


S = ld("small", "410_small_stage1_orig5k_k4_role1")
N4 = ld("neo", "410_neo_stage1_orig5k_k4_role1")
M = ld("medium", "410_medium_stage1_orig5k_k2_role1")
L = ld("large", "410_large_stage1_orig5k_k2_role1")

sr0, nr0, mr0, lr0 = S["row_llr"][0], N4["row_llr"][0], M["row_llr"][0], L["row_llr"][0]
neo_te = N4["row_llr"][1]
print(f"=== #410 NEO K=4 ZERO-SHOT === AUC={roc_auc_score(y, nr0):.6f} | stdR={neo_te.std()/nr0.std():.5f} | Sp(S,N)={spearmanr(sr0, nr0).statistic:.5f} | Sp(M,N)={spearmanr(mr0, nr0).statistic:.5f} | Sp(L,N)={spearmanr(lr0, nr0).statistic:.5f}")
print(f"  50/50(Small+Neo) zero-shot AUC={roc_auc_score(y, 0.5*sr0 + 0.5*nr0):.6f} | (S+N+M)/3={roc_auc_score(y, (sr0 + nr0 + mr0)/3):.6f}", flush=True)

V19_tr = np.load(D / "tabpfn4_ortho_views_342/V19_Compact_PureABC_Raw27_train.npy")
V30_tr = np.load(OUT / "V30_SuperRole1_HPVDens_GDev_For41_50k_train.npy")
V30_te = np.load(OUT / "V30_SuperRole1_HPVDens_GDev_For41_50k_test.npy")
FOR_tr = np.load(D / "role1_synthetic_forensics/role1_forensics_train.npy")[:, :14]
FOR_te = np.load(D / "role1_synthetic_forensics/role1_forensics_test.npy")[:, :14]

TOP12 = [2, 1, 16, 14, 12, 24, 13, 9, 15, 26, 5, 17]


def pack_all4_compact(idx):
    sr, nr, mr, lr = S["row_llr"][idx], N4["row_llr"][idx], M["row_llr"][idx], L["row_llr"][idx]
    sn, nn, mn, ln = S["nll_stats"][idx], N4["nll_stats"][idx], M["nll_stats"][idx], L["nll_stats"][idx]
    sf, nf, mf, lf = S["field_llr"][idx], N4["field_llr"][idx], M["field_llr"][idx], L["field_llr"][idx]
    f_mean = (sf + nf + mf) / 3.0
    f_std = np.stack([sf, nf, mf, lf], axis=0).std(axis=0)
    return np.column_stack([
        sr, nr, mr, lr, (sr + nr + mr) / 3.0, np.stack([sr, nr, mr, lr], 0).std(0),
        sr - nr, sr - mr, nr - mr, sr - lr,
        sn[:, 2], nn[:, 2], mn[:, 2], ln[:, 2], sn[:, 3], nn[:, 3],
        f_mean, f_std, (sf - nf)[:, TOP12],
        S["field_surprisal"][idx][:, TOP12], N4["field_surprisal"][idx][:, TOP12],
    ]).astype(np.float32)


c4_tr, c4_te = pack_all4_compact(0), pack_all4_compact(1)
# V32_All4Scales_Super (200 cols): RAW27(27) + struct/dens/gdev(53) + For14(14) + all4_compact(106)
V32_tr = np.concatenate([V30_tr[:, :80], FOR_tr, c4_tr], axis=1).astype(np.float32)
V32_te = np.concatenate([V30_te[:, :80], FOR_te, c4_te], axis=1).astype(np.float32)
# V33_Compact_All4Scales (147 cols): RAW27(27) + For14(14) + all4_compact(106)
V33_tr = np.concatenate([V30_tr[:, :27], FOR_tr, c4_tr], axis=1).astype(np.float32)
V33_te = np.concatenate([V30_te[:, :27], FOR_te, c4_te], axis=1).astype(np.float32)
assert np.isfinite(V32_tr).all() and np.isfinite(V32_te).all() and np.isfinite(V33_tr).all() and np.isfinite(V33_te).all()
np.save(OUT / "V32_All4Scales_Super_train.npy", V32_tr)
np.save(OUT / "V32_All4Scales_Super_test.npy", V32_te)
np.save(OUT / "V33_Compact_All4Scales_train.npy", V33_tr)
np.save(OUT / "V33_Compact_All4Scales_test.npy", V33_te)
print(f"Saved V32={V32_tr.shape} V33={V33_tr.shape}", flush=True)

A1 = np.load(R / "submissions_final_20261231/A1_26u_antiQ_absPFN_g3.npz")["oof"][va]
A2 = np.load(R / "_tmp/codex_rescue_1231/A2_frozen.npz")["oof"][va]
b1, b2 = roc_auc_score(y[va], A1), roc_auc_score(y[va], A2)
v19_pb = None
for name, X in [("V19_baseline", V19_tr), ("V32_All4Scales_Super", V32_tr), ("V33_Compact_All4Scales", V33_tr)]:
    Xtr, Xva = X[tr].astype(np.float64), X[va].astype(np.float64)
    mu = Xtr.mean(0)
    sd = np.maximum(Xtr.std(0), 1e-8)
    Ztr = (Xtr - mu) / sd
    Zva = (Xva - mu) / sd
    pr = Zva @ np.linalg.solve(Ztr.T @ Ztr + 10.0 * np.eye(Ztr.shape[1]), Ztr.T @ y[tr])
    clf = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=3, num_leaves=7,
        min_child_samples=120, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
        reg_lambda=5.0, n_jobs=8, random_state=42, verbose=-1, force_col_wise=True,
    )
    clf.fit(X[tr], y[tr])
    pl = clf.predict_proba(X[va])[:, 1]
    pb = 0.5 * rankdata(pr) / len(pr) + 0.5 * rankdata(pl) / len(pl)
    if v19_pb is None:
        v19_pb = pb
    d1 = max((roc_auc_score(y[va], (1 - ww) * rankdata(A1) / len(A1) + ww * pb) - b1) * 1e5 for ww in (0.005, 0.01, 0.02, 0.03))
    d2 = max((roc_auc_score(y[va], (1 - ww) * rankdata(A2) / len(A2) + ww * pb) - b2) * 1e5 for ww in (0.005, 0.01, 0.02, 0.03))
    print(f"{name:24s} D={X.shape[1]:3d} | ridge={roc_auc_score(y[va],pr):.6f} lgb={roc_auc_score(y[va],pl):.6f} blend={roc_auc_score(y[va],pb):.6f} | SpV19={spearmanr(pb,v19_pb).statistic:.4f} | dA1_27={d1:+.3f}u dA2_frz={d2:+.3f}u", flush=True)
print(f"Done in {time.time()-t0:.1f}s")
