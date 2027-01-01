#!/usr/bin/env python3
"""#394v2 GPT-2 Hybrid Multi-Backbone Field-LLR Fusion (7 Backbones x 27 Fields) — 100% Zero-ES Local RTX 3060 ($0).

Fuses (699689, 27) + (299867, 27) per-field LLRs from ALL 7 completed 5-fold GPT-2/Neo backbones:
  1) #408 Small RAW (50k Real-English BPE, 0.83707)
  2) #408 Neo RAW   (50k Real-English BPE, 0.83656)
  3) #391D Medium Transductive ord2040 (0.83651)
  4) #393 Large 774M Target-First (0.83697)
  5) #393 Medium 355M Target-First (0.83669)
  6) #393 Small Target-Anywhere (0.83649)
  7) #393 Neo-125M Target-First
Plus per-field cross-backbone mean/std (54 cols), 50k-vs-1474 per-field diff (#408_S - #393_S, 27 cols),
row-sum LLRs + spreads (10 cols), and RAW27 (27 cols) -> 307 clean features!

Trains TWO diverse 100% Zero-ES (no outer-val early stopping!) 5-fold models strictly on canonical SKF5-42:
  - 394v2_tabm_hybrid (BatchEnsemble k=16, 2-seed averaged, fixed 14ep cosine, bf16 train / fp32 eval)
  - 394v2_cb_hybrid   (CatBoost GPU depth=5, fixed 2400 iters, l2=15)
Audits both directly against LIVE 0.83927 (60784531), C2_ZeroL2_10f, and Clean A2_frozen!
"""
from __future__ import annotations
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier
from scipy.special import logit as sp_logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

R = Path(r"I:\competitions\employee_attrition")
D = R / "agy_memory/night_20261224"
OUT = D / "gpt2_hybrid_394v2_7backbone"
OUT.mkdir(parents=True, exist_ok=True)
N, M = 699_689, 299_867
EPS = 1e-7


def load_7backbones():
    t0 = time.time()
    specs = [
        ("408_s", D / "pulled_408_small_raw/408_clean_exact_deotte_small_orig5k_random_k8_raw_val_field_llr.npy",
                  D / "pulled_408_small_raw/408_clean_exact_deotte_small_orig5k_random_k8_raw_test_field_llr.npy"),
        ("408_n", D / "pulled_408_neo_raw/408_clean_exact_deotte_neo_orig5k_random_k8_raw_val_field_llr.npy",
                  D / "pulled_408_neo_raw/408_clean_exact_deotte_neo_orig5k_random_k8_raw_test_field_llr.npy"),
        ("391D",  D / "pulled_391D_gpt2medium_ord2040/391D_clean_gpt2medium_24l_pruned1474_trans999k_ord2040_val_field_llr.npy",
                  D / "pulled_391D_gpt2medium_ord2040/391D_clean_gpt2medium_24l_pruned1474_trans999k_ord2040_test_field_llr.npy"),
        ("393_l", D / "assembled_393/393_clean_gpt2large_targetfirst_k4/val_field_llr.npy",
                  D / "assembled_393/393_clean_gpt2large_targetfirst_k4/test_field_llr.npy"),
        ("393_m", D / "assembled_393/393_clean_gpt2medium_targetfirst_k8/val_field_llr.npy",
                  D / "assembled_393/393_clean_gpt2medium_targetfirst_k8/test_field_llr.npy"),
        ("393_s", D / "assembled_393/393_clean_gpt2small_targetany_k8/val_field_llr.npy",
                  D / "assembled_393/393_clean_gpt2small_targetany_k8/test_field_llr.npy"),
        ("393_n", D / "assembled_393/393_clean_gptneo125m_targetfirst_k8/val_field_llr.npy",
                  D / "assembled_393/393_clean_gptneo125m_targetfirst_k8/test_field_llr.npy"),
    ]
    trs, tes = [], []
    for nm, vp, tp in specs:
        a = np.load(vp).astype(np.float32)
        b = np.load(tp).astype(np.float32)
        assert a.shape == (N, 27) and b.shape == (M, 27), f"{nm} bad shape {a.shape}/{b.shape}"
        assert np.isfinite(a).all() and np.isfinite(b).all(), f"{nm} nonfinite"
        trs.append(a); tes.append(b)
    st_tr = np.stack(trs, axis=0)  # (7, N, 27)
    st_te = np.stack(tes, axis=0)  # (7, M, 27)

    # Row sums per backbone (7 cols) + cross-backbone row mean/std + 50k-vs-1474 row diff (10 cols)
    rsum_tr = st_tr.sum(axis=2).T  # (N, 7)
    rsum_te = st_te.sum(axis=2).T  # (M, 7)
    raw_tr = np.load(D / "tabpfn4_ortho_views_342/V19_Compact_PureABC_Raw27_train.npy")[:, :27].astype(np.float32)
    raw_te = np.load(D / "tabpfn4_ortho_views_342/V19_Compact_PureABC_Raw27_test.npy")[:, :27].astype(np.float32)

    X_tr = np.concatenate([
        *trs,
        st_tr.mean(axis=0), st_tr.std(axis=0),
        trs[0] - trs[5],  # #408_s - #393_s (50k vs 1474 per-field diff)
        trs[1] - trs[6],  # #408_n - #393_n
        rsum_tr,
        rsum_tr.mean(axis=1, keepdims=True), rsum_tr.std(axis=1, keepdims=True),
        (rsum_tr[:, 0:1] + rsum_tr[:, 1:2]) * 0.5 - rsum_tr[:, 3:6].mean(axis=1, keepdims=True),
        raw_tr,
    ], axis=1).astype(np.float32)
    X_te = np.concatenate([
        *tes,
        st_te.mean(axis=0), st_te.std(axis=0),
        tes[0] - tes[5],
        tes[1] - tes[6],
        rsum_te,
        rsum_te.mean(axis=1, keepdims=True), rsum_te.std(axis=1, keepdims=True),
        (rsum_te[:, 0:1] + rsum_te[:, 1:2]) * 0.5 - rsum_te[:, 3:6].mean(axis=1, keepdims=True),
        raw_te,
    ], axis=1).astype(np.float32)
    assert np.isfinite(X_tr).all() and np.isfinite(X_te).all()
    print(f"Built 7-backbone GPT-2 Hybrid matrix X_tr={X_tr.shape} X_te={X_te.shape} in {time.time()-t0:.1f}s", flush=True)
    return X_tr, X_te


class BatchEnsembleLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, k: int = 16):
        super().__init__()
        self.linear = nn.Linear(in_f, out_f)
        self.r = nn.Parameter(torch.ones(k, in_f) + 0.05 * torch.randn(k, in_f))
        self.s = nn.Parameter(torch.ones(k, out_f) + 0.05 * torch.randn(k, out_f))

    def forward(self, x):  # x: (B, k, in_f)
        h = x * self.r.unsqueeze(0)
        h = self.linear(h)
        return h * self.s.unsqueeze(0)


class TabMHybrid(nn.Module):
    def __init__(self, d_in: int, k: int = 16, d_hid: int = 384, n_layers: int = 3, drop: float = 0.15):
        super().__init__()
        self.k = k
        self.in_scale = nn.Parameter(torch.ones(k, d_in) + 0.05 * torch.randn(k, d_in))
        layers = []
        cur = d_in
        for _ in range(n_layers):
            layers.append(nn.ModuleDict({
                "be": BatchEnsembleLinear(cur, d_hid, k),
                "norm": nn.LayerNorm(d_hid),
                "drop": nn.Dropout(drop),
            }))
            cur = d_hid
        self.layers = nn.ModuleList(layers)
        self.head = BatchEnsembleLinear(d_hid, 1, k)

    def forward(self, x):  # x: (B, d_in) -> (B, k)
        h = x.unsqueeze(1) * self.in_scale.unsqueeze(0)
        for i, lyr in enumerate(self.layers):
            u = lyr["drop"](F.silu(lyr["norm"](lyr["be"](h))))
            h = u if i == 0 else h + u
        return self.head(h).squeeze(-1)


def train_tabm_seed(X_tr_f, y_tr_f, X_va_f, X_te_f, seed: int, epochs: int = 14, bs: int = 2048):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device("cuda")
    model = TabMHybrid(X_tr_f.shape[1], k=16, d_hid=384, n_layers=3, drop=0.15).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=2e-2)
    n = len(X_tr_f)
    steps = epochs * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

    X_t = torch.from_numpy(X_tr_f).to(dev)
    y_t = torch.from_numpy(y_tr_f.astype(np.float32)).to(dev)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(X_t[idx])  # (B, k)
                yb = y_t[idx].unsqueeze(1).expand_as(logits)
                loss = F.binary_cross_entropy_with_logits(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    del X_t, y_t
    model.eval()
    def pred(arr):
        out = np.empty(len(arr), dtype=np.float64)
        with torch.no_grad():
            for s in range(0, len(arr), 8192):
                xb = torch.from_numpy(arr[s:s + 8192]).to(dev)
                out[s:s + 8192] = model(xb).float().mean(dim=1).cpu().numpy()
        return out
    vl, tl = pred(X_va_f), pred(X_te_f)
    del model; torch.cuda.empty_cache()
    return vl, tl


def audit_save(name, oof_l, test_folds_l, y, folds, refs, A1_test):
    test_l = test_folds_l.mean(axis=0)
    full_auc = float(roc_auc_score(y, oof_l))
    f_aucs = [float(roc_auc_score(y[folds == k], oof_l[folds == k])) for k in range(5)]
    std_r = float(test_l.std() / max(oof_l.std(), 1e-12))
    sp_a1 = float(spearmanr(test_l, A1_test).statistic)
    np.save(OUT / f"{name}_oof_logit.npy", oof_l)
    np.save(OUT / f"{name}_test_logit.npy", test_l)
    np.save(OUT / f"{name}_test_folds_logit.npy", test_folds_l)
    print(f"\n=== {name} === OOF={full_auc:.7f} folds={[round(x,6) for x in f_aucs]} stdR={std_r:.5f} Sp(test,A1)={sp_a1:.5f}", flush=True)
    rl = lambda a: sp_logit(np.clip((rankdata(a) - 0.5) / len(a), 1e-7, 1 - 1e-7))
    rc = rl(oof_l); rc = (rc - rc.mean()) / rc.std()
    for rname, ref in refs.items():
        rr = rl(ref); rr = (rr - rr.mean()) / rr.std()
        b = roc_auc_score(y, rr)
        best = max(((roc_auc_score(y, rr + w * (rc - rr)) - b) * 1e5, w) for w in (0.005, 0.01, 0.02, 0.03, 0.05))
        print(f"  vs {rname:18s}: Sp={spearmanr(oof_l, ref).statistic:.5f} | best w={best[1]:.3f} delta={best[0]:+.3f}u", flush=True)
    (OUT / f"report_{name}.json").write_text(json.dumps({"name": name, "oof_auc": full_auc, "fold_aucs": f_aucs, "stdR": std_r, "sp_test_a1": sp_a1}, indent=2))


def main():
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    y = np.load(R / "_tmp/vast_bundle_346/bundle_346/y_train.npy").astype(np.int32)
    folds = np.load(R / "banks/darius_super/folds_skf5_seed42.npy").astype(np.int64)
    A1_test = np.load(R / "_tmp/vast_bundle_346/bundle_346/anchors/A1_Opt2_22u_test.npy")
    refs = {
        "LIVE_0.83927": np.load(R / "submissions_final_20261231/A1_26u_antiQ_absPFN_g3.npz")["oof"],
        "C2_ZeroL2_10f": np.load(R / "submissions_final_20261231/A1_27u_C2_ZeroL2_10f_Super.npz")["oof"],
        "A2_frozen": np.load(R / "_tmp/codex_rescue_1231/A2_frozen.npz")["oof"],
    }
    X_tr, X_te = load_7backbones()

    # 1. Zero-ES 2-seed TabM Hybrid
    tm_oof = np.zeros(N, dtype=np.float64)
    tm_tf = np.zeros((5, M), dtype=np.float64)
    for k in range(5):
        ft0 = time.time()
        tr, va = folds != k, folds == k
        mu = X_tr[tr].mean(axis=0, keepdims=True)
        sd = np.maximum(X_tr[tr].std(axis=0, keepdims=True), 1e-6)
        Atr = np.clip((X_tr[tr] - mu) / sd, -8.0, 8.0).astype(np.float32)
        Ava = np.clip((X_tr[va] - mu) / sd, -8.0, 8.0).astype(np.float32)
        Ate = np.clip((X_te - mu) / sd, -8.0, 8.0).astype(np.float32)
        v1, t1 = train_tabm_seed(Atr, y[tr], Ava, Ate, seed=3940 + k)
        v2, t2 = train_tabm_seed(Atr, y[tr], Ava, Ate, seed=4940 + k)
        tm_oof[va] = 0.5 * (v1 + v2)
        tm_tf[k] = 0.5 * (t1 + t2)
        print(f"[394v2_tabm fold={k}] 2-seed fixed=14ep auc={roc_auc_score(y[va], tm_oof[va]):.7f} ({time.time()-ft0:.1f}s)", flush=True)
    audit_save("394v2_tabm_hybrid", tm_oof, tm_tf, y, folds, refs, A1_test)

    # 2. Zero-ES CatBoost GPU Hybrid
    cb_oof = np.zeros(N, dtype=np.float64)
    cb_tf = np.zeros((5, M), dtype=np.float64)
    for k in range(5):
        ft0 = time.time()
        tr, va = folds != k, folds == k
        cb = CatBoostClassifier(iterations=2400, learning_rate=0.025, depth=5, l2_leaf_reg=15.0,
                                eval_metric="AUC", task_type="GPU", random_seed=394 + k, verbose=False)
        cb.fit(X_tr[tr], y[tr])
        cb_oof[va] = sp_logit(np.clip(cb.predict_proba(X_tr[va])[:, 1], EPS, 1 - EPS))
        cb_tf[k] = sp_logit(np.clip(cb.predict_proba(X_te)[:, 1], EPS, 1 - EPS))
        print(f"[394v2_cb   fold={k}] fixed=2400 auc={roc_auc_score(y[va], cb_oof[va]):.7f} ({time.time()-ft0:.1f}s)", flush=True)
    audit_save("394v2_cb_hybrid", cb_oof, cb_tf, y, folds, refs, A1_test)
    print(f"ALL #394v2 DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
