#!/usr/bin/env python3
"""#394 Clean Cross-Backbone Field-LLR Disagreement + Direct SmoothedAUC Linear + GAM-Offset BatchEnsemble TabM.

Inputs:
  --backbone-dirs dir1,dir2,... : auto-discovers completed (val_field_llr.npy (N,27), test_field_llr.npy (N_test,27))
                                  pairs (e.g. 4 #393 backbones + #391C), validates finite/shape, dedups by SHA.
  --base-oof/--base-test        : optional scalar base score arrays (outer-train standardized scalar feature).

Features (strictly outer-train standardized per backbone & per field + final outer-train standardization clip +-8):
  (a) per-backbone (M x 27) standardized field LLRs;
  (b) cross-backbone per-field mean (27) & cross-backbone std/epistemic disagreement (27);
  (c) row-level summaries: sum, std, skew, max-abs disagreement, pairwise field-contrast L2 & cosine;
  (d) explicit pairwise scale/architecture contrasts: arch total diff, log L2-norm ratio, log std ratio.

Heads on canonical SKF5-42 (zero outer-val ES / leakage):
  Head A 394_cross_backbone_fieldllr_directauc_linear:
      pure-CPU SmoothedAUCLoss(tau=0.05) pairwise softplus loss computed exactly on a fixed score grid via FFT
      convolution (FFTGrid-style), L2-regularized linear readout, inner-3 CV selects lambda.
  Head B 394_cross_backbone_fieldllr_gam_offset_tabm_k16_3s:
      pinned #383 GAM offset (SHA 3f221f47..., honest zero-inner-TE-echo) + BatchEnsemble TabM k=16
      (3 layers d=256, Rademacher layer-0, per-member zero-init readout, 12 fixed epochs, b=2048,
      OneCycleLR 1.5e-3, wd=0.05, EMA 0.998, seeds 42/43/44, bf16 AMP train, strict FP32 TF32-off eval,
      atomic per-fold/seed .npz checkpoints); logit = z_gam + mean_over_k TabM(cross-backbone features).

Outputs: *_oof.npy, *_oof_raw.npy, *_test_folds.npy, *_test.npy for both heads, report_394.json,
summary_394.md, manifest_394.json; Sp(test,A1)<0.25 fail-fast. CPU-only --selftest.
"""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

if "--selftest" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["NVIDIA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

R = Path(os.environ.get("S6E12_ROOT") or Path(__file__).resolve().parents[3]).resolve()
D = R / "agy_memory" / "night_20261224"
LQ = R / "research" / "rtx6k_skf42" / "local_queue"
TMP = R / "_tmp"
BUNDLE = TMP / "vast_bundle_346" / "bundle_346"
A1_TEST_PATH = BUNDLE / "anchors" / "A1_Opt2_22u_test.npy"
OUT_DEFAULT = D / "clean_cross_backbone_fieldllr_394"
SELFTEST_DIR = TMP / "394_selftest"
SELFTEST_JSON = SELFTEST_DIR / "selftest.json"
M383_PATH = LQ / "383_clean_gam_offset_neural_residual_resmlp_tabm_gpu.py"
M383_SHA_PIN = "3f221f4707efb118813cad449b8b82279b4e228d5b7cd58b8e2b277b7e73efb2"
M357_PATH = LQ / "357_true_nested_l2_l3_local_bank_opt.py"
M360L_PATH = LQ / "360l_clean_cpu_manifold_kernel_bayes_trees.py"
N_TRAIN, N_TEST = 699689, 299867

HEAD_A = "394_cross_backbone_fieldllr_directauc_linear"
HEAD_B = "394_cross_backbone_fieldllr_gam_offset_tabm_k16_3s"
SEEDS3 = (42, 43, 44)
DEFAULT_CFG = {
    "tau": 0.05,
    "auc_lam_grid": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0],
    "auc_inner_folds": 3, "auc_inner_seed_base": 3940, "auc_maxiter": 120,
    "auc_grid_g": 4096, "auc_grid_range": 20.0,
    "seeds": list(SEEDS3), "epochs": 12, "batch": 2048, "hidden": 256,
    "tabm_layers": 3, "tabm_k": 16, "dropout": 0.20, "lr": 1.5e-3, "wd": 0.05,
    "ema_decay": 0.998, "eval_batch": 32768, "device": "cuda",
    "gam_fast": False, "n_jobs": 8, "feature_clip": 8.0,
}


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_json(p, doc):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}.json")
    tmp.write_text(json.dumps(doc, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, p)
    return sha_file(p)


def atomic_text(p, text):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}.txt")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)
    return sha_file(p)


def atomic_npy(p, arr, dtype=np.float64):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}.npy")
    with open(tmp, "wb") as f:
        np.save(f, np.ascontiguousarray(np.asarray(arr, dtype=dtype)))
    os.replace(tmp, p)
    return sha_file(p)


def atomic_npz(p, **kw):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}.npz")
    np.savez(tmp, **kw)
    os.replace(tmp, p)
    return sha_file(p)


def auc(y, s):
    y = np.asarray(y, int).ravel(); s = np.asarray(s, np.float64).ravel()
    if len(np.unique(y)) < 2:
        return 0.5
    return float(roc_auc_score(y, s))


def per_fold_z(a, folds):
    a = np.asarray(a, np.float64).ravel(); out = np.empty(len(a), np.float64)
    for k in range(5):
        m = np.asarray(folds, np.int64).ravel() == k; v = a[m]
        out[m] = (v - v.mean()) / (v.std() + 1e-30)
    return out


def global_z(a):
    a = np.asarray(a, np.float64).ravel()
    return (a - a.mean()) / (a.std() + 1e-30)


def load_mod(path, name):
    path = Path(path)
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_m383_pinned():
    if not M383_PATH.is_file():
        raise FileNotFoundError(f"[394] pinned #383 missing: {M383_PATH}")
    got = sha_file(M383_PATH)
    if got != M383_SHA_PIN:
        raise ValueError(f"[394] #383 SHA mismatch: {got} != {M383_SHA_PIN}")
    return load_mod(M383_PATH, "m383_for_394")


# ================================================================== backbone discovery
def discover_fieldllr394(roots, n_train, n_test, log=None):
    """Auto-discover completed (val_field_llr.npy (N,27), test_field_llr.npy (N_test,27)) directories."""
    items = []; seen = set()
    for root in roots:
        root = Path(root)
        if not root.exists():
            raise FileNotFoundError(f"[394] backbone root missing: {root}")
        cand = []
        if root.is_dir() and (root / "val_field_llr.npy").is_file():
            cand.append(root / "val_field_llr.npy")
        if root.is_dir():
            for p in sorted(root.rglob("val_field_llr.npy")):
                if p not in cand:
                    cand.append(p)
        for v in cand:
            t = v.with_name("test_field_llr.npy")
            if not t.is_file():
                continue
            try:
                av = np.asarray(np.load(v, allow_pickle=False), np.float32)
                at = np.asarray(np.load(t, allow_pickle=False), np.float32)
            except Exception:
                continue
            if av.shape != (int(n_train), 27) or at.shape != (int(n_test), 27):
                continue
            if not (np.isfinite(av).all() and np.isfinite(at).all()):
                continue
            key = sha_file(v) + ":" + sha_file(t)
            if key in seen:
                continue
            seen.add(key)
            items.append({"name": str(v.parent), "val_path": str(v), "test_path": str(t),
                          "val": av, "test": at, "sha_val": sha_file(v), "sha_test": sha_file(t)})
    if log is not None:
        log(f"[394] discovered complete field_llr backbones: {len(items)}")
        for it in items:
            log(f"[394]   {it['name']} val={it['val'].shape} test={it['test'].shape}")
    if not items:
        raise FileNotFoundError(f"[394] no complete (val_field_llr.npy,test_field_llr.npy) pairs under {roots}")
    return items


# ================================================================== feature builder
def feature_names_394(M, has_base=False):
    names = []
    for m in range(M):
        names += [f"bb{m}_f{j}" for j in range(27)]
    names += [f"mean_f{j}" for j in range(27)]
    names += [f"std_f{j}" for j in range(27)]
    names += ["row_sum", "row_std", "row_skew", "maxabs_disagree"]
    for i in range(M):
        for j in range(i + 1, M):
            names += [f"pair_{i}_{j}_l2", f"pair_{i}_{j}_cos"]
    for i in range(M):
        for j in range(i + 1, M):
            names += [f"pair_{i}_{j}_arch_sumdiff", f"pair_{i}_{j}_scale_l2log", f"pair_{i}_{j}_scale_stdlog"]
    if has_base:
        names.append("base_z")
    return names


def _summaries_for_split(Z_list, rows_val, is_test=False, rows_test=None, mu=None, sd=None, clip=8.0):
    """Z_list: list over backbones of (M x rows x 27) standardized float32 arrays for this split."""
    Z = np.stack(Z_list, 0)  # (M, n, 27)
    M, n, F = Z.shape
    mean_field = Z.mean(axis=0)
    std_field = Z.std(axis=0, ddof=0)
    s_sum = mean_field.sum(axis=1)
    s_std = mean_field.std(axis=1, ddof=0)
    mu_r = mean_field.mean(axis=1, keepdims=True)
    sd_r = np.maximum(s_std, 1e-6)
    s_skew = ((mean_field - mu_r) ** 3).mean(axis=1) / (sd_r ** 3)
    s_skew = np.where(s_std > 1e-9, s_skew, 0.0)
    max_abs_dis = std_field.max(axis=1)
    pair_c, pair_d = [], []
    eps = 1e-8
    for i in range(M):
        for j in range(i + 1, M):
            Zi = Z[i].astype(np.float64); Zj = Z[j].astype(np.float64)
            diff = Zi - Zj
            l2 = np.sqrt((diff ** 2).sum(axis=1))
            ni = np.sqrt((Zi ** 2).sum(axis=1)); nj = np.sqrt((Zj ** 2).sum(axis=1))
            cos = (Zi * Zj).sum(axis=1) / (ni * nj + eps)
            pair_c.append(l2.astype(np.float32)); pair_c.append(cos.astype(np.float32))
            sumdiff = Zi.sum(axis=1) - Zj.sum(axis=1)
            l2log = np.log((ni + 1e-6) / (nj + 1e-6))
            si = Zi.std(axis=1, ddof=0); sj = Zj.std(axis=1, ddof=0)
            stdlog = np.log((si + 1e-6) / (sj + 1e-6))
            pair_d.append(sumdiff.astype(np.float32)); pair_d.append(l2log.astype(np.float32)); pair_d.append(stdlog.astype(np.float32))
    cols = [Z[m].reshape(n, 27).astype(np.float32) for m in range(M)]
    cols += [mean_field.astype(np.float32), std_field.astype(np.float32)]
    cols += [np.column_stack([s_sum, s_std, s_skew, max_abs_dis]).astype(np.float32)]
    if pair_c:
        cols.append(np.column_stack(pair_c).astype(np.float32))
        cols.append(np.column_stack(pair_d).astype(np.float32))
    return np.hstack(cols).astype(np.float32), mean_field, std_field


def build_fold_features_394(backbones, folds, base_oof, base_test, fold, clip=8.0):
    """Strictly outer-train standardized features for fold k. Never uses y."""
    folds = np.asarray(folds, np.int64).ravel()
    n_train = len(folds); tr_idx = np.flatnonzero(folds != fold); va_idx = np.flatnonzero(folds == fold)
    n_test = int(backbones[0]["test"].shape[0]); M = len(backbones)
    for it in backbones:
        if it["val"].shape != (n_train, 27) or it["test"].shape != (n_test, 27):
            raise ValueError("[394] backbone shape mismatch")
    Z_tr_list, Z_va_list, Z_te_list = [], [], []
    for it in backbones:
        raw_val = it["val"]; raw_test = it["test"]
        mu = raw_val[tr_idx].astype(np.float64).mean(axis=0)
        sd = raw_val[tr_idx].astype(np.float64).std(axis=0); sd = np.maximum(sd, 1e-6)
        for rows, raw, out_list in ((tr_idx, raw_val, Z_tr_list), (va_idx, raw_val, Z_va_list),
                                    (None, raw_test, Z_te_list)):
            if rows is None:
                x = raw
            else:
                x = raw[rows]
            z = np.clip((x.astype(np.float64) - mu) / sd, -float(clip), float(clip)).astype(np.float32)
            out_list.append(z)
    Xtr_raw, mf_tr, sf_tr = _summaries_for_split(Z_tr_list, tr_idx)
    Xva_raw, _, _ = _summaries_for_split(Z_va_list, va_idx)
    Xte_raw, _, _ = _summaries_for_split(Z_te_list, None)
    has_base = base_oof is not None or base_test is not None
    if has_base:
        if base_oof is None or base_test is None:
            raise ValueError("[394] provide both --base-oof and --base-test")
        b_oof = np.asarray(base_oof, np.float64).ravel(); b_test = np.asarray(base_test, np.float64).ravel()
        if len(b_oof) != n_train or len(b_test) != n_test:
            raise ValueError("[394] base oof/test length mismatch")
        if not (np.isfinite(b_oof).all() and np.isfinite(b_test).all()):
            raise ValueError("[394] nonfinite base scores")
        bmu = float(b_oof[tr_idx].mean()); bsd = max(float(b_oof[tr_idx].std()), 1e-6)
        btr = np.clip((b_oof[tr_idx] - bmu) / bsd, -clip, clip)
        bva = np.clip((b_oof[va_idx] - bmu) / bsd, -clip, clip)
        bte = np.clip((b_test - bmu) / bsd, -clip, clip)
        Xtr_raw = np.column_stack([Xtr_raw, btr.astype(np.float32)])
        Xva_raw = np.column_stack([Xva_raw, bva.astype(np.float32)])
        Xte_raw = np.column_stack([Xte_raw, bte.astype(np.float32)])
    mu_f = Xtr_raw.astype(np.float64).mean(axis=0)
    sd_f = np.maximum(Xtr_raw.astype(np.float64).std(axis=0), 1e-6)
    def fin(X):
        return np.clip((X.astype(np.float64) - mu_f) / sd_f, -float(clip), float(clip)).astype(np.float32)
    names = feature_names_394(M, has_base=has_base)
    if Xtr_raw.shape[1] != len(names):
        raise AssertionError((Xtr_raw.shape[1], len(names)))
    return {"Xtr": fin(Xtr_raw), "Xva": fin(Xva_raw), "Xte": fin(Xte_raw),
            "feature_names": names, "n_features": len(names), "tr_idx": tr_idx, "va_idx": va_idx}


# ================================================================== Head A: SmoothedAUCLoss FFTGrid linear
class _SmoothedAUCKernel394:
    """Pairwise smoothed AUC logistic loss on a fixed score grid via FFT convolutions.
    Loss = mean_{pos,neg} softplus(-(s_pos - s_neg)/tau)."""
    _cache = {}

    def __init__(self, tau=0.05, grid_g=4096, grid_range=20.0):
        self.tau = float(tau); self.G = int(grid_g); self.R = float(grid_range)
        self.h = (2.0 * self.R) / float(self.G - 1)
        L = 1
        while L < 2 * self.G:
            L *= 2
        self.Lfft = L
        d = np.arange(self.G, dtype=np.float64)
        z = d * self.h / self.tau
        self.k_pos = np.logaddexp(0.0, -z)               # softplus(-z), d>=0
        self.k_neg_rev = np.logaddexp(0.0, z[1:])[::-1]  # softplus(+k*h/tau), k=G-1..1
        g_pos = expit(-z)                                # sigmoid(-z), d>=0
        gvec = np.zeros(L, dtype=np.float64)
        gvec[0] = 0.5
        gvec[1:self.G] = g_pos[1:]
        if self.G > 1:
            gvec[L - self.G + 1:] = expit(z[1:])[::-1]
        self.Gf = np.fft.rfft(gvec)

    @classmethod
    def get(cls, tau, grid_g, grid_range):
        key = (float(tau), int(grid_g), float(grid_range))
        if key not in cls._cache:
            cls._cache[key] = cls(*key)
        return cls._cache[key]

    def loss_grad_scores(self, s, y_bin):
        s = np.asarray(s, np.float64).ravel(); y_bin = np.asarray(y_bin, np.int64).ravel()
        pos = y_bin == 1; neg = ~pos
        n_pos = int(pos.sum()); n_neg = int(neg.sum())
        if n_pos == 0 or n_neg == 0:
            raise ValueError("[394] smoothed AUC requires both classes")
        idx = np.rint((np.clip(s, -self.R, self.R) + self.R) / self.h).astype(np.int64)
        np.clip(idx, 0, self.G - 1, out=idx)
        p = np.bincount(idx[pos], minlength=self.G).astype(np.float64) / float(n_pos)
        q = np.bincount(idx[neg], minlength=self.G).astype(np.float64) / float(n_neg)
        P = np.fft.rfft(p, self.Lfft); Q = np.fft.rfft(q, self.Lfft)
        corr = np.fft.irfft(P * np.conj(Q), self.Lfft)
        loss = float(np.dot(corr[:self.G], self.k_pos) + np.dot(corr[self.Lfft - self.G + 1:], self.k_neg_rev))
        S_pos = np.fft.irfft(Q * self.Gf, self.Lfft)[:self.G]
        S_neg = np.fft.irfft(P * np.conj(self.Gf), self.Lfft)[:self.G]
        gs = np.empty_like(s)
        gs[pos] = -(1.0 / (self.tau * n_pos)) * S_pos[idx[pos]]
        gs[neg] = +(1.0 / (self.tau * n_neg)) * S_neg[idx[neg]]
        return loss, gs


def _fit_smoothed_auc_linear(X, y, lam, tau, grid_g, grid_range, maxiter, th_init=None):
    X = np.asarray(X, np.float32); y = np.asarray(y, np.int64).ravel()
    D = int(X.shape[1]); kern = _SmoothedAUCKernel394.get(tau, grid_g, grid_range)
    lam = float(lam)

    def fun(theta):
        w = theta[:D]; b = float(theta[D])
        s = (X @ w.astype(np.float32)).astype(np.float64) + b
        loss, gs = kern.loss_grad_scores(s, y)
        reg = 0.5 * lam * float(np.dot(w, w))
        gw = (X.T @ gs.astype(np.float32)).astype(np.float64) + lam * w
        gb = float(gs.sum())
        return loss + reg, np.concatenate([gw, np.array([gb], dtype=np.float64)])

    th0 = np.zeros(D + 1, dtype=np.float64) if th_init is None else np.asarray(th_init, np.float64).copy()
    f0, _ = fun(np.zeros(D + 1, dtype=np.float64))
    res = minimize(fun, th0, jac=True, method="L-BFGS-B",
                   options={"maxiter": int(maxiter), "ftol": 1e-10, "gtol": 1e-6})
    return res.x, float(res.fun), float(f0), res


def predict_linear_394(theta, X):
    X = np.asarray(X, np.float32); theta = np.asarray(theta, np.float64)
    return (X @ theta[:-1].astype(np.float32)).astype(np.float64) + float(theta[-1])


def fit_head_A_394(X, y, cfg, fold=0, log=None):
    """L2-regularized smoothed-AUC linear readout with inner-3 CV lambda selection (descending warm-start)."""
    y = np.asarray(y, np.int64).ravel()
    grid_desc = sorted([float(x) for x in cfg["auc_lam_grid"]], reverse=True)
    tau = float(cfg["tau"]); G = int(cfg["auc_grid_g"]); Rg = float(cfg["auc_grid_range"])
    maxiter = int(cfg["auc_maxiter"]); n_in = int(cfg["auc_inner_folds"])
    seed = int(cfg["auc_inner_seed_base"]) + int(fold)
    skf = StratifiedKFold(n_splits=n_in, shuffle=True, random_state=seed)
    splits = list(skf.split(np.zeros(len(y), dtype=np.int8), y))
    cv = []
    warm = [None] * len(splits)
    for lam in grid_desc:
        aucs = []
        for si, (ia, ib) in enumerate(splits):
            th, _, _, _ = _fit_smoothed_auc_linear(X[ia], y[ia], lam, tau, G, Rg, maxiter, th_init=warm[si])
            warm[si] = th
            aucs.append(auc(y[ib], predict_linear_394(th, X[ib])))
        cv.append(float(np.mean(aucs)))
    best = int(np.argmax(cv)); lam_best = float(grid_desc[best])
    theta, loss_fin, loss_init, res = _fit_smoothed_auc_linear(X, y, lam_best, tau, G, Rg, maxiter)
    info = {"head": HEAD_A, "fold": int(fold), "lam": lam_best, "lam_grid": grid_desc, "cv_aucs": cv,
            "cv_best_auc": float(cv[best]), "tau": tau, "grid_g": G, "grid_range": Rg,
            "n_features": int(X.shape[1]), "n_fit": int(len(y)),
            "train_loss_initial": loss_init, "train_loss_final": loss_fin, "optimizer_nit": int(getattr(res, "nit", -1))}
    if log is not None:
        log(f"[394] HeadA fold{fold} lam={lam_best:g} cv_auc={info['cv_best_auc']:.6f} loss {loss_init:.5f}->{loss_fin:.5f}")
    return theta, info


# ================================================================== Head B: GAM offset + BatchEnsemble TabM
def _disable_tf32_394():
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass


def _eval_net_fp32_394(model, X, device, eval_batch):
    model.eval(); _disable_tf32_394()
    parts = []
    with torch.no_grad(), torch.autocast(device_type=("cuda" if device.type == "cuda" else "cpu"), enabled=False):
        for st in range(0, len(X), int(eval_batch)):
            en = min(len(X), st + int(eval_batch))
            xb = torch.from_numpy(np.asarray(X[st:en], np.float32)).to(device=device, dtype=torch.float32)
            out = model(xb)
            if out.dim() == 2:
                out = out.mean(dim=0)
            parts.append(out.detach().to(torch.float64).cpu().numpy().astype(np.float64))
    return np.concatenate(parts, axis=0)


class TabMBatchEnsemble394(nn.Module):
    """BatchEnsemble TabM k members, 3 layers, d=256, Rademacher layer-0, zero-init per-member readout."""
    def __init__(self, n_cont, hidden=256, n_layers=3, k=16, dropout=0.20, m383=None):
        super().__init__()
        if m383 is None:
            raise ValueError("[394] m383 required for BatchEnsembleLinear383")
        self.k = int(k); self.n_layers = int(n_layers); self.n_cont = int(n_cont)
        self.in_ln = nn.LayerNorm(self.n_cont)
        layers = []
        for i in range(self.n_layers):
            layers.append(m383.BatchEnsembleLinear383(self.n_cont if i == 0 else int(hidden), int(hidden),
                                                      self.k, random_r=(i == 0)))
        self.layers = nn.ModuleList(layers)
        self.drop = nn.Dropout(float(dropout))
        self.out_ln = nn.LayerNorm(int(hidden))
        self.head_w = nn.Parameter(torch.zeros(self.k, int(hidden)))
        self.head_b = nn.Parameter(torch.zeros(self.k))

    def forward(self, cont):
        if cont.dim() != 2:
            raise ValueError(f"[394] TabM input rank {cont.dim()}")
        h = self.in_ln(cont)
        for layer in self.layers:
            h = layer(h)
            h = self.drop(F.silu(h))
        out = (F.silu(self.out_ln(h)) * self.head_w[:, None, :]).sum(dim=-1) + self.head_b[:, None]
        return out  # (k, B)


def _ckpt_path_394(ckpt_dir, head, k, sd):
    if ckpt_dir is None:
        return None
    return Path(ckpt_dir) / f"{head}_fold{int(k)}_s{int(sd)}.npz"


def _load_seed_ckpt_394(p):
    z = np.load(p, allow_pickle=False)
    try:
        pv = np.asarray(z["va"], np.float64).ravel()
        pt = np.asarray(z["te"], np.float64).ravel()
        meta = json.loads(str(z["meta"]))
    finally:
        z.close()
    return pv, pt, meta


def _save_seed_ckpt_394(p, pv, pt, meta):
    return atomic_npz(p, va=np.asarray(pv, np.float64).ravel(), te=np.asarray(pt, np.float64).ravel(),
                      meta=np.array(json.dumps(meta, default=str)))


def compute_gam_offset_394(m383, raw20, numeric40, cats7, noise_fp8, bpe_k0, bpe_k1, y, folds, fold,
                           fast=False, log=None):
    """Exact pinned #383 honest zero-inner-TE-echo GAM offset for fold k."""
    y = np.asarray(y, np.int64).ravel(); folds = np.asarray(folds, np.int64).ravel()
    tr_idx = np.flatnonzero(folds != fold).astype(np.int64)
    Z_tr, Z_va, Z_te, TE_tr, TE_va, TE_te, gam_aux = m383.build_fold_gam_design_383(
        raw20, numeric40, cats7, noise_fp8, bpe_k0, bpe_k1, y, folds, int(fold), fast=bool(fast))
    z_tr, z_va, z_te, gam_meta = m383.fit_gam_offset_383(Z_tr, Z_va, Z_te, y[tr_idx], int(fold), fast=bool(fast), aux=gam_aux)
    if not (np.isfinite(z_tr).all() and np.isfinite(z_va).all() and np.isfinite(z_te).all()):
        raise RuntimeError(f"[394] nonfinite GAM offset fold{fold}")
    return z_tr, z_va, z_te, gam_meta


def train_tabm_head_394(Xtr, Xva, Xte, z_tr, z_va, z_te, y_tr, fold, cfg, ckpt_dir=None, log=None, m383=None):
    """Pinned #383 GAM offset + BatchEnsemble TabM k=16; 12 ep, b=2048, OneCycleLR 1.5e-3, wd .05, EMA .998, 3 seeds."""
    if m383 is None:
        m383 = load_m383_pinned()
    device = torch.device(str(cfg.get("device", "cpu")))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("[394] cuda requested but CUDA unavailable")
    is_cuda = device.type == "cuda"
    seeds = [int(x) for x in cfg["seeds"]]
    epochs = int(cfg["epochs"]); batch = int(cfg["batch"]); hidden = int(cfg["hidden"])
    n_layers = int(cfg["tabm_layers"]); k_members = int(cfg["tabm_k"])
    dropout = float(cfg["dropout"]); lr = float(cfg["lr"]); wd = float(cfg["wd"])
    ema_decay = float(cfg["ema_decay"]); eval_batch = int(cfg["eval_batch"])
    Xtr = np.asarray(Xtr, np.float32); Xva = np.asarray(Xva, np.float32); Xte = np.asarray(Xte, np.float32)
    z_tr = np.asarray(z_tr, np.float32).ravel(); z_va = np.asarray(z_va, np.float32).ravel(); z_te = np.asarray(z_te, np.float32).ravel()
    y_tr = np.asarray(y_tr, np.float32).ravel()
    if not (len(Xtr) == len(z_tr) == len(y_tr) and len(Xva) == len(z_va) and len(Xte) == len(z_te)):
        raise ValueError("[394] TabM row alignment mismatch")
    # Append outer-train standardized z_gam so TabM can learn risk-band-conditional disagreement corrections
    zmu = float(z_tr.astype(np.float64).mean()); zsd = max(float(z_tr.astype(np.float64).std()), 1e-6)
    clip = float(cfg.get("feature_clip", 8.0))
    Xtr = np.column_stack([Xtr, np.clip((z_tr.astype(np.float64) - zmu) / zsd, -clip, clip).astype(np.float32)])
    Xva = np.column_stack([Xva, np.clip((z_va.astype(np.float64) - zmu) / zsd, -clip, clip).astype(np.float32)])
    Xte = np.column_stack([Xte, np.clip((z_te.astype(np.float64) - zmu) / zsd, -clip, clip).astype(np.float32)])
    n_cont = int(Xtr.shape[1])

    def fit_seed(sd_seed):
        torch.manual_seed(int(sd_seed)); np.random.seed(int(sd_seed)); random.seed(int(sd_seed))
        if is_cuda:
            torch.cuda.manual_seed_all(int(sd_seed)); torch.cuda.reset_peak_memory_stats()
        model = TabMBatchEnsemble394(n_cont, hidden=hidden, n_layers=n_layers, k=k_members,
                                     dropout=dropout, m383=m383).to(device)
        opt_kwargs = {"lr": lr, "weight_decay": wd}
        if is_cuda:
            opt_kwargs["fused"] = True
        try:
            opt = torch.optim.AdamW(model.parameters(), **opt_kwargs)
        except (TypeError, RuntimeError):
            opt_kwargs.pop("fused", None)
            opt = torch.optim.AdamW(model.parameters(), **opt_kwargs)
        steps_per = max(1, (len(Xtr) + batch - 1) // batch)
        total_steps = max(1, epochs * steps_per)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, total_steps=total_steps, pct_start=0.20, anneal_strategy="cos",
            div_factor=25.0, final_div_factor=6.0, three_phase=False, cycle_momentum=False)
        ema = m383.ManualEMA383(model, ema_decay)
        rng = np.random.default_rng(int(sd_seed) + 1000 + int(fold) * 37)
        model.train(); last_loss = float("nan"); t_seed = time.time()
        for ep in range(epochs):
            perm = rng.permutation(len(Xtr))
            ep_loss = 0.0; n_seen = 0
            for st in range(0, len(Xtr), batch):
                loc = perm[st:st + batch]
                xb = torch.from_numpy(Xtr[loc]).to(device=device, dtype=torch.float32)
                yb = torch.from_numpy(y_tr[loc]).to(device=device, dtype=torch.float32)
                gb = torch.from_numpy(z_tr[loc]).to(device=device, dtype=torch.float32)
                opt.zero_grad(set_to_none=True)
                amp_ctx = torch.autocast(device_type=("cuda" if is_cuda else "cpu"), dtype=torch.bfloat16, enabled=is_cuda)
                with amp_ctx:
                    res = model(xb).float()
                    logits = res + gb.unsqueeze(0)
                    loss = F.binary_cross_entropy_with_logits(logits, yb.unsqueeze(0).expand_as(logits))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); ema.update(model)
                ep_loss += float(loss.detach().to(torch.float32).cpu().item()) * len(loc)
                n_seen += len(loc)
            last_loss = ep_loss / max(1, n_seen)
        ema.copy_to(model)
        net_v = _eval_net_fp32_394(model, Xva, device, eval_batch)
        net_t = _eval_net_fp32_394(model, Xte, device, eval_batch)
        pv = z_va.astype(np.float64) + net_v
        pt = z_te.astype(np.float64) + net_t
        if not (np.isfinite(pv).all() and np.isfinite(pt).all()):
            raise RuntimeError(f"[394] nonfinite logits fold{fold} seed{sd_seed}")
        peak_mb = 0.0; vram_frac = 0.0
        if is_cuda:
            peak = int(torch.cuda.max_memory_allocated()); total = int(torch.cuda.get_device_properties(0).total_memory)
            peak_mb = float(peak) / (1 << 20); vram_frac = float(peak) / float(total)
        meta = {"model": "BatchEnsemble_TabM394_k16", "device": str(device), "seeds": [int(sd_seed)],
                "epochs": epochs, "batch": batch, "hidden": hidden, "dropout": dropout, "lr": lr, "wd": wd,
                "ema_decay": ema_decay, "tabm_layers": n_layers, "tabm_k": k_members,
                "n_features_cont": n_cont, "n_fit": int(len(Xtr)),
                "loss": "BCEWithLogits(z_gam_383 + mean_k TabM(x), y) on outer-train rows only",
                "zero_init_final_linear": True, "tabm_member_readout": "per-member zero-init head_w(k,hidden)+head_b(k); eval mean over k",
                "amp_bf16": bool(is_cuda), "fused_adamw": bool(is_cuda), "tf32_off_eval": True,
                "train_loss_last": float(last_loss), "zero_es": True,
                "peak_vram_mb": peak_mb, "vram_frac": vram_frac, "elapsed_s": round(time.time() - t_seed, 1)}
        del model, opt, sched, ema
        if is_cuda:
            torch.cuda.empty_cache()
        gc.collect()
        return pv, pt, meta

    va_preds, te_preds, smetas = [], [], []
    n_va, n_te = len(Xva), len(Xte)
    for sd in seeds:
        p = _ckpt_path_394(ckpt_dir, HEAD_B, fold, sd)
        if p is not None and Path(p).is_file():
            pv, pt, meta = _load_seed_ckpt_394(p)
            meta = dict(meta); meta["resumed_from_checkpoint"] = True
        else:
            pv, pt, meta = fit_seed(sd)
            meta = dict(meta); meta.update({"head": HEAD_B, "fold": int(fold), "seed": int(sd)})
            if p is not None:
                _save_seed_ckpt_394(p, pv, pt, meta)
        pv = np.asarray(pv, np.float64).ravel(); pt = np.asarray(pt, np.float64).ravel()
        if pv.shape != (n_va,) or pt.shape != (n_te,) or not (np.isfinite(pv).all() and np.isfinite(pt).all()):
            raise RuntimeError(f"[394] invalid predictions fold{fold} seed{sd} shapes {pv.shape}/{pt.shape}")
        va_preds.append(pv); te_preds.append(pt); smetas.append(meta)
    pv_mean = np.mean(np.stack(va_preds, 0), axis=0)
    pt_mean = np.mean(np.stack(te_preds, 0), axis=0)
    meta = {"head": HEAD_B, "fold": int(fold), "seeds": seeds, "seed_metas": smetas, "n_seeds": len(seeds),
            "params": {kk: vv for kk, vv in cfg.items() if kk not in ("seeds",)}}
    if log is not None:
        log(f"[394] HeadB fold{fold} seeds_done={len(seeds)} resumed={[bool(m.get('resumed_from_checkpoint')) for m in smetas]}")
    return pv_mean, pt_mean, meta


# ================================================================== assembly
def assemble_394(out_dir, y, folds, n_test, preds, a1_test, cfg, meta):
    """preds: {head: (oof_raw (N,), test_folds (5,N_test))}; canonical SKF5-42 outputs + Sp(test,A1) fail-fast."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y, np.int64).ravel(); folds = np.asarray(folds, np.int64).ravel()
    heads_report = {}; files = {}; lines = ["# #394 Clean Cross-Backbone Field-LLR Disagreement (Direct SmoothedAUC + GAM-Offset TabM)", "",
             f"- generated `{now()}`; script sha `{sha_file(__file__)}`",
             f"- backbones: {meta.get('backbones')}; n_features={meta.get('n_features')}; base_feature={meta.get('has_base')}",
             "", "| head | OOF AUC | raw OOF AUC | fold AUCs | stdR | Sp(test,A1) |", "|---|---:|---:|---|---:|---:|"]
    for head, (oof_raw, test_folds) in preds.items():
        oof_raw = np.asarray(oof_raw, np.float64).ravel(); test_folds = np.asarray(test_folds, np.float64)
        if oof_raw.shape != (len(y),) or test_folds.shape != (5, n_test):
            raise ValueError(f"[394] {head} shape mismatch {oof_raw.shape}/{test_folds.shape}")
        if not (np.isfinite(oof_raw).all() and np.isfinite(test_folds).all()):
            raise ValueError(f"[394] {head} nonfinite predictions")
        test_mean = test_folds.mean(axis=0)
        oof = per_fold_z(oof_raw, folds); test = global_z(test_mean)
        sp_a1 = None
        if a1_test is not None:
            sp_a1 = float(spearmanr(test_mean, a1_test).statistic)
            if not np.isfinite(sp_a1) or sp_a1 < 0.25:
                raise ValueError(f"[394] {head} sp_A1 fail-fast: {sp_a1:.6f} < 0.25")
        arrs = [("oof", oof, np.float64), ("oof_raw", oof_raw, np.float64),
                ("test_folds", test_folds, np.float64), ("test", test, np.float64)]
        hfiles = {}
        for suf, arr, dt in arrs:
            fn = f"{head}_{suf}.npy"; sh = atomic_npy(out_dir / fn, arr, dtype=dt)
            hfiles[fn] = {"sha256": sh, "shape": list(np.asarray(arr).shape), "dtype": str(np.asarray(arr).dtype),
                          "bytes": int((out_dir / fn).stat().st_size)}
        f_aucs = [auc(y[folds == k], oof_raw[folds == k]) for k in range(5)]
        hrep = {"head": head, "oof_auc": auc(y, oof), "raw_oof_auc": auc(y, oof_raw), "fold_aucs": f_aucs,
                "stdR": float(np.std(test) / (np.std(oof) + 1e-12)), "sp_A1": sp_a1, "files": hfiles}
        heads_report[head] = hrep
        lines.append(f"| `{head}` | {hrep['oof_auc']:.7f} | {hrep['raw_oof_auc']:.7f} | {[round(x, 6) for x in f_aucs]} | {hrep['stdR']:.5f} | {sp_a1} |")
        files.update(hfiles)
    report = {"suite": "394_clean_cross_backbone_fieldllr_disagreement_tabm", "generated": now(),
              "script_sha256": sha_file(__file__), "status": "complete", "canonical_folds": "SKF5-42",
              "n_train": int(len(y)), "n_test": int(n_test), "backbones": meta.get("backbones"),
              "n_features": meta.get("n_features"), "has_base": meta.get("has_base"),
              "config": cfg, "heads": heads_report, "fold_metas": meta.get("fold_metas", []),
              "zero_outer_val_early_stopping": True, "zero_outer_val_leakage": True,
              "zero_tabpfn_or_submission": True, "cpu_only_head_A": True, "pinned_383_sha256": M383_SHA_PIN}
    atomic_json(out_dir / "report_394.json", report)
    atomic_text(out_dir / "summary_394.md", "\n".join(lines) + "\n")
    manifest = {"task": "394 manifest", "script_sha256": sha_file(__file__), "n_files": 0, "files": {}}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "manifest_394.json" and not p.name.endswith(".tmp") and ".tmp." not in p.name:
            rec = {"bytes": int(p.stat().st_size), "sha256": sha_file(p)}
            if p.suffix == ".npy":
                a = np.load(p, mmap_mode="r", allow_pickle=False); rec["shape"] = list(a.shape); rec["dtype"] = str(a.dtype)
            manifest["files"][p.relative_to(out_dir).as_posix()] = rec
    manifest["n_files"] = len(manifest["files"])
    atomic_json(out_dir / "manifest_394.json", manifest)
    return report


# ================================================================== selftest
def _make_synthetic_394(seed=394, n_tr=120, n_te=48, M=3):
    m383 = load_m383_pinned()
    raw20, numeric40, cats7, noise_fp8, cat_cards, y, folds, a1_test = m383._make_synthetic_383(seed=seed, n_tr=n_tr, n_te=n_te)
    rng = np.random.default_rng(int(seed) + 7)
    sig = (raw20[:, 14] - raw20[:, 15]).astype(np.float64)
    sig_tr = sig[:n_tr]; sig_te = sig[n_tr:]
    backbones = []
    for m in range(M):
        val = (rng.normal(scale=0.6 + 0.1 * m, size=(n_tr, 27)) + 0.7 * sig_tr[:, None] * (1.0 + 0.1 * m)).astype(np.float32)
        test = (rng.normal(scale=0.6 + 0.1 * m, size=(n_te, 27)) + 0.7 * sig_te[:, None] * (1.0 + 0.1 * m)).astype(np.float32)
        backbones.append({"name": f"bb{m}", "val": val, "test": test, "val_path": "", "test_path": ""})
    base_oof = (0.5 * sig_tr + rng.normal(scale=0.3, size=n_tr)).astype(np.float64)
    base_test = (0.5 * sig_te + rng.normal(scale=0.3, size=n_te)).astype(np.float64)
    return m383, raw20, numeric40, cats7, noise_fp8, cat_cards, y, folds, a1_test, backbones, base_oof, base_test


def selftest():
    t0 = time.perf_counter(); checks = []
    def chk(name, ok, info=""):
        checks.append({"name": name, "passed": bool(ok), "info": str(info)})
        print(f"[394 selftest] {'PASS' if ok else 'FAIL'} {name} {info}", flush=True)
        if not ok:
            raise AssertionError(f"[394] selftest FAILED {name}: {info}")
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    SELFTEST_DIR.mkdir(parents=True, exist_ok=True)
    work = SELFTEST_DIR / "work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    out_before = {p.name: (int(p.stat().st_size), int(p.stat().st_mtime_ns)) for p in OUT_DEFAULT.iterdir() if p.is_file()} if OUT_DEFAULT.is_dir() else {}
    # ---- 0 AST + recipe defaults + pinned 383 SHA
    src = Path(__file__).read_text(encoding="utf-8"); tree = ast.parse(src); bad = []
    forb = {"tabpfn", "tabpfn_client", "requests", "socket", "urllib", "http", "kaggle", "modal", "vastai", "wandb", "cupy", "openai", "anthropic"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in forb:
                    bad.append(a.name)
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in forb:
            bad.append(node.module)
    assert not bad, bad
    assert abs(DEFAULT_CFG["tau"] - 0.05) < 1e-12 and DEFAULT_CFG["auc_inner_folds"] == 3
    assert DEFAULT_CFG["epochs"] == 12 and DEFAULT_CFG["batch"] == 2048 and DEFAULT_CFG["hidden"] == 256
    assert DEFAULT_CFG["tabm_layers"] == 3 and DEFAULT_CFG["tabm_k"] == 16
    assert abs(DEFAULT_CFG["lr"] - 1.5e-3) < 1e-12 and abs(DEFAULT_CFG["wd"] - 0.05) < 1e-12
    assert abs(DEFAULT_CFG["ema_decay"] - 0.998) < 1e-12 and DEFAULT_CFG["seeds"] == [42, 43, 44]
    assert HEAD_A == "394_cross_backbone_fieldllr_directauc_linear"
    assert HEAD_B == "394_cross_backbone_fieldllr_gam_offset_tabm_k16_3s"
    assert sha_file(M383_PATH) == M383_SHA_PIN
    chk("0_ast_clean_pinned383_sha_and_recipe_defaults", True,
        f"tau=0.05 inner3 12ep b2048 k16 d256 lr1.5e-3 wd.05 ema.998 seeds42/43/44; 383={M383_SHA_PIN[:12]}")
    # ---- 1 synthetic 3-backbone discovery (N,27) + incomplete ignored
    m383, raw20, numeric40, cats7, noise_fp8, cat_cards, y, folds, a1_test, synth_backbones, base_oof, base_test = _make_synthetic_394(seed=394, n_tr=120, n_te=48, M=3)
    n_train = len(y); n_test = len(a1_test)
    bb_root = work / "backbones"
    for i, bb in enumerate(synth_backbones):
        d = bb_root / f"bb{i}"; d.mkdir(parents=True, exist_ok=True)
        np.save(d / "val_field_llr.npy", bb["val"]); np.save(d / "test_field_llr.npy", bb["test"])
    inc = bb_root / "bb_incomplete"; inc.mkdir(parents=True, exist_ok=True)
    np.save(inc / "val_field_llr.npy", synth_backbones[0]["val"])
    # duplicate exact pair must be deduped by SHA
    dup = bb_root / "bb0_dup"; dup.mkdir(parents=True, exist_ok=True)
    np.save(dup / "val_field_llr.npy", synth_backbones[0]["val"]); np.save(dup / "test_field_llr.npy", synth_backbones[0]["test"])
    backbones = discover_fieldllr394([str(bb_root)], n_train, n_test, log=None)
    assert len(backbones) == 3 and all(it["val"].shape == (n_train, 27) and it["test"].shape == (n_test, 27) for it in backbones)
    chk("1_synthetic_3_backbone_N27_discovery_incomplete_ignored_dup_dedup", True, f"found={len(backbones)} names={[Path(it['name']).name for it in backbones]}")
    # ---- 2 fold0 outer-val label flip exact 0.0 for BOTH heads (val+test)
    feats = build_fold_features_394(backbones, folds, base_oof, base_test, fold=0, clip=float(DEFAULT_CFG["feature_clip"]))
    Dn = feats["n_features"]; tr_idx = feats["tr_idx"]; va_idx = feats["va_idx"]
    assert feats["Xtr"].shape == (len(tr_idx), Dn) and feats["Xva"].shape == (len(va_idx), Dn) and feats["Xte"].shape == (n_test, Dn)
    assert np.isfinite(feats["Xtr"]).all() and np.isfinite(feats["Xva"]).all() and np.isfinite(feats["Xte"]).all()
    assert Dn == len(feature_names_394(3, has_base=True))
    cfgA = dict(DEFAULT_CFG); cfgA.update({"device": "cpu", "auc_lam_grid": [1e-3, 1e-2, 1e-1],
                                           "auc_maxiter": 80, "auc_grid_g": 1024, "auc_grid_range": 12.0,
                                           "auc_inner_folds": 3, "tau": 0.05})
    thetaA, infoA = fit_head_A_394(feats["Xtr"], y[tr_idx], cfgA, fold=0, log=None)
    pvA = predict_linear_394(thetaA, feats["Xva"]); ptA = predict_linear_394(thetaA, feats["Xte"])
    assert np.isfinite(pvA).all() and np.isfinite(ptA).all()
    assert infoA["train_loss_final"] <= infoA["train_loss_initial"] + 1e-9, (infoA["train_loss_initial"], infoA["train_loss_final"])
    yf = y.copy(); m0 = folds == 0; yf[m0] = 1 - yf[m0]
    thetaAf, _infoAf = fit_head_A_394(feats["Xtr"], yf[tr_idx], cfgA, fold=0, log=None)
    pvAf = predict_linear_394(thetaAf, feats["Xva"]); ptAf = predict_linear_394(thetaAf, feats["Xte"])
    flipA = [float(np.max(np.abs(pvA - pvAf))), float(np.max(np.abs(ptA - ptAf)))]
    assert flipA[0] == 0.0 and flipA[1] == 0.0, flipA
    # Head B: pinned 383 GAM offset + TabM (CPU tiny)
    bpe_k0, bpe_k1 = m383.build_bpe_keys(raw20[:, 2])
    ztr, zva, zte, gam_meta = compute_gam_offset_394(m383, raw20, numeric40, cats7, noise_fp8, bpe_k0, bpe_k1, y, folds, 0, fast=True)
    assert np.isfinite(ztr).all() and np.isfinite(zva).all() and np.isfinite(zte).all()
    cfgB = dict(DEFAULT_CFG); cfgB.update({"device": "cpu", "seeds": [42], "epochs": 1, "batch": 16,
                                           "hidden": 16, "tabm_layers": 1, "tabm_k": 4, "dropout": 0.20,
                                           "eval_batch": 128, "lr": 1.5e-3, "wd": 0.05, "ema_decay": 0.998})
    ckdir = work / "ckpt"
    pvB, ptB, metaB = train_tabm_head_394(feats["Xtr"], feats["Xva"], feats["Xte"], ztr, zva, zte, y[tr_idx], 0,
                                          cfgB, ckpt_dir=ckdir, log=None, m383=m383)
    assert np.isfinite(pvB).all() and np.isfinite(ptB).all()
    ztr_f, zva_f, zte_f, _gw = compute_gam_offset_394(m383, raw20, numeric40, cats7, noise_fp8, bpe_k0, bpe_k1, yf, folds, 0, fast=True)
    assert max(float(np.max(np.abs(ztr - ztr_f))), float(np.max(np.abs(zva - zva_f))), float(np.max(np.abs(zte - zte_f)))) == 0.0
    pvBf, ptBf, _metaBf = train_tabm_head_394(feats["Xtr"], feats["Xva"], feats["Xte"], ztr_f, zva_f, zte_f, yf[tr_idx], 0,
                                              cfgB, ckpt_dir=None, log=None, m383=m383)
    flipB = [float(np.max(np.abs(pvB - pvBf))), float(np.max(np.abs(ptB - ptBf)))]
    assert flipB[0] == 0.0 and flipB[1] == 0.0, flipB
    chk("2_fold0_outer_val_flip_exact_0.0_both_heads_val_test", True,
        {"HeadA": flipA, "HeadB": flipB, "D_features": Dn, "HeadA_lam": infoA["lam"]})
    # ---- 3 Head B fold/seed ckpt resume exact 0.0
    ckfiles = sorted(ckdir.glob("*.npz"))
    assert len(ckfiles) == 1, [str(p) for p in ckfiles]
    pvBr, ptBr, metaBr = train_tabm_head_394(feats["Xtr"], feats["Xva"], feats["Xte"], ztr, zva, zte, y[tr_idx], 0,
                                             cfgB, ckpt_dir=ckdir, log=None, m383=m383)
    res = [float(np.max(np.abs(pvB - pvBr))), float(np.max(np.abs(ptB - ptBr)))]
    assert res[0] == 0.0 and res[1] == 0.0, res
    assert bool(metaBr["seed_metas"][0].get("resumed_from_checkpoint")) is True
    chk("3_headB_fold_seed_ckpt_resume_exact_0.0", True, {"resume_diff": res, "ckpt": ckfiles[0].name})
    # ---- 4 features summary stats sanity & optional base feature count
    feats_nobase = build_fold_features_394(backbones, folds, None, None, fold=0, clip=float(DEFAULT_CFG["feature_clip"]))
    assert feats_nobase["n_features"] == Dn - 1 and np.isfinite(feats_nobase["Xtr"]).all()
    chk("4_optional_base_feature_and_outer_standardized_features_finite", True,
        f"n_features base={Dn} nobase={feats_nobase['n_features']}")
    shutil.rmtree(work, ignore_errors=True)
    out_after = {p.name: (int(p.stat().st_size), int(p.stat().st_mtime_ns)) for p in OUT_DEFAULT.iterdir() if p.is_file()} if OUT_DEFAULT.is_dir() else {}
    assert out_before == out_after
    report = {"task": "394 selftest", "checks": checks, "n_checks": len(checks), "n_pass": len(checks), "n_fail": 0,
              "selftest": "PASS", "script_sha256": sha_file(__file__), "pinned_383_sha256": M383_SHA_PIN,
              "elapsed_seconds": round(time.perf_counter() - t0, 3),
              "results": {"flip": {"HeadA": flipA, "HeadB": flipB}, "resume_diff": res,
                          "headA_lam": infoA["lam"], "headA_loss": [infoA["train_loss_initial"], infoA["train_loss_final"]],
                          "headB_gam_meta_inner_oof_auc": gam_meta.get("inner_oof_auc")}}
    atomic_json(SELFTEST_JSON, report)
    print(f"[394 selftest] ALL {report['n_pass']}/{report['n_checks']} PASS elapsed={report['elapsed_seconds']}s report={SELFTEST_JSON}", flush=True)
    return report


# ================================================================== production
def run_production(args):
    out_root = Path(args.out_dir).resolve() if args.out_dir else OUT_DEFAULT
    out_root.mkdir(parents=True, exist_ok=True)
    logp = out_root / "logs" / "394.log"; logp.parent.mkdir(parents=True, exist_ok=True)

    def lg(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(logp, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    t0 = time.time()
    try:
        torch.set_num_threads(max(1, int(args.n_jobs)))
    except Exception:
        pass
    device_str = str(args.device)
    if device_str == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("[394] --device cuda requested but CUDA unavailable")
    m383 = load_m383_pinned()
    m357 = load_mod(M357_PATH, "m357_394")
    m360l = load_mod(M360L_PATH, "m360l_394")
    lg("[394] loading canonical tabular data via #360l loader ...")
    data, _dmeta = m360l.load_real_data_360l(m357, int(args.n_jobs), log=lambda *a, **k: None)
    y = data["y"].astype(np.int64).ravel(); folds = data["folds"].astype(np.int64).ravel()
    numeric40 = data["numeric40"].astype(np.float32); raw20 = numeric40[:, :20]
    cats7 = data["cats"].astype(np.int32); noise_fp8 = data["noise_fp8"].astype(np.float32)
    n_train = len(y); n_test = int(len(raw20) - n_train)
    if n_train != N_TRAIN or n_test != N_TEST:
        raise ValueError(f"[394] canonical shapes {n_train}/{n_test} != {N_TRAIN}/{N_TEST}")
    if not A1_TEST_PATH.is_file():
        raise FileNotFoundError(f"[394] A1 test anchor missing {A1_TEST_PATH}")
    a1_test = np.load(A1_TEST_PATH, allow_pickle=False).astype(np.float64).ravel()
    if len(a1_test) != n_test:
        raise ValueError("[394] A1 test length mismatch")
    roots = [x.strip() for x in str(args.backbone_dirs).split(",") if x.strip()]
    if not roots:
        raise ValueError("[394] --backbone-dirs required")
    backbones = discover_fieldllr394(roots, n_train, n_test, log=lg)
    base_oof = np.load(args.base_oof, allow_pickle=False).astype(np.float64).ravel() if args.base_oof else None
    base_test = np.load(args.base_test, allow_pickle=False).astype(np.float64).ravel() if args.base_test else None
    if (base_oof is None) != (base_test is None):
        raise ValueError("[394] provide both --base-oof and --base-test")
    cfg = dict(DEFAULT_CFG); cfg["device"] = device_str; cfg["n_jobs"] = int(args.n_jobs)
    lg(f"[394] START device={device_str} backbones={len(backbones)} base={base_oof is not None} "
       f"tau={cfg['tau']} inner={cfg['auc_inner_folds']} HeadB seeds={cfg['seeds']} epochs={cfg['epochs']} batch={cfg['batch']}")
    bpe_k0, bpe_k1 = m383.build_bpe_keys(raw20[:, 2])
    oofA = np.full(n_train, np.nan, np.float64); tfA = np.zeros((5, n_test), np.float64)
    oofB = np.full(n_train, np.nan, np.float64); tfB = np.zeros((5, n_test), np.float64)
    fold_metas = []; feature_names = None
    ckpt_dir = out_root / "ckpt"; ckpt_dir.mkdir(exist_ok=True)
    for k in range(5):
        t_k = time.time()
        feats = build_fold_features_394(backbones, folds, base_oof, base_test, fold=k, clip=float(cfg["feature_clip"]))
        feature_names = feats["feature_names"]; tr_idx = feats["tr_idx"]; va_idx = feats["va_idx"]
        lg(f"[394] fold{k} features Xtr={feats['Xtr'].shape} Xva={feats['Xva'].shape} Xte={feats['Xte'].shape}")
        fd = out_root / "folds" / f"fold{k}"; fd.mkdir(parents=True, exist_ok=True)
        # Head A (pure CPU, resume if already saved)
        if (fd / "headA_val.npy").is_file() and (fd / "headA_test.npy").is_file() and (fd / "fold_meta.json").is_file():
            pvA = np.load(fd / "headA_val.npy", allow_pickle=False).astype(np.float64)
            ptA = np.load(fd / "headA_test.npy", allow_pickle=False).astype(np.float64)
            infoA = json.loads((fd / "fold_meta.json").read_text(encoding="utf-8")).get("HeadA", {"resumed": True})
            lg(f"[394] HeadA fold{k} resumed from saved arrays")
        else:
            thetaA, infoA = fit_head_A_394(feats["Xtr"], y[tr_idx], cfg, fold=k, log=lg)
            pvA = predict_linear_394(thetaA, feats["Xva"]); ptA = predict_linear_394(thetaA, feats["Xte"])
            atomic_npy(fd / "headA_val.npy", pvA); atomic_npy(fd / "headA_test.npy", ptA)
        oofA[va_idx] = pvA; tfA[k] = ptA
        # Head B: pinned 383 GAM offset + BatchEnsemble TabM (resume if already saved)
        if (fd / "headB_val.npy").is_file() and (fd / "headB_test.npy").is_file() and (fd / "fold_meta.json").is_file():
            pvB = np.load(fd / "headB_val.npy", allow_pickle=False).astype(np.float64)
            ptB = np.load(fd / "headB_test.npy", allow_pickle=False).astype(np.float64)
            _fm_prev = json.loads((fd / "fold_meta.json").read_text(encoding="utf-8"))
            gam_meta = _fm_prev.get("gam", {"resumed": True})
            metaB = _fm_prev.get("HeadB", {"resumed": True})
            oofB[va_idx] = pvB; tfB[k] = ptB
            fold_metas.append(_fm_prev)
            lg(f"[394] fold{k} HeadB resumed from saved arrays (val_auc_A={_fm_prev.get('val_auc_A'):.6f} val_auc_B={_fm_prev.get('val_auc_B'):.6f})")
            del feats
            gc.collect()
            continue
        ztr, zva, zte, gam_meta = compute_gam_offset_394(m383, raw20, numeric40, cats7, noise_fp8,
                                                         bpe_k0, bpe_k1, y, folds, k, fast=bool(cfg["gam_fast"]))
        pvB, ptB, metaB = train_tabm_head_394(feats["Xtr"], feats["Xva"], feats["Xte"], ztr, zva, zte,
                                              y[tr_idx], k, cfg, ckpt_dir=ckpt_dir, log=lg, m383=m383)
        oofB[va_idx] = pvB; tfB[k] = ptB
        atomic_npy(fd / "headB_val.npy", pvB); atomic_npy(fd / "headB_test.npy", ptB)
        fmeta = {"fold": k, "HeadA": infoA, "gam": gam_meta, "HeadB": metaB,
                 "val_auc_A": auc(y[va_idx], pvA), "val_auc_B": auc(y[va_idx], pvB), "elapsed_s": round(time.time() - t_k, 1)}
        atomic_json(fd / "fold_meta.json", fmeta)
        fold_metas.append(fmeta)
        lg(f"[394] fold{k} DONE val_auc_A={fmeta['val_auc_A']:.6f} val_auc_B={fmeta['val_auc_B']:.6f} "
           f"sp_gam_vs_A1={float(spearmanr(zte, a1_test).statistic):.4f} elapsed={fmeta['elapsed_s']}s")
        del feats, ztr, zva, zte
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    atomic_json(out_root / "features_394.json",
                {"feature_names": feature_names, "n_features": len(feature_names),
                 "backbones": [it["name"] for it in backbones], "has_base": base_oof is not None,
                 "pinned_383_sha256": M383_SHA_PIN})
    meta = {"backbones": [it["name"] for it in backbones], "n_features": len(feature_names),
            "has_base": base_oof is not None, "fold_metas": fold_metas}
    rep = assemble_394(out_root, y, folds, n_test, {HEAD_A: (oofA, tfA), HEAD_B: (oofB, tfB)}, a1_test, cfg, meta)
    lg(f"[394] COMPLETE elapsed={time.time()-t0:.1f}s out={out_root} "
       f"A={rep['heads'][HEAD_A]['oof_auc']:.6f} B={rep['heads'][HEAD_B]['oof_auc']:.6f}")


def build_parser():
    ap = argparse.ArgumentParser(description="#394 Cross-backbone field-LLR disagreement + SmoothedAUC linear + GAM-offset TabM")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--backbone-dirs", default="", help="comma-separated roots containing completed val_field_llr.npy/test_field_llr.npy")
    ap.add_argument("--base-oof", default=None)
    ap.add_argument("--base-test", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--n-jobs", type=int, default=8)
    return ap


def main():
    args = build_parser().parse_args()
    if args.selftest:
        selftest(); return
    run_production(args)


if __name__ == "__main__":
    main()
