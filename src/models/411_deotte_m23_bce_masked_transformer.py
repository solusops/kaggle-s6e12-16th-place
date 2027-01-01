#!/usr/bin/env python3
"""#411 Clean exact S6E12 port of Deotte S6E10 m23_bce masked-field transformer + BCE continuation.

Exact architecture/training:
  - 27 raw S6E12 features tokenized by sorted value identity over train+test+orig5k (pd.factorize sort=True,
    NaN -> -999, CLS=0, MASK=1, field tokens from 2; LPOS=27 label lab0/lab0+1; SPOS=28 source lab0+2 Kaggle / lab0+3 orig5k).
  - Enc(vocab): tok Embedding(vocab,256) + learned field Param(1,30,256)*0.02 + pre-norm TransformerEncoder
    L6 d256 h8 ffn1024 dropout0.1 gelu + LayerNorm + mlm Linear(256,vocab).
  - Per outer fold k: Stage-1 Parent trains on all 1,004,556 rows with fold-k val labels MASKED/known=False, test labels
    MASKED/known=False, outer-train + orig5k known=True; 25% field masking, 50% known-label masking, unknown/fold-k labels
    ALWAYS masked and NEVER scored; 15 epochs, batch 1024, AdamW lr5e-4 betas(0.9,0.95) wd0.01 fused CUDA, OneCycle
    pct_start0.05 cos, bf16 autocast, grad_clip1, optional --compile dynamic=False CUDA Linux. Zero-shot val AUC logged
    posthoc only; never early stopping.
  - Stage-2 BCE continuation from parent_f{k}.pt on outer-train Kaggle rows ONLY: label input always MASK, source=Kaggle,
    4 epochs, batch 512, AdamW lr5e-5 linear decay to 0, wd0.01, 10% feature masking, BCE on label-token logit diff;
    average raw logits AND sigmoid probs of epochs 3 and 4; strict fp32/fp16 eval batch 4096.
  - Atomic fold outputs: fold{k}/parent_f{k}.pt, bce_f{k}.pt, val_logit.npy, test_logit.npy, report.json.
  - Canonical assembly: 411_clean_deotte_m23_bce_{oof,oof_raw,test_folds,test}.npy + report_411.json +
    summary_411.md + manifest_411.json (logs excluded) + Sp(test,A1)>=0.25 fail-fast; --folds / --assemble-only.
CPU-only --selftest (<15s).
"""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
import warnings
from contextlib import nullcontext
from pathlib import Path

if "--selftest" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["NVIDIA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

R = Path(os.environ.get("S6E12_ROOT") or Path(__file__).resolve().parents[3]).resolve()
D = R / "agy_memory" / "night_20261224"
TMP = R / "_tmp"
OUT_DEFAULT = D / "clean_deotte_m23_bce_411"
SELFTEST_DIR = TMP / "411_selftest"
SELFTEST_JSON = SELFTEST_DIR / "selftest.json"
TRAIN_CSV = R / "data_raw" / "train.csv"
TEST_CSV = R / "data_raw" / "test.csv"
ORIG5K_CSV = TMP / "vast_bundle_346" / "bundle_346" / "orig5k" / "employee_attrition_hr_2026.csv"
FOLDS_PATH = R / "banks" / "darius_super" / "folds_skf5_seed42.npy"
A1_TEST_PATH = TMP / "vast_bundle_346" / "bundle_346" / "anchors" / "A1_Opt2_22u_test.npy"
N_TRAIN, N_TEST, N_ORIG = 699689, 299867, 5000
TARGET = "attrition"
RAW27 = ["age", "job_level", "monthly_income", "stock_option_level", "salary_hike_pct",
         "years_at_company", "total_working_years", "years_since_promotion", "num_prior_companies",
         "commute_minutes", "overtime_hours_per_week", "business_travel_days_per_year", "training_hours",
         "manager_support_score", "burnout_score", "engagement_score", "work_life_balance_score",
         "performance_rating", "last_review_score", "perceived_ai_job_risk",
         "gender", "marital_status", "education_level", "department", "job_role", "work_mode", "uses_ai_tools_at_work"]
NF = len(RAW27)
LPOS = NF
SPOS = NF + 1
CLS = 0
MASK = 1
DIM, LAYERS, HEADS, FFN, DROPOUT = 256, 6, 8, 1024, 0.1
P_EPOCHS, P_BATCH, P_LR, P_MASK, P_LABEL_MASK, P_WD, P_BETAS = 15, 1024, 5e-4, 0.25, 0.5, 0.01, (0.9, 0.95)
BCE_EPOCHS, BCE_BATCH, BCE_LR, BCE_MASK_P, BCE_WD, EVAL_BATCH = 4, 512, 5e-5, 0.10, 0.01, 4096
CANONICAL_BASE = "411_clean_deotte_m23_bce"
FORBIDDEN_IMPORTS = {"tabpfn", "tabpfn_client", "requests", "socket", "urllib", "http", "kaggle", "modal",
                     "vastai", "wandb", "cupy", "openai", "anthropic"}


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


def atomic_torch_save(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}.pt")
    torch.save(obj, str(tmp))
    os.replace(tmp, p)
    return sha_file(p)


def auc(y, s):
    y = np.asarray(y, int).ravel(); s = np.asarray(s, np.float64).ravel()
    if len(y) != len(s):
        raise ValueError(f"[411] auc length mismatch {len(y)} != {len(s)}")
    if len(np.unique(y)) < 2:
        return 0.5
    from sklearn.metrics import roc_auc_score
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(roc_auc_score(y, s))


def per_fold_z(a, folds):
    a = np.asarray(a, np.float64).ravel(); folds = np.asarray(folds, np.int64).ravel()
    out = np.empty(len(a), np.float64)
    for k in range(5):
        m = folds == k; v = a[m]; sd = float(np.std(v))
        out[m] = (v - float(np.mean(v))) / (sd if sd > 1e-30 else 1.0)
    return out


def global_z(a):
    a = np.asarray(a, np.float64).ravel(); sd = float(np.std(a))
    return (a - float(np.mean(a))) / (sd if sd > 1e-30 else 1.0)


def _sigmoid_np(x):
    x = np.asarray(x, np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))


def _autocast_411(device, training):
    if str(device).startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.bfloat16 if training else torch.float16)
    return nullcontext()


def _adamw_411(params, lr, wd, betas=None, device=None):
    kw = {"lr": float(lr), "weight_decay": float(wd)}
    if betas is not None:
        kw["betas"] = tuple(float(x) for x in betas)
    if device is not None and str(device).startswith("cuda"):
        kw["fused"] = True
    try:
        return torch.optim.AdamW(params, **kw)
    except (TypeError, RuntimeError):
        kw.pop("fused", None)
        return torch.optim.AdamW(params, **kw)


def _state_dict_cpu_411(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _maybe_compile_411(model, enabled, device, log=None):
    if not enabled or str(device) != "cuda" or not sys.platform.startswith("linux"):
        return model
    try:
        cm = torch.compile(model, dynamic=False)
        if log is not None:
            log("[411] torch.compile(dynamic=False) ENABLED (CUDA Linux)")
        return cm
    except Exception as e:
        if log is not None:
            log(f"[411] torch.compile skipped: {e}")
        return model


def default_cfg_411(device="cuda", compile=False, tiny=False, **overrides):
    cfg = {
        "device": str(device), "dim": DIM, "layers": LAYERS, "heads": HEADS, "ffn": FFN, "dropout": DROPOUT,
        "p_epochs": P_EPOCHS, "p_batch": P_BATCH, "p_lr": P_LR, "p_mask": P_MASK,
        "p_label_mask": P_LABEL_MASK, "p_wd": P_WD, "p_betas": list(P_BETAS), "parent_seed": 0,
        "parent_eval_batch": 8192, "bce_epochs": BCE_EPOCHS, "bce_batch": BCE_BATCH, "bce_lr": BCE_LR,
        "bce_mask_p": BCE_MASK_P, "bce_wd": BCE_WD, "bce_seed_base": 21000, "eval_batch": EVAL_BATCH,
        "compile": bool(compile),
    }
    if tiny:
        cfg.update({"dim": 16, "layers": 2, "heads": 2, "ffn": 32, "dropout": 0.1})
    cfg.update(overrides)
    return cfg


def _arch_kwargs(cfg):
    return {"dim": int(cfg["dim"]), "layers": int(cfg["layers"]), "heads": int(cfg["heads"]),
            "ffn": int(cfg["ffn"]), "dropout": float(cfg["dropout"])}


class Enc(nn.Module):
    """CLS + 29 field tokens (27 features + label + source) -> pre-norm transformer -> LayerNorm per field."""
    def __init__(self, vocab, dim=DIM, layers=LAYERS, heads=HEADS, ffn=FFN, dropout=DROPOUT):
        super().__init__()
        self.tok = nn.Embedding(int(vocab), int(dim))
        self.field = nn.Parameter(torch.randn(1, NF + 3, int(dim)) * 0.02)
        layer = nn.TransformerEncoderLayer(int(dim), int(heads), int(ffn), dropout=float(dropout),
                                           batch_first=True, norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, int(layers), enable_nested_tensor=False)
        self.ln = nn.LayerNorm(int(dim))
        self.mlm = nn.Linear(int(dim), int(vocab))

    def forward(self, ids):
        cls = torch.zeros(ids.shape[0], 1, dtype=torch.long, device=ids.device)
        h = self.tok(torch.cat([cls, ids], 1)) + self.field
        return self.ln(self.blocks(h))[:, 1:]


# ================================================================== data / tokenization / splits
def labels_411(series):
    if series.dtype == bool or series.dtype.kind in "iu":
        return series.astype(np.int64).to_numpy()
    s = series.astype(str).str.strip().str.lower()
    m = s.map({"true": 1, "false": 0, "1": 1, "0": 0, "yes": 1, "no": 0})
    if m.isna().any():
        raise ValueError("[411] unknown label values")
    return m.astype(np.int64).to_numpy()


def build_codes_411(train_csv=TRAIN_CSV, test_csv=TEST_CSV, orig5k_csv=ORIG5K_CSV, log=None):
    tr = pd.read_csv(train_csv, usecols=RAW27 + [TARGET])
    te = pd.read_csv(test_csv, usecols=RAW27)
    og = pd.read_csv(orig5k_csv, usecols=RAW27 + [TARGET])
    y = labels_411(tr[TARGET]); y_og = labels_411(og[TARGET])
    allv = pd.concat([tr[RAW27], te[RAW27], og[RAW27]], ignore_index=True)
    codes = np.zeros((len(allv), NF + 2), np.int64)
    off = 2
    field_levels = []
    for j, c in enumerate(RAW27):
        vals = allv[c].fillna(-999)
        code, uniq = pd.factorize(vals, sort=True)
        codes[:, j] = (code + off).astype(np.int64)
        field_levels.append(int(len(uniq)))
        off += int(len(uniq))
    lab0 = int(off); vocab = int(off + 4)
    ntr, nte, nog = len(tr), len(te), len(og)
    nk = ntr + nte
    codes[:ntr, LPOS] = lab0 + y
    codes[ntr:nk, LPOS] = MASK
    codes[nk:, LPOS] = lab0 + y_og
    codes[:nk, SPOS] = lab0 + 2
    codes[nk:, SPOS] = lab0 + 3
    known = np.ones(len(codes), bool)
    known[ntr:nk] = False
    meta = {"n_train": ntr, "n_test": nte, "n_orig": nog, "nk": nk, "lab0": lab0, "vocab": vocab,
            "field_levels": field_levels, "token_offsets": "CLS=0, MASK=1, fields start 2, label lab0/lab0+1, source lab0+2/lab0+3",
            "nan_fill": -999, "factorize": "pd.factorize(sort=True) over train+test+orig5k"}
    if log is not None:
        log(f"[411] rows={len(codes)} train={ntr} test={nte} orig={nog} lab0={lab0} vocab={vocab}")
    return codes, known, lab0, vocab, nk, y, y_og, meta


def load_folds_411(y, folds_path=FOLDS_PATH):
    p = Path(folds_path)
    if p.is_file():
        f = np.load(str(p), allow_pickle=False).astype(np.int64).ravel()
        if f.shape != (len(y),) or sorted(np.unique(f).tolist()) != [0, 1, 2, 3, 4]:
            raise ValueError(f"[411] folds file invalid shape/values: {p}")
        return f
    from sklearn.model_selection import StratifiedKFold
    f = np.zeros(len(y), np.int64)
    for k, (_a, ib) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y), dtype=np.int8), y)):
        f[ib] = k
    return f


def load_a1_411(path=A1_TEST_PATH):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"[411] A1 test anchors missing: {p}")
    a = np.load(str(p), allow_pickle=False).astype(np.float64).ravel()
    return a


def parse_folds_411(s):
    vals = []
    for x in str(s).split(","):
        x = x.strip()
        if not x:
            continue
        v = int(x)
        if v < 0 or v > 4:
            raise ValueError(f"[411] fold out of range: {v}")
        if v not in vals:
            vals.append(v)
    if not vals:
        raise ValueError("[411] empty --folds")
    return vals


# ================================================================== parent stage
def train_parent_411(k, codes, known, lab0, vocab, y, folds, cfg, parent_path, log=None):
    log = log or (lambda *a: None)
    device = torch.device(cfg["device"])
    va = np.flatnonzero(folds == k)
    cd = codes.copy(); kn = known.copy()
    cd[va, LPOS] = MASK
    kn[va] = False
    X = torch.as_tensor(cd, device=device)
    KN = torch.as_tensor(kn, device=device)
    model = Enc(vocab, **_arch_kwargs(cfg)).to(device)
    fwd = _maybe_compile_411(model, bool(cfg.get("compile", False)), device, log=log)
    opt = _adamw_411(model.parameters(), cfg["p_lr"], cfg["p_wd"], betas=cfg["p_betas"], device=device)
    steps = max(1, int(cfg["p_epochs"]) * math.ceil(len(X) / float(cfg["p_batch"])))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(cfg["p_lr"]), total_steps=steps,
                                                pct_start=0.05, anneal_strategy="cos")
    model.train()
    history = []
    p_batch = int(cfg["p_batch"]); p_mask = float(cfg["p_mask"]); p_lmask = float(cfg["p_label_mask"])
    for ep in range(int(cfg["p_epochs"])):
        perm = torch.randperm(len(X), device=device)
        last_loss = None
        for s0 in range(0, len(perm), p_batch):
            idx = perm[s0:s0 + p_batch]
            ids, kb = X[idx], KN[idx]
            mask = torch.rand(ids.shape, device=device) < p_mask
            mask[:, LPOS] = torch.rand(len(ids), device=device) < p_lmask
            mask[:, LPOS] |= ~kb
            loss_mask = mask.clone()
            loss_mask[:, LPOS] &= kb
            inp = ids.masked_fill(mask, MASK)
            with _autocast_411(device, training=True):
                h = fwd(inp)
                loss = F.cross_entropy(model.mlm(h[loss_mask]).float(), ids[loss_mask])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            last_loss = float(loss.detach())
        history.append(last_loss)
        log(f"[411] parent fold {k}: epoch {ep + 1}/{int(cfg['p_epochs'])} masked-field CE {last_loss:.4f}")
    model.eval()
    zs_auc = None
    if len(va) > 0:
        out = []
        peb = int(cfg.get("parent_eval_batch", 8192))
        with torch.no_grad(), _autocast_411(device, training=False):
            for s0 in range(0, len(va), peb):
                vi = torch.as_tensor(va[s0:s0 + peb], device=device)
                h = fwd(X[vi])[:, LPOS]
                lg = model.mlm(h.float())[:, lab0:lab0 + 2].float()
                out.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
        zs = np.concatenate(out).astype(np.float64)
        zs_auc = auc(y[va], zs)
        log(f"[411] parent fold {k}: zero-shot val AUC {zs_auc:.6f} (posthoc only; no early stop)")
    os.makedirs(Path(parent_path).parent, exist_ok=True)
    atomic_torch_save(parent_path, _state_dict_cpu_411(model))
    return model, {"parent_history_last_batch_ce": history, "parent_zero_shot_val_auc": zs_auc,
                   "parent_path": str(parent_path), "parent_sha256": sha_file(parent_path)}


# ================================================================== stage-2 BCE continuation
def train_bce_411(k, xk_codes, y, folds, lab0, vocab, cfg, parent_path, bce_path, val_logit_path,
                  test_logit_path, report_path, log=None):
    log = log or (lambda *a: None)
    device = torch.device(cfg["device"])
    ntr = len(folds)
    tr = np.flatnonzero(folds != k); va = np.flatnonzero(folds == k)
    te = np.arange(ntr, len(xk_codes), dtype=np.int64)
    if len(tr) < 1 or len(va) < 1 or len(te) < 1:
        raise ValueError(f"[411] fold {k} empty split tr={len(tr)} va={len(va)} te={len(te)}")
    torch.manual_seed(int(cfg["bce_seed_base"]) + int(k))
    model = Enc(vocab, **_arch_kwargs(cfg)).to(device)
    sd = torch.load(str(parent_path), map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    fwd = _maybe_compile_411(model, bool(cfg.get("compile", False)), device, log=log)
    opt = _adamw_411(model.parameters(), cfg["bce_lr"], cfg["bce_wd"], betas=None, device=device)
    epochs = int(cfg["bce_epochs"]); b_batch = int(cfg["bce_batch"])
    total = max(1, epochs * math.ceil(len(tr) / float(b_batch)))
    bmask = float(cfg["bce_mask_p"]); eval_batch = int(cfg["eval_batch"])

    def z(ids, training):
        with _autocast_411(device, training=training):
            h = fwd(ids)[:, LPOS]
        w, b = model.mlm.weight, model.mlm.bias
        return h.float() @ (w[lab0 + 1] - w[lab0]).float() + (b[lab0 + 1] - b[lab0]).float()

    @torch.inference_mode()
    def predict_logits(rows):
        model.eval()
        out = []
        for s in range(0, len(rows), eval_batch):
            ri = torch.as_tensor(rows[s:s + eval_batch], device=device)
            out.append(z(xk[ri], False).float().cpu().numpy().astype(np.float64))
        return np.concatenate(out) if out else np.zeros(0, np.float64)

    xk = torch.as_tensor(np.asarray(xk_codes, np.int64), device=device).clone()
    xk[:, LPOS] = MASK
    yt = torch.as_tensor(np.asarray(y, np.float32), device=device)
    trt = torch.as_tensor(tr, device=device)
    val_logit_sum = np.zeros(len(va), np.float64); test_logit_sum = np.zeros(len(te), np.float64)
    val_prob_sum = np.zeros(len(va), np.float64); test_prob_sum = np.zeros(len(te), np.float64)
    eval_epochs = [ep for ep in range(epochs) if ep >= 2]
    n_eval_epochs = len(eval_epochs)
    if n_eval_epochs < 1:
        raise ValueError("[411] bce_epochs must be >= 3 to average epochs 3 and 4")
    epoch_losses = []
    step = 0
    for ep in range(epochs):
        model.train()
        order = trt[torch.randperm(len(trt), device=device)]
        last_loss = None
        for s in range(0, len(order), b_batch):
            idx = order[s:s + b_batch]
            ids = xk[idx]
            ids[:, :NF].masked_fill_(torch.rand(len(ids), NF, device=device) < bmask, MASK)
            loss = F.binary_cross_entropy_with_logits(z(ids, True), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            for g in opt.param_groups:
                g["lr"] = float(cfg["bce_lr"]) * max(0.0, 1.0 - step / float(total))
            last_loss = float(loss.detach())
        epoch_losses.append(last_loss)
        log(f"[411] fold {k}: epoch {ep + 1}/{epochs} BCE {last_loss:.4f} lr={opt.param_groups[0]['lr']:.3e}")
        if ep >= 2:
            vl = predict_logits(va); tl = predict_logits(te)
            val_logit_sum += vl; test_logit_sum += tl
            val_prob_sum += _sigmoid_np(vl); test_prob_sum += _sigmoid_np(tl)
    val_logit = (val_logit_sum / float(n_eval_epochs)).astype(np.float64)
    test_logit = (test_logit_sum / float(n_eval_epochs)).astype(np.float64)
    val_prob = (val_prob_sum / float(n_eval_epochs)).astype(np.float64)
    test_prob = (test_prob_sum / float(n_eval_epochs)).astype(np.float64)
    if not (np.isfinite(val_logit).all() and np.isfinite(test_logit).all()):
        raise ValueError(f"[411] fold {k} nonfinite logits")
    os.makedirs(Path(val_logit_path).parent, exist_ok=True)
    sh_v = atomic_npy(val_logit_path, val_logit, dtype=np.float64)
    sh_t = atomic_npy(test_logit_path, test_logit, dtype=np.float64)
    bce_ck = {"stage": "411_m23_bce_fold", "fold": int(k), "vocab": int(vocab), "lab0": int(lab0),
              "model": _state_dict_cpu_411(model), "eval_epochs": [int(e + 1) for e in eval_epochs]}
    sh_b = atomic_torch_save(bce_path, bce_ck)
    val_auc_logit = auc(y[va], val_logit); val_auc_prob = auc(y[va], val_prob)
    rj = {"task": "411 fold", "suite": "411_clean_deotte_m23_bce", "fold": int(k), "generated": now(),
          "script_sha256": sha_file(__file__), "vocab": int(vocab), "lab0": int(lab0),
          "parent_path": str(parent_path), "parent_sha256": sha_file(parent_path),
          "bce_ckpt": str(bce_path), "bce_ckpt_sha256": sh_b,
          "val_logit_path": str(val_logit_path), "val_logit_sha256": sh_v,
          "test_logit_path": str(test_logit_path), "test_logit_sha256": sh_t,
          "epochs": epochs, "eval_epochs": [int(e + 1) for e in eval_epochs],
          "masked_feature_prob": bmask, "batch": b_batch, "lr": float(cfg["bce_lr"]), "wd": float(cfg["bce_wd"]),
          "epoch_losses_last_batch": epoch_losses,
          "val_auc": val_auc_prob, "val_auc_avg_logit": val_auc_logit, "val_auc_avg_prob": val_auc_prob,
          "val_logit_mean": float(val_logit.mean()), "val_logit_std": float(val_logit.std()),
          "test_logit_mean": float(test_logit.mean()), "test_logit_std": float(test_logit.std()),
          "zero_outer_val_training_leakage": True, "zero_outer_val_early_stopping": True}
    atomic_json(report_path, rj)
    log(f"[411] fold {k}: val_auc_logit_avg={val_auc_logit:.6f} val_auc_prob_avg={val_auc_prob:.6f}")
    return {"fold": int(k), "val_logit": val_logit, "test_logit": test_logit,
            "val_prob": val_prob, "test_prob": test_prob, "val_auc_avg_logit": val_auc_logit,
            "val_auc_avg_prob": val_auc_prob, "model_sd": _state_dict_cpu_411(model),
            "report": rj, "parent_sha256": sha_file(parent_path), "bce_sha256": sh_b}


# ================================================================== fold orchestration / assembly
def _fold_done(out_dir, k):
    fd = Path(out_dir) / f"fold{k}"
    return (fd / "val_logit.npy").is_file() and (fd / "test_logit.npy").is_file()


def run_folds_411(codes, known, lab0, vocab, nk, y, folds, fold_ids, cfg, out_dir, log=None):
    log = log or (lambda *a: None)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    todo = [int(k) for k in fold_ids if not _fold_done(out, int(k))]
    if not todo:
        log(f"[411] no folds to run (fold_ids={fold_ids}); all complete or none")
        return
    device = torch.device(cfg["device"])
    parents = [k for k in todo if not (out / f"fold{k}" / f"parent_f{k}.pt").is_file()]
    if parents:
        torch.manual_seed(int(cfg.get("parent_seed", 0)))
        for k in parents:
            fd = out / f"fold{k}"; fd.mkdir(parents=True, exist_ok=True)
            log(f"[411] Stage1 parent fold {k} rows={len(codes)} epochs={cfg['p_epochs']} batch={cfg['p_batch']}")
            train_parent_411(k, codes, known, lab0, vocab, y, folds, cfg, fd / f"parent_f{k}.pt", log=log)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    for k in todo:
        fd = out / f"fold{k}"; fd.mkdir(parents=True, exist_ok=True)
        pp = fd / f"parent_f{k}.pt"
        if not pp.is_file():
            raise FileNotFoundError(f"[411] parent checkpoint missing after parent stage: {pp}")
        if k in [x for x in todo if x not in parents]:
            # validate existing parent is loadable
            _ = torch.load(str(pp), map_location="cpu", weights_only=True)
            log(f"[411] Stage1 parent fold {k} REUSED {pp}")
        xk_codes = np.asarray(codes[:int(nk)], np.int64)
        train_bce_411(k, xk_codes, y, folds, lab0, vocab, cfg, pp, fd / f"bce_f{k}.pt",
                      fd / "val_logit.npy", fd / "test_logit.npy", fd / "report.json", log=log)
        if device.type == "cuda":
            torch.cuda.empty_cache()


def assemble_411(out_dir, cfg, y, folds, n_test, a1_test, log=None):
    out = Path(out_dir); y = np.asarray(y, int).ravel(); folds = np.asarray(folds, np.int64).ravel()
    n_test = int(n_test)
    oof_raw = np.full(len(y), np.nan, np.float64)
    test_folds = np.full((5, n_test), np.nan, np.float64)
    fold_reports = []
    for k in range(5):
        fd = out / f"fold{k}"
        vp = fd / "val_logit.npy"; tp = fd / "test_logit.npy"
        if not vp.is_file() or not tp.is_file():
            raise FileNotFoundError(f"[411] missing fold{k} val/test logits under {fd}")
        va = np.load(str(vp), allow_pickle=False).astype(np.float64).ravel()
        te = np.load(str(tp), allow_pickle=False).astype(np.float64).ravel()
        val_idx = np.flatnonzero(folds == k)
        if va.shape != (len(val_idx),) or te.shape != (n_test,):
            raise ValueError(f"[411] fold{k} logit shapes {va.shape}/{te.shape} != {(len(val_idx),)}/{n_test}")
        if not (np.isfinite(va).all() and np.isfinite(te).all()):
            raise ValueError(f"[411] fold{k} nonfinite logits")
        oof_raw[val_idx] = va; test_folds[k] = te
        rp = fd / "report.json"
        if rp.is_file():
            fold_reports.append(json.loads(rp.read_text(encoding="utf-8")))
    if not np.isfinite(oof_raw).all() or not np.isfinite(test_folds).all():
        raise ValueError("[411] nonfinite assembled logits")
    test_mean = test_folds.mean(axis=0)
    test = global_z(test_mean)
    from scipy.stats import spearmanr
    sp_a1 = float(spearmanr(test, np.asarray(a1_test, np.float64).ravel()).statistic)
    if not np.isfinite(sp_a1) or sp_a1 < 0.25:
        raise ValueError(f"[411] Sp(test,A1) fail-fast: {sp_a1:.6f} < 0.25")
    oof = per_fold_z(oof_raw, folds)
    outputs = {"oof": oof, "oof_raw": oof_raw, "test_folds": test_folds, "test": test}
    files = {}
    for suf, arr in outputs.items():
        fn = f"{CANONICAL_BASE}_{suf}.npy"
        sh = atomic_npy(out / fn, arr, dtype=np.float64)
        files[fn] = {"sha256": sh, "bytes": int((out / fn).stat().st_size),
                     "shape": list(np.asarray(arr).shape), "dtype": str(np.asarray(arr).dtype)}
    fold_aucs = [auc(y[folds == k], oof_raw[folds == k]) for k in range(5)]
    report = {
        "suite": "411_clean_deotte_m23_bce", "generated": now(), "script_sha256": sha_file(__file__),
        "status": "complete", "canonical_folds": "SKF5-42", "base": CANONICAL_BASE,
        "n_train": int(len(y)), "n_test": int(n_test), "config": cfg,
        "defaults": {"dim": DIM, "layers": LAYERS, "heads": HEADS, "ffn": FFN, "dropout": DROPOUT,
                     "parent_epochs": P_EPOCHS, "parent_batch": P_BATCH, "parent_lr": P_LR,
                     "parent_betas": list(P_BETAS), "parent_wd": P_WD, "parent_mask": P_MASK,
                     "parent_label_mask": P_LABEL_MASK, "bce_epochs": BCE_EPOCHS, "bce_batch": BCE_BATCH,
                     "bce_lr": BCE_LR, "bce_mask_p": BCE_MASK_P, "bce_wd": BCE_WD, "eval_batch": EVAL_BATCH,
                     "nf": NF, "lpos": LPOS, "spos": SPOS, "cls": CLS, "mask": MASK, "label_tokens": 2,
                     "source_tokens": 2},
        "oof_auc": auc(y, oof), "raw_oof_auc": auc(y, oof_raw), "fold_aucs": fold_aucs,
        "stdR": float(np.std(test) / (np.std(oof) + 1e-30)), "sp_test_A1": sp_a1,
        "files": files, "fold_reports": fold_reports,
        "zero_outer_val_training_leakage": True, "zero_outer_val_early_stopping": True,
        "zero_tabpfn_or_submission": True,
    }
    atomic_json(out / "report_411.json", report)
    lines = ["# #411 Clean Exact S6E12 Port of Deotte m23_bce Masked-Field Transformer + BCE", "",
             f"- generated `{now()}`; script sha `{sha_file(__file__)}`",
             f"- architecture L{LAYERS} d{DIM} h{HEADS} FFN{FFN} dropout{DROPOUT}; parent {P_EPOCHS}ep/b{P_BATCH} lr{P_LR} betas{P_BETAS} wd{P_WD}; BCE {BCE_EPOCHS}ep/b{BCE_BATCH} lr{BCE_LR} wd{BCE_WD}",
             f"- OOF AUC **{report['oof_auc']:.7f}** | raw OOF AUC {report['raw_oof_auc']:.7f} | fold AUCs {[round(x, 6) for x in fold_aucs]} | Sp(test,A1) {sp_a1:.6f}", "",
             "- Parent: fold-k val labels masked/known=False, test labels masked/known=False; outer-train + orig5k known=True; unknown labels never scored.",
             "- Stage-2 BCE: outer-train Kaggle rows only; label input always MASK; source=Kaggle; average raw logits AND sigmoid probs of epochs 3 and 4; eval batch 4096.",
             "- Canonical outputs: oof (per-fold z), oof_raw (raw averaged logits), test_folds (5 x test aggregated logits), test=global_z(mean test_folds).", ""]
    atomic_text(out / "summary_411.md", "\n".join(lines) + "\n")
    manifest = {"task": "411 manifest", "script_sha256": sha_file(__file__), "n_files": 0, "files": {}}
    for p in sorted(out.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(out)
        if rel.as_posix() == "manifest_411.json" or rel.parts[0] == "logs":
            continue
        if p.name.endswith(".tmp") or ".tmp." in p.name:
            continue
        rec = {"bytes": int(p.stat().st_size), "sha256": sha_file(p)}
        if p.suffix == ".npy":
            a = np.load(p, mmap_mode="r", allow_pickle=False)
            rec["shape"] = list(a.shape); rec["dtype"] = str(a.dtype)
        manifest["files"][rel.as_posix()] = rec
    manifest["n_files"] = len(manifest["files"])
    atomic_json(out / "manifest_411.json", manifest)
    if log is not None:
        log(f"[411] ASSEMBLED base={CANONICAL_BASE} oof_auc={report['oof_auc']:.7f} sp_A1={sp_a1:.6f}")
    return report


# ================================================================== production
def run_production(args):
    t0 = time.time()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else OUT_DEFAULT
    out_dir.mkdir(parents=True, exist_ok=True)
    logp = out_dir / "logs" / "411.log"; logp.parent.mkdir(parents=True, exist_ok=True)
    def lg(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(logp, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    if args.assemble_only:
        if not Path(args.train_csv).is_file():
            raise FileNotFoundError(f"[411] train csv missing: {args.train_csv}")
        y = labels_411(pd.read_csv(args.train_csv, usecols=[TARGET])[TARGET])
        folds = load_folds_411(y, args.folds_path)
        a1 = load_a1_411(args.a1_test)
        if len(y) != N_TRAIN or len(a1) != N_TEST:
            raise ValueError(f"[411] assemble-only counts y={len(y)} a1={len(a1)}")
        cfg = default_cfg_411(device=str(args.device), compile=bool(args.compile))
        rep = assemble_411(out_dir, cfg, y, folds, n_test=N_TEST, a1_test=a1, log=lg)
        lg(f"[411] ASSEMBLE-ONLY DONE oof_auc={rep['oof_auc']:.7f}")
        return
    for p in (args.train_csv, args.test_csv, args.orig5k_csv, args.a1_test):
        if not Path(p).is_file():
            raise FileNotFoundError(f"[411] input missing: {p}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("[411] --device cuda requested but CUDA unavailable")
    device = torch.device("cuda" if args.device == "cuda" else "cpu")
    codes, known, lab0, vocab, nk, y, y_og, meta = build_codes_411(args.train_csv, args.test_csv, args.orig5k_csv, log=lg)
    n_test = nk - len(y); n_orig = len(codes) - nk
    if len(y) != N_TRAIN or n_test != N_TEST or n_orig != N_ORIG:
        raise ValueError(f"[411] row counts train={len(y)} test={n_test} orig={n_orig} expected {N_TRAIN}/{N_TEST}/{N_ORIG}")
    folds = load_folds_411(y, args.folds_path)
    a1 = load_a1_411(args.a1_test)
    if a1.shape != (N_TEST,):
        raise ValueError(f"[411] A1 test shape {a1.shape} != {(N_TEST,)}")
    fold_ids = parse_folds_411(args.folds)
    cfg = default_cfg_411(device=str(device), compile=bool(args.compile))
    lg(f"[411] START device={device} folds={fold_ids} vocab={vocab} lab0={lab0} params={sum(p.numel() for p in Enc(vocab, **_arch_kwargs(cfg)).parameters()):,d} "
       f"parent={cfg['p_epochs']}ep/b{cfg['p_batch']} bce={cfg['bce_epochs']}ep/b{cfg['bce_batch']}")
    run_folds_411(codes, known, lab0, vocab, nk, y, folds, fold_ids, cfg, out_dir, log=lg)
    if all(_fold_done(out_dir, k) for k in range(5)):
        rep = assemble_411(out_dir, cfg, y, folds, n_test=n_test, a1_test=a1, log=lg)
        lg(f"[411] COMPLETE elapsed={time.time() - t0:.1f}s oof_auc={rep['oof_auc']:.7f} sp_A1={rep['sp_test_A1']:.6f}")
    else:
        lg("[411] partial folds requested/available -> skipping canonical assembly")


# ================================================================== CPU-only selftest
def _synth_codes_411(n_tr, n_te, n_orig, n_values=2, planted=True, seed=411):
    rng = np.random.default_rng(int(seed))
    n_all = n_tr + n_te + n_orig
    y_all = rng.integers(0, 2, size=n_all).astype(np.int64)
    codes = np.zeros((n_all, NF + 2), np.int64)
    off = 2
    for j in range(NF):
        vals = rng.integers(0, int(n_values), size=n_all, dtype=np.int64)
        if planted and j == 0:
            flip = rng.random(n_all) < 0.08
            vals = np.where(flip, 1 - y_all, y_all)
        elif planted and j == 1:
            flip = rng.random(n_all) < 0.30
            vals = np.where(flip, 1 - y_all, y_all)
        codes[:, j] = vals + off
        off += int(n_values)
    lab0 = int(off); vocab = int(off + 4)
    nk = n_tr + n_te
    codes[:n_tr, LPOS] = lab0 + y_all[:n_tr]
    codes[n_tr:nk, LPOS] = MASK
    codes[nk:, LPOS] = lab0 + y_all[nk:]
    codes[:nk, SPOS] = lab0 + 2
    codes[nk:, SPOS] = lab0 + 3
    known = np.ones(n_all, bool); known[n_tr:nk] = False
    y = y_all[:n_tr].copy()
    from sklearn.model_selection import StratifiedKFold
    folds = np.zeros(n_tr, np.int64)
    for k, (_a, ib) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n_tr, dtype=np.int8), y)):
        folds[ib] = k
    return codes, known, lab0, vocab, nk, y, folds


def selftest():
    t0 = time.perf_counter(); checks = []
    def chk(name, ok, info=""):
        checks.append({"name": name, "passed": bool(ok), "info": str(info)})
        print(f"[411 selftest] {'PASS' if ok else 'FAIL'} {name} {info}", flush=True)
        if not ok:
            raise AssertionError(f"[411] selftest FAILED {name}: {info}")
    SELFTEST_DIR.mkdir(parents=True, exist_ok=True)
    work = SELFTEST_DIR / "work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    out_before = ({p.name: (int(p.stat().st_size), int(p.stat().st_mtime_ns)) for p in OUT_DEFAULT.iterdir() if p.is_file()}
                  if OUT_DEFAULT.is_dir() else {})
    torch.set_num_threads(min(4, int(os.cpu_count() or 1)))
    src = Path(__file__).read_text(encoding="utf-8"); tree = ast.parse(src); bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0].lower() in FORBIDDEN_IMPORTS:
                    bad.append(a.name)
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0].lower() in FORBIDDEN_IMPORTS:
            bad.append(node.module)
    assert not bad, bad
    assert (DIM, LAYERS, HEADS, FFN, DROPOUT) == (256, 6, 8, 1024, 0.1)
    assert (P_EPOCHS, P_BATCH, P_LR, P_MASK, P_LABEL_MASK, P_WD, P_BETAS) == (15, 1024, 5e-4, 0.25, 0.5, 0.01, (0.9, 0.95))
    assert (BCE_EPOCHS, BCE_BATCH, BCE_LR, BCE_MASK_P, BCE_WD, EVAL_BATCH) == (4, 512, 5e-5, 0.10, 0.01, 4096)
    assert (NF, LPOS, SPOS, CLS, MASK) == (27, 27, 28, 0, 1)
    chk("0_ast_clean_zero_tabpfn_network_submission_and_exact_defaults", True,
        {"forbidden_imports": [], "dim": DIM, "layers": LAYERS, "heads": HEADS, "ffn": FFN, "dropout": DROPOUT,
         "parent_epochs": P_EPOCHS, "parent_batch": P_BATCH, "parent_lr": P_LR, "parent_betas": list(P_BETAS),
         "bce_epochs": BCE_EPOCHS, "bce_batch": BCE_BATCH, "bce_lr": BCE_LR, "eval_batch": EVAL_BATCH})

    # check 1: fold-0 outer-val label flip exact 0.0 parent weights + val/test BCE predictions
    cfg1 = default_cfg_411(device="cpu", tiny=True, p_epochs=2, p_batch=64, bce_epochs=4, bce_batch=64)
    codes1, known1, lab01, vocab1, nk1, y1, folds1 = _synth_codes_411(120, 40, 30, n_values=2, planted=False, seed=4111)
    y1_flip = y1.copy(); y1_flip[folds1 == 0] = 1 - y1_flip[folds1 == 0]
    pA = work / "flipA" / "fold0" / "parent_f0.pt"; pB = work / "flipB" / "fold0" / "parent_f0.pt"
    pA.parent.mkdir(parents=True, exist_ok=True); pB.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    train_parent_411(0, codes1, known1, lab01, vocab1, y1, folds1, cfg1, pA, log=None)
    torch.manual_seed(0)
    train_parent_411(0, codes1, known1, lab01, vocab1, y1_flip, folds1, cfg1, pB, log=None)
    sdA = torch.load(str(pA), map_location="cpu", weights_only=True)
    sdB = torch.load(str(pB), map_location="cpu", weights_only=True)
    assert set(sdA.keys()) == set(sdB.keys())
    parent_diff = max(float((sdA[k].float() - sdB[k].float()).abs().max()) for k in sdA.keys())
    assert parent_diff == 0.0, parent_diff
    rA = train_bce_411(0, codes1[:nk1], y1, folds1, lab01, vocab1, cfg1, pA,
                       work / "flipA" / "fold0" / "bce_f0.pt", work / "flipA" / "fold0" / "val_logit.npy",
                       work / "flipA" / "fold0" / "test_logit.npy", work / "flipA" / "fold0" / "report.json", log=None)
    rB = train_bce_411(0, codes1[:nk1], y1_flip, folds1, lab01, vocab1, cfg1, pB,
                       work / "flipB" / "fold0" / "bce_f0.pt", work / "flipB" / "fold0" / "val_logit.npy",
                       work / "flipB" / "fold0" / "test_logit.npy", work / "flipB" / "fold0" / "report.json", log=None)
    val_diff = float(np.max(np.abs(rA["val_logit"] - rB["val_logit"])))
    test_diff = float(np.max(np.abs(rA["test_logit"] - rB["test_logit"])))
    bce_diff = max(float((rA["model_sd"][k].float() - rB["model_sd"][k].float()).abs().max()) for k in rA["model_sd"])
    assert val_diff == 0.0 and test_diff == 0.0 and bce_diff == 0.0, (val_diff, test_diff, bce_diff)
    chk("1_fold0_outer_val_label_flip_exact_0.0_parent_weights_and_val_test_bce_predictions", True,
        {"parent_weight_max_abs_diff": parent_diff, "val_logit_max_abs_diff": val_diff,
         "test_logit_max_abs_diff": test_diff, "bce_weight_max_abs_diff": bce_diff,
         "n_train": 120, "n_test": 40, "n_orig": 30, "parent_epochs": cfg1["p_epochs"]})

    # check 2: tiny 2L synthetic 5-fold planted signal recovery + canonical outputs/manifest
    n_tr2, n_te2, n_og2 = 300, 120, 60
    codes2, known2, lab02, vocab2, nk2, y2, folds2 = _synth_codes_411(n_tr2, n_te2, n_og2, n_values=2, planted=True, seed=4112)
    cfg2 = default_cfg_411(device="cpu", tiny=True, dim=32, layers=2, heads=4, ffn=64,
                           p_epochs=8, p_batch=64, p_lr=5e-3, bce_epochs=4, bce_batch=64, bce_lr=1e-3)
    out5 = work / "tiny5"
    run_folds_411(codes2, known2, lab02, vocab2, nk2, y2, folds2, [0, 1, 2, 3, 4], cfg2, out5, log=None)
    (out5 / "logs").mkdir(parents=True, exist_ok=True)
    (out5 / "logs" / "411.log").write_text("[411] selftest log\n", encoding="utf-8")
    # synthetic A1 anchor correlates with planted feature 0; enough to pass Sp>=0.25
    a1_synth = codes2[n_tr2:nk2, 0].astype(np.float64)
    rep = assemble_411(out5, cfg2, y2, folds2, n_test=n_te2, a1_test=a1_synth, log=None)
    assert rep["oof_auc"] > 0.75, rep["oof_auc"]
    assert rep["raw_oof_auc"] > 0.75, rep["raw_oof_auc"]
    for suf in ("oof", "oof_raw", "test_folds", "test"):
        p = out5 / f"{CANONICAL_BASE}_{suf}.npy"
        assert p.is_file(), p
        assert np.isfinite(np.load(str(p), allow_pickle=False)).all()
    assert (out5 / "report_411.json").is_file() and (out5 / "summary_411.md").is_file() and (out5 / "manifest_411.json").is_file()
    mj = json.loads((out5 / "manifest_411.json").read_text(encoding="utf-8"))
    rj = json.loads((out5 / "report_411.json").read_text(encoding="utf-8"))
    assert mj["script_sha256"] == sha_file(__file__) == rj["script_sha256"]
    assert not any(k.startswith("logs/") for k in mj["files"]) and "manifest_411.json" not in mj["files"]
    assert all(k in mj["files"] for k in (f"{CANONICAL_BASE}_{s}.npy" for s in ("oof", "oof_raw", "test_folds", "test")))
    for rel, rec in mj["files"].items():
        p = out5 / rel
        assert p.is_file() and sha_file(p) == rec["sha256"], (rel, rec["sha256"])
    for k in range(5):
        fd = out5 / f"fold{k}"
        for fn in (f"parent_f{k}.pt", f"bce_f{k}.pt", "val_logit.npy", "test_logit.npy", "report.json"):
            assert (fd / fn).is_file(), (k, fn)
    chk("2_tiny_2L_synthetic_5fold_planted_signal_OOF_AUC_gt_0.75_and_canonical_outputs_manifest_SHA256", True,
        {"oof_auc": round(rep["oof_auc"], 6), "raw_oof_auc": round(rep["raw_oof_auc"], 6),
         "fold_aucs": [round(x, 6) for x in rep["fold_aucs"]], "sp_test_A1": round(rep["sp_test_A1"], 6),
         "n_manifest_files": int(mj["n_files"]), "tiny_layers": cfg2["layers"], "tiny_dim": cfg2["dim"],
         "parent_epochs": cfg2["p_epochs"], "bce_epochs": cfg2["bce_epochs"]})

    shutil.rmtree(work, ignore_errors=True)
    out_after = ({p.name: (int(p.stat().st_size), int(p.stat().st_mtime_ns)) for p in OUT_DEFAULT.iterdir() if p.is_file()}
                 if OUT_DEFAULT.is_dir() else {})
    assert out_before == out_after
    report = {"task": "411 selftest", "checks": checks, "n_checks": len(checks),
              "n_pass": len(checks), "n_fail": 0, "selftest": "PASS", "script_sha256": sha_file(__file__),
              "elapsed_seconds": round(time.perf_counter() - t0, 3),
              "selftest_cfg_note": "CPU-only tiny 2L synthetic codes: check1 120/40/30 d16 p_epochs=2 bce_epochs=4; check2 planted-signal 300/120/60 d32 L2 h4 ffn64 p_epochs=8/b64/lr5e-3 bce_epochs=4/b64/lr1e-3; production defaults asserted exact L6 d256 h8 15ep/b1024 + 4ep/b512, eval batch 4096.",
              "results": {"parent_weight_max_abs_diff": parent_diff, "val_logit_max_abs_diff": val_diff,
                          "test_logit_max_abs_diff": test_diff, "bce_weight_max_abs_diff": bce_diff,
                          "oof_auc": rep["oof_auc"], "raw_oof_auc": rep["raw_oof_auc"],
                          "n_manifest_files": int(mj["n_files"])}}
    atomic_json(SELFTEST_JSON, report)
    print(f"[411 selftest] ALL {report['n_pass']}/{report['n_checks']} PASS elapsed={report['elapsed_seconds']}s report={SELFTEST_JSON}", flush=True)
    return report


# ================================================================== CLI
def build_parser():
    ap = argparse.ArgumentParser(description="#411 Clean exact S6E12 port of Deotte m23_bce masked-field transformer + BCE")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--compile", action="store_true", default=False)
    ap.add_argument("--train-csv", default=str(TRAIN_CSV))
    ap.add_argument("--test-csv", default=str(TEST_CSV))
    ap.add_argument("--orig5k-csv", default=str(ORIG5K_CSV))
    ap.add_argument("--folds-path", default=str(FOLDS_PATH))
    ap.add_argument("--a1-test", default=str(A1_TEST_PATH))
    return ap


def main():
    args = build_parser().parse_args()
    if args.selftest:
        selftest(); return
    run_production(args)


if __name__ == "__main__":
    main()
