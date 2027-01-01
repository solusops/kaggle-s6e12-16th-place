#!/usr/bin/env python3
"""#408 Clean Exact Deotte S6E10 Real-English Storyteller (zero shortcuts).

Exact port of research/deotte_repo/s6e10_airline_satisfaction/models/gpt2_target_first/train.py
and common/gpt_rows.py to S6E12 with REAL ENGLISH TEXT + FULL 50,257 GPT-2 BPE VOCAB (no synthetic tokens):
  - Raw train.csv + test.csv + orig5k exact strings; target prefixes "attrition is No," / "attrition is Yes,";
    Deotte fragment_tables(tok, frame, first_space=' ') for all 27 feature columns; check_tokenization() over
    200 random rows bit-for-bit vs tok.encode(full_english_text).
  - Stage-1: --stage1-mode transductive999k (default: 1 epoch over 999,556 unlabeled competition train+test rows
    FEATURE COLUMNS ONLY, zero target labels, random feature order per row per step, batch64, lr5e-5, wd0, bf16,
    grad clip1) or orig5k (60 epochs over external orig5k with target at random position among fields, batch32,
    lr5e-5, wd0); atomic stage1_{mode}.pt and --stage1-ckpt reuse.
  - Stage-2 exact Deotte Storyteller per fold: target-first full English text, 8 epochs, batch32, lr5e-5, wd0,
    linear decay without warmup, grad clip1, bf16 autocast, fused AdamW, EMA decay .9999 with warmup
    d=min(ema, (1+step)/(10+step)), EMA weights scored and saved; order-mode random (fresh per row per step) or
    fixed; atomic per-epoch fold{k}/checkpoints/latest.pt with model/ema/optimizer/scheduler/epoch/step/RNG/perm/pos
    for exact 0.0 resume; final fold{k}/checkpoints/final_ema.pt; optional --compile dynamic=True Linux CUDA.
  - Stage-3 exact Deotte K=30 Bayes scoring: deterministic orders seed2025; right padding + causal attention;
    mask only field tokens; fp16 transformer body (fp32 CPU) + fp32 lm_head + full vocab log_softmax; float64
    summed log p(fields|label) per row/order/class; row LLR=logsumexp_o(ll[:,:,1])-logsumexp_o(ll[:,:,0]);
    per-field LLR (N,27) averaged across orders; optional per-order ll save.
  - --folds list / single fold and --assemble-only; canonical outputs
    408_clean_exact_deotte_{size}_{stage1_mode}_{order_mode}_k{K}_{oof,oof_raw,test_folds,test,val_field_llr,test_field_llr}.npy
    + report_408.json + summary_408.md + manifest_408.json + Sp(test,A1)>=0.25 fail-fast.
CPU-only --selftest (<15s).
"""
from __future__ import annotations

import argparse
import ast
import copy
import gc
import hashlib
import json
import math
import os
import random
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
import torch.nn.functional as F
from scipy.special import expit, logsumexp
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

R = Path(os.environ.get("S6E12_ROOT") or Path(__file__).resolve().parents[3]).resolve()
D = R / "agy_memory" / "night_20261224"
TMP = R / "_tmp"
OUT_DEFAULT = D / "clean_exact_deotte_english_storyteller_408"
SELFTEST_DIR = TMP / "408_selftest"
SELFTEST_JSON = SELFTEST_DIR / "selftest.json"
TRAIN_CSV = R / "data_raw" / "train.csv"
TEST_CSV = R / "data_raw" / "test.csv"
ORIG5K_CSV = TMP / "vast_bundle_346" / "bundle_346" / "orig5k" / "employee_attrition_hr_2026.csv"
TOKENIZER_DIR = TMP / "vast_bundle_346" / "bundle_346" / "gpt2_local"
Y_PATH = TMP / "vast_bundle_346" / "bundle_346" / "y_train.npy"
FOLDS_PATH = R / "banks" / "darius_super" / "folds_skf5_seed42.npy"
A1_TEST_PATH = TMP / "vast_bundle_346" / "bundle_346" / "anchors" / "A1_Opt2_22u_test.npy"
N_TRAIN, N_TEST, N_ORIG = 699689, 299867, 5000
TARGET = "attrition"
PREFIX_TEXTS = ["attrition is No,", "attrition is Yes,"]
RAW27 = ["age", "job_level", "monthly_income", "stock_option_level", "salary_hike_pct",
         "years_at_company", "total_working_years", "years_since_promotion", "num_prior_companies",
         "commute_minutes", "overtime_hours_per_week", "business_travel_days_per_year", "training_hours",
         "manager_support_score", "burnout_score", "engagement_score", "work_life_balance_score",
         "performance_rating", "last_review_score", "perceived_ai_job_risk",
         "gender", "marital_status", "education_level", "department", "job_role", "work_mode", "uses_ai_tools_at_work"]
HF_NAME = {"small": "openai-community/gpt2", "medium": "openai-community/gpt2-medium",
           "large": "openai-community/gpt2-large", "neo": "EleutherAI/gpt-neo-125M"}
DEFAULT_CFG = {
    "size": "small", "stage1_mode": "transductive999k",
    "stage1_epochs": {"orig5k": 60, "transductive999k": 1},
    "stage1_batch": {"orig5k": 32, "transductive999k": 64},
    "stage1_lr": 5e-5, "stage1_wd": 0.0, "stage1_grad_clip": 1.0, "stage1_seed": 408,
    "epochs": 8, "batch": 32, "lr": 5e-5, "wd": 0.0, "ema_decay": 0.9999,
    "grad_clip": 1.0, "order_mode": "random", "fixed_order_seed": 2025,
    "k_orders": 30, "order_seed": 2025, "save_order_ll": False,
    "score_batch": 64, "score_precision_train": "bf16", "score_precision_eval": "fp16",
    "compile": False, "device": "cuda",
}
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


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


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
    if len(np.unique(y)) < 2:
        return 0.5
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


# ================================================================== exact real-English tokenization / fragments
def load_tokenizer_408(tokenizer_dir=None):
    from transformers import AutoTokenizer, GPT2TokenizerFast
    cands = []
    if tokenizer_dir:
        cands.append((str(tokenizer_dir), True))
    if TOKENIZER_DIR.is_dir():
        cands.append((str(TOKENIZER_DIR), True))
    cands.append(("gpt2", True))
    cands.append(("openai-community/gpt2", False))
    last = None
    for src, local in cands:
        for cls in (AutoTokenizer, GPT2TokenizerFast):
            try:
                tok = cls.from_pretrained(src, local_files_only=local)
                if int(tok.vocab_size) != 50257:
                    continue
                tok.pad_token = tok.eos_token
                return tok
            except Exception as e:
                last = e
    raise RuntimeError(f"[408] real GPT-2 tokenizer unavailable: {last}")


def target_prefixes_408(tok):
    return [tok.encode(PREFIX_TEXTS[0], add_special_tokens=False),
            tok.encode(PREFIX_TEXTS[1], add_special_tokens=False)]


def frame_stringify_408(df, cols):
    out = {}
    for c in cols:
        v = df[c]
        if v.dtype.kind == "f":
            out[c] = np.array(["None" if pd.isna(x) else str(float(x)) for x in v], dtype=object)
        else:
            out[c] = v.astype(str).to_numpy()
    return pd.DataFrame(out, columns=list(cols))


def load_frame_408(nrows=None, load_orig=True):
    tr_cols = list(pd.read_csv(TRAIN_CSV, nrows=2).columns)
    feats = [c for c in tr_cols if c not in ("id", TARGET)]
    tr = pd.read_csv(TRAIN_CSV, nrows=nrows)
    te = pd.read_csv(TEST_CSV, nrows=nrows)
    parts = [frame_stringify_408(tr[feats], feats), frame_stringify_408(te[feats], feats)]
    if load_orig and nrows is None:
        og = pd.read_csv(ORIG5K_CSV)
        parts.append(frame_stringify_408(og[feats], feats))
    frame = pd.concat(parts, ignore_index=True)
    return frame, len(tr), len(te)


def fragment_tables_408(tok, frame, first_space=" "):
    tabs = []; first0s = []
    for c in frame.columns:
        codes, uniq = pd.factorize(frame[c].to_numpy(), sort=False)
        uniq = list(uniq)
        first = tok([f"{first_space}{c} is {v}" for v in uniq], add_special_tokens=False)["input_ids"]
        later = tok([f", {c} is {v}" for v in uniq], add_special_tokens=False)["input_ids"]
        first0 = tok([f"{c} is {v}" for v in uniq], add_special_tokens=False)["input_ids"]
        tabs.append((codes.astype(np.int64), first, later))
        first0s.append(first0)
    return tabs, first0s


def build_408(tabs, r, order, pre):
    ids = list(pre)
    for pos, j in enumerate(order):
        codes, first, later = tabs[j]
        ids += (first if pos == 0 else later)[codes[r]]
    return ids


def build_with_spans_408(tabs, r, order, pre):
    ids = list(pre); spans = []
    for pos, j in enumerate(order):
        codes, first, later = tabs[j]
        frag = (first if pos == 0 else later)[codes[r]]
        st = len(ids); ids += frag; spans.append((int(j), st, len(ids)))
    return ids, spans


def check_tokenization_408(tok, frame, tabs, n=200):
    rng = np.random.default_rng(0)
    pre = target_prefixes_408(tok)
    cols = list(frame.columns)
    for r in rng.choice(len(frame), min(int(n), len(frame)), replace=False):
        order = rng.permutation(len(cols))
        lab = int(rng.integers(2))
        text = f"attrition is {'Yes' if lab else 'No'}, " + ", ".join(f"{cols[j]} is {frame.iat[r, j]}" for j in order)
        got = build_408(tabs, int(r), order, pre[lab])
        want = tok.encode(text, add_special_tokens=False)
        if got != want:
            raise AssertionError(f"[408] tokenization mismatch row={r}: {got[:12]} vs {want[:12]}")
    return True


def make_orders_408(k, n_fields=27, seed=2025):
    rng = np.random.default_rng(int(seed))
    return [rng.permutation(int(n_fields)) for _ in range(int(k))]


def pad_batch_408(seqs, eos, pad_mult=1):
    L = max(len(x) for x in seqs)
    if pad_mult > 1:
        L = ((L + pad_mult - 1) // pad_mult) * pad_mult
    ids = torch.full((len(seqs), L), int(eos), dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for d, x in enumerate(seqs):
        ids[d, :len(x)] = torch.tensor(x, dtype=torch.long)
        att[d, :len(x)] = 1
    return ids, att


class GELUTanh408(torch.nn.Module):
    def forward(self, x):
        return F.gelu(x, approximate="tanh")


def fast_gelu_408(model):
    saved = []
    for blk in model.transformer.h:
        mlp = getattr(blk, "mlp", None)
        if mlp is not None and hasattr(mlp, "act"):
            saved.append(mlp.act)
            mlp.act = GELUTanh408()
        else:
            saved.append(None)
    return saved


def restore_gelu_408(model, saved):
    for blk, act in zip(model.transformer.h, saved):
        if act is None:
            continue
        mlp = getattr(blk, "mlp", None)
        if mlp is not None and hasattr(mlp, "act"):
            mlp.act = act
    return model


# ================================================================== model / compile / RNG helpers
def _state_dict_cpu_408(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _reload_weights_408(fwd, model, sd):
    tgt = getattr(fwd, "_orig_mod", model)
    tgt.load_state_dict(sd, strict=True)


def _maybe_compile_408(model, enabled, device, log=None):
    if not enabled or not str(device).startswith("cuda") or not sys.platform.startswith("linux"):
        return model
    try:
        cm = torch.compile(model, dynamic=True)
        if log is not None:
            log("[408] torch.compile(dynamic=True) ENABLED (compile-once)")
        return cm
    except Exception as e:
        if log is not None:
            log(f"[408] torch.compile skipped: {e}")
        return model


def _seed_all_408(seed):
    random.seed(int(seed)); np.random.seed(int(seed)); torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _capture_rng_408():
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state().detach().cpu()}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        st["cuda"] = [s.detach().cpu() for s in torch.cuda.get_rng_state_all()]
    return st


def _restore_rng_408(st):
    if not st:
        return
    try: random.setstate(st["python"])
    except Exception: pass
    try: np.random.set_state(st["numpy"])
    except Exception: pass
    ts = st.get("torch")
    if ts is not None:
        ts = ts.detach().to("cpu", dtype=torch.uint8).contiguous() if torch.is_tensor(ts) else torch.tensor(ts, dtype=torch.uint8)
        torch.set_rng_state(ts)
    if torch.cuda.is_available() and "cuda" in st and st["cuda"]:
        cs = [c.detach().to("cpu", dtype=torch.uint8).contiguous() if torch.is_tensor(c) else torch.tensor(c, dtype=torch.uint8) for c in st["cuda"]]
        try: torch.cuda.set_rng_state_all(cs)
        except Exception: pass


def _autocast_408(device, precision, training=False):
    if str(device).startswith("cuda"):
        if training and precision == "bf16":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        if (not training) and precision == "fp16":
            return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def _set_tf32_408(enable):
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = bool(enable)
        torch.backends.cudnn.allow_tf32 = bool(enable)
        try: torch.set_float32_matmul_precision("high" if enable else "highest")
        except Exception: pass


def _make_adamw_408(params, cfg, device):
    kw = dict(lr=float(cfg["lr"]), weight_decay=float(cfg["wd"]))
    if str(device).startswith("cuda"):
        kw["fused"] = True
    try:
        return torch.optim.AdamW(params, **kw)
    except (TypeError, RuntimeError):
        kw.pop("fused", None)
        return torch.optim.AdamW(params, **kw)


# ================================================================== Stage-1 training (transductive999k / orig5k)
def _stage1_tabs_from_frame(tabs, first0s, r, order):
    ids = []
    for pos, j in enumerate(order):
        codes, first, later = tabs[j]
        frag = (first0s[j] if pos == 0 else later)[codes[r]]
        ids += frag
    return ids


def _stage1_orig5k_sequence_408(tabs, first0s, target_tokens0, target_tokens_later, r, y_val, order28):
    ids = []
    for pos, j in enumerate(order28):
        if j == 27:
            ids += target_tokens0[int(y_val)] if pos == 0 else target_tokens_later[int(y_val)]
        else:
            codes, first, later = tabs[j]
            ids += (first0s[j] if pos == 0 else later)[codes[r]]
    return ids


def train_stage1_408(model, fwd, tabs, first0s, rows, eos, cfg, out_path, stage1_mode,
                     labels_ignored=None, orig5k_y=None, target_tokens0=None, target_tokens_later=None,
                     log=None):
    """Feature-only transductive999k (labels_ignored never used) or orig5k GReaT-style target-at-random-position."""
    log = log or (lambda *a: None)
    device = cfg["device"]; epochs = int(cfg["stage1_epochs"][stage1_mode])
    bs = int(cfg["stage1_batch"][stage1_mode]); lr = float(cfg["stage1_lr"]); wd = float(cfg["stage1_wd"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, fused=(str(device).startswith("cuda")))
    n_rows = len(rows); steps_epoch = int(math.ceil(n_rows / float(bs))); total_steps = max(1, epochs * steps_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1.0 - s / total_steps))
    _seed_all_408(int(cfg["stage1_seed"]))
    rng = np.random.default_rng(np.random.SeedSequence([int(cfg["stage1_seed"]), 408, stage1_mode == "orig5k"]))
    step = 0
    ga = max(1, int(cfg.get("grad_accum", 1)))
    pad_m = 16 if str(device).startswith("cuda") else 1
    model.train(); _set_tf32_408(str(device).startswith("cuda"))
    if str(device).startswith("cuda"):
        fast_gelu_408(model)
    def _ce_sum_fn(x_ids, x_att, x_lab):
        h = model.transformer(input_ids=x_ids, attention_mask=x_att, use_cache=False).last_hidden_state
        h_s = h[:, :-1, :].reshape(-1, h.size(-1))
        y_s = x_lab[:, 1:].reshape(-1)
        return F.cross_entropy(F.linear(h_s, model.lm_head.weight), y_s, ignore_index=-100, reduction="sum")
    use_fast = str(device).startswith("cuda") and bool(cfg.get("compile", False)) and sys.platform.startswith("linux")
    s1_sum_fn = torch.compile(_ce_sum_fn, dynamic=True) if use_fast else _ce_sum_fn
    for ep in range(epochs):
        t_ep = time.time(); nf = len(tabs)
        perm = rng.permutation(n_rows)
        for st in range(0, n_rows, bs):
            idx = perm[st:st + bs]
            if len(idx) == 0:
                continue
            seqs = []
            if stage1_mode == "transductive999k":
                for i in idx:
                    order = rng.permutation(nf)
                    seqs.append(_stage1_tabs_from_frame(tabs, first0s, int(rows[i]), order) + [int(eos)])
            else:
                if orig5k_y is None or target_tokens0 is None:
                    raise ValueError("[408] orig5k stage1 requires external orig5k target values")
                for i in idx:
                    order28 = rng.permutation(28)
                    seqs.append(_stage1_orig5k_sequence_408(tabs, first0s, target_tokens0, target_tokens_later,
                                                             int(rows[i]), int(orig5k_y[int(i)]), order28) + [int(eos)])
            opt.zero_grad(set_to_none=True)
            total_tok = float(sum(max(0, len(s) - 1) for s in seqs))
            mb = max(1, (len(seqs) + ga - 1) // ga)
            loss_val = 0.0
            for m0 in range(0, len(seqs), mb):
                sub = seqs[m0:m0 + mb]
                ids, att = pad_batch_408(sub, eos, pad_mult=pad_m)
                ids = ids.to(device, non_blocking=True); att = att.to(device, non_blocking=True)
                labels = ids.masked_fill(att == 0, -100)
                with _autocast_408(device, "bf16", training=True):
                    loss_m = s1_sum_fn(ids, att, labels) / max(1.0, total_tok)
                loss_m.backward()
                loss_val += float(loss_m.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["stage1_grad_clip"]))
            opt.step(); sched.step(); step += 1
        log(f"[408] Stage1 {stage1_mode} ep{ep+1}/{epochs} step={step}/{total_steps} loss={loss_val:.4f} ({time.time()-t_ep:.1f}s)")
    ck = {"stage": "408_stage1", "size": cfg["size"], "mode": stage1_mode, "epochs": epochs, "step": step,
          "model": _state_dict_cpu_408(model), "config": model.config.to_dict(),
          "rng": _capture_rng_408(), "labels_ignored": False}
    atomic_torch_save(out_path, ck)
    return ck


# ================================================================== Stage-2 exact Deotte Storyteller finetune
def _stage2_cfg_sig_408(cfg, fold_k, tr_rows_sha):
    keys = ["size", "stage1_mode", "epochs", "batch", "lr", "wd", "ema_decay", "grad_clip",
            "order_mode", "fixed_order_seed"]
    d = {k: cfg.get(k) for k in keys}; d["fold"] = int(fold_k); d["tr_rows_sha"] = tr_rows_sha
    return sha_bytes(json.dumps(d, sort_keys=True, default=str).encode("utf-8"))


def _stage2_checkpoint_paths(out_dir, fold):
    ck_dir = Path(out_dir) / f"fold{fold}" / "checkpoints"; ck_dir.mkdir(parents=True, exist_ok=True)
    return ck_dir / "latest.pt", ck_dir / "final_ema.pt"


def finetune_stage2_408(fwd, model, tabs, pre, tr_rows, y_tr, eos, fold, cfg, out_dir,
                        stop_epoch=None, log=None):
    log = log or (lambda *a: None)
    device = cfg["device"]; epochs = int(cfg["epochs"]); bs = int(cfg["batch"])
    n_tr = len(tr_rows); n_steps = int(math.ceil(epochs * n_tr / float(bs)))
    ckpt_latest, ckpt_final = _stage2_checkpoint_paths(out_dir, fold)
    cfg_sig = _stage2_cfg_sig_408(cfg, fold, sha_bytes(np.ascontiguousarray(tr_rows, dtype=np.int64).tobytes()))
    # reset to stage1 weights happens in caller before this function (via _reload_weights_408)
    _seed_all_408(1000 + int(fold))
    opt = _make_adamw_408(model.parameters(), cfg, device)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1.0 - s / max(1, n_steps)))
    params = list(model.parameters())
    ema_decay = float(cfg["ema_decay"])
    ema = [p.detach().clone().float() for p in params] if ema_decay > 0.0 else None
    rng = np.random.default_rng(2000 + int(fold))
    nf = len(tabs)
    fixed_order = np.random.default_rng(int(cfg["fixed_order_seed"])).permutation(nf)
    perm = rng.permutation(n_tr); pos = 0
    step = 0; history = []; next_b = 0
    boundaries = [int(math.ceil((e + 1) * n_steps / float(epochs))) for e in range(epochs)]
    if ckpt_latest.is_file():
        try:
            ck = torch.load(str(ckpt_latest), map_location="cpu", weights_only=False)
        except Exception as e:
            log(f"[408] fold{fold} ckpt load failed ({type(e).__name__}); fresh")
            ck = None
        if ck is not None and ck.get("cfg_sig") == cfg_sig and int(ck.get("fold", -1)) == int(fold) \
                and ck.get("stage") == "408_stage2_latest":
            _reload_weights_408(fwd, model, ck["model"])
            opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            _restore_rng_408(ck.get("rng"))
            if ck.get("np_rng_state") is not None:
                rng.bit_generator.state = ck["np_rng_state"]
            perm = np.asarray(ck["perm"], np.int64); pos = int(ck["pos"])
            step = int(ck["step"]); history = list(ck.get("history", []))
            ema = [e.to(device) for e in ck["ema"]] if ck.get("ema") is not None else None
            next_b = int(ck.get("next_b", 0))
            log(f"[408] fold{fold} Stage2 RESUMED step {step}/{n_steps}")
        elif ck is not None:
            log(f"[408] fold{fold} ckpt cfg mismatch -> fresh")
    model.train(); _set_tf32_408(str(device).startswith("cuda"))
    saved_gelu = fast_gelu_408(model) if str(device).startswith("cuda") else None
    ga = max(1, int(cfg.get("grad_accum", 1)))
    def _ce_sum_fn(x_ids, x_att, x_lab):
        h = model.transformer(input_ids=x_ids, attention_mask=x_att, use_cache=False).last_hidden_state
        h_s = h[:, :-1, :].reshape(-1, h.size(-1))
        y_s = x_lab[:, 1:].reshape(-1)
        return F.cross_entropy(F.linear(h_s, model.lm_head.weight), y_s, ignore_index=-100, reduction="sum")
    use_fast_ce = str(device).startswith("cuda") and bool(cfg.get("compile", False)) and sys.platform.startswith("linux")
    step_sum_fn = torch.compile(_ce_sum_fn, dynamic=True) if use_fast_ce else _ce_sum_fn
    pad_m = 16 if str(device).startswith("cuda") else 1
    t0 = time.time(); t_win = t0; step_win = step
    while step < n_steps:
        step += 1
        if pos + bs > len(perm):
            perm = rng.permutation(n_tr); pos = 0
        idx = perm[pos:pos + bs]; pos += bs
        seqs = []
        for i in idx:
            if cfg["order_mode"] == "random":
                order = rng.permutation(nf)
            else:
                order = fixed_order
            seqs.append(build_408(tabs, int(tr_rows[i]), order, pre[int(y_tr[i])]) + [int(eos)])
        opt.zero_grad(set_to_none=True)
        total_tok = float(sum(max(0, len(s) - 1) for s in seqs))
        mb = max(1, (len(seqs) + ga - 1) // ga)
        loss_val = 0.0
        for m0 in range(0, len(seqs), mb):
            sub = seqs[m0:m0 + mb]
            ids, att = pad_batch_408(sub, eos, pad_mult=pad_m)
            ids = ids.to(device, non_blocking=True); att = att.to(device, non_blocking=True)
            labels = ids.masked_fill(att == 0, -100)
            with _autocast_408(device, cfg["score_precision_train"], training=True):
                loss_m = step_sum_fn(ids, att, labels) / max(1.0, total_tok)
            loss_m.backward()
            loss_val += float(loss_m.detach())
        torch.nn.utils.clip_grad_norm_(params, float(cfg["grad_clip"]))
        opt.step(); sched.step()
        if ema is not None:
            d = min(ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                torch._foreach_mul_(ema, d)
                torch._foreach_add_(ema, [p.detach().float() for p in params], alpha=1.0 - d)
        if step % 2000 == 0 and step < n_steps:
            dt_w = time.time() - t_win; ds_w = max(1, step - step_win)
            log(f"[408] fold{fold} step {step}/{n_steps} (ep {step*bs/n_tr:.2f}) loss={loss_val:.4f} {1000.0*dt_w/ds_w:.1f}ms/step")
            t_win = time.time(); step_win = step
        if next_b < len(boundaries) and step >= boundaries[next_b]:
            ep_num = next_b + 1
            history.append({"epoch": ep_num, "step": step, "n_steps": n_steps, "loss": float(loss_val),
                            "elapsed_s": round(time.time() - t0, 1)})
            log(f"[408] fold{fold} epoch {ep_num}/{epochs} step {step}/{n_steps} loss={loss_val:.4f} ({time.time()-t0:.1f}s)")
            ck_obj = {"stage": "408_stage2_latest", "fold": int(fold), "epoch": ep_num, "step": step,
                      "model": _state_dict_cpu_408(model),
                      "ema": [e.detach().cpu().clone() for e in ema] if ema is not None else None,
                      "opt": opt.state_dict(), "sched": sched.state_dict(),
                      "rng": _capture_rng_408(), "np_rng_state": copy.deepcopy(rng.bit_generator.state),
                      "perm": perm.copy(), "pos": int(pos), "history": history,
                      "cfg_sig": cfg_sig, "next_b": next_b + 1}
            atomic_torch_save(ckpt_latest, ck_obj)
            next_b += 1
            if stop_epoch is not None and ep_num >= int(stop_epoch):
                return {"stopped_early": True, "fold": int(fold), "epoch": ep_num, "step": step,
                        "checkpoint": str(ckpt_latest), "history": history}
    # final EMA copy into model for scoring + final_ema.pt
    if ema is not None:
        with torch.no_grad():
            for p, e in zip(params, ema):
                p.copy_(e)
    final_obj = {"stage": "408_final_ema", "fold": int(fold), "epoch": epochs, "step": step,
                 "model": _state_dict_cpu_408(model),
                 "ema": None,
                 "config": model.config.to_dict(), "cfg_sig": cfg_sig,
                 "ema_decay": ema_decay, "history": history, "size": cfg["size"],
                 "stage1_mode": cfg["stage1_mode"], "order_mode": cfg["order_mode"]}
    final_sha = atomic_torch_save(ckpt_final, final_obj)
    return {"stopped_early": False, "fold": int(fold), "epoch": epochs, "step": step,
            "history": history, "final_ema": str(ckpt_final), "final_ema_sha256": final_sha,
            "checkpoint": str(ckpt_latest)}


# ================================================================== Stage-3 exact Deotte K=30 Bayes scoring
@torch.inference_mode()
def score_ll_408(fwd, model, tabs, pre, rows, orders, eos, cfg, device=None):
    """Exact Deotte scoring: fp16 body + fp32 lm_head + full-vocab log_softmax; returns ll float64 [n,K,2],
    field_llr float32 [n,27] averaged over orders."""
    device = device or cfg["device"]
    rows = np.asarray(rows, np.int64).ravel(); K = len(orders)
    n = len(rows); W = model.lm_head.weight
    ll = np.zeros((n, K, 2), dtype=np.float64)
    field_diff_sum = np.zeros((n, 27), dtype=np.float64)
    batch = int(cfg.get("score_batch", 64))
    prec = str(cfg.get("score_precision_eval", "fp16"))
    # Length-sorted batching + keep_d-only token-bounded fp32 lm_head + vectorized scatter_add_
    row_lens = np.zeros(n, dtype=np.int32)
    for codes, first_t, later_t in tabs:
        lens_tab = np.array([len(x) for x in later_t], dtype=np.int32)
        row_lens += lens_tab[codes[rows]]
    sort_perm = np.argsort(row_lens, kind="mergesort")
    sorted_rows = rows[sort_perm]
    w32 = W.float()
    tok_chunk = 8192
    for oi, order in enumerate(orders):
        order = np.asarray(order, np.int64)
        for s0 in range(0, n, batch):
            rr = sorted_rows[s0:s0 + batch]
            orig_idx = sort_perm[s0:s0 + batch]
            seqs = []; spans_list = []
            for lab in (0, 1):
                for r in rr:
                    ids_r, spans = build_with_spans_408(tabs, int(r), order, pre[lab])
                    seqs.append(ids_r); spans_list.append(spans)
            npre = [len(pre[lab]) for lab in (0, 1) for _ in rr]
            ids_np, att_np = pad_batch_408(seqs, eos)
            D = ids_np.shape[0]; T = ids_np.shape[1]
            keep = torch.zeros(D, T - 1, dtype=torch.bool)
            field_pos = torch.full((D, T - 1), 27, dtype=torch.long)
            for d, (x, spans) in enumerate(zip(seqs, spans_list)):
                keep[d, npre[d] - 1:len(x) - 1] = True
                for j, st, en in spans:
                    field_pos[d, st - 1:en - 1] = int(j)
            ids = ids_np.to(device, non_blocking=True); att = att_np.to(device, non_blocking=True)
            keep_d = keep.to(device, non_blocking=True); field_pos_d = field_pos.to(device, non_blocking=True)
            with _autocast_408(device, prec, training=False):
                h = model.transformer(input_ids=ids, attention_mask=att, use_cache=False, return_dict=True).last_hidden_state
            h_keep = h[:, :-1][keep_d]
            tgt_keep = ids[:, 1:][keep_d]
            n_keep = int(h_keep.shape[0])
            lp_keep = torch.empty((n_keep,), dtype=torch.float32, device=device)
            for t0 in range(0, n_keep, tok_chunk):
                t1 = min(n_keep, t0 + tok_chunk)
                lg_c = F.linear(h_keep[t0:t1].float(), w32)
                lp_keep[t0:t1] = -F.cross_entropy(lg_c, tgt_keep[t0:t1], reduction="none")
                del lg_c
            lp = torch.zeros((D, T - 1), dtype=torch.float64, device=device)
            lp[keep_d] = lp_keep.double()
            del h, h_keep, tgt_keep, lp_keep
            tot = lp.sum(1).cpu().numpy()
            fsum = torch.zeros((D, 28), dtype=torch.float64, device=device)
            fsum.scatter_add_(1, field_pos_d, lp)
            fsum_np = fsum[:, :27].cpu().numpy()
            del fsum, lp, keep_d, field_pos_d, ids, att
            m = len(rr)
            ll[orig_idx, oi, 0], ll[orig_idx, oi, 1] = tot[:m], tot[m:]
            field_diff_sum[orig_idx] += (fsum_np[m:2 * m, :] - fsum_np[:m, :])
    del w32
    field_llr = (field_diff_sum / float(max(K, 1))).astype(np.float32)
    return ll, field_llr


def llr_from_ll_408(ll):
    return logsumexp(ll[:, :, 1], axis=1) - logsumexp(ll[:, :, 0], axis=1)


# ================================================================== model loading / canonical names
def load_pretrained_408(size, device, log=None):
    from transformers import AutoModelForCausalLM, AutoConfig
    name = HF_NAME[size]
    try:
        model = AutoModelForCausalLM.from_pretrained(name, local_files_only=True)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(name)
    model.config.use_cache = False
    model.tie_weights()
    return model.to(device)


def canonical_base_408(cfg):
    return f"408_clean_exact_deotte_{cfg['size']}_{cfg['stage1_mode']}_{cfg['order_mode']}_k{cfg['k_orders']}"


def assemble_408(out_dir, cfg, y, folds, n_test, a1_test, log=None):
    out_dir = Path(out_dir); base = canonical_base_408(cfg)
    oof_raw = np.full(len(y), np.nan, np.float64)
    test_folds = np.full((5, int(n_test)), np.nan, np.float64)
    val_field = np.full((len(y), 27), np.nan, np.float32)
    test_field_folds = np.full((5, int(n_test), 27), np.nan, np.float32)
    fold_reports = []
    for k in range(5):
        ad = out_dir / f"fold{k}" / "arrays"
        need = ["val_row_llr.npy", "test_row_llr.npy", "val_field_llr.npy", "test_field_llr.npy"]
        if not all((ad / fn).is_file() for fn in need):
            raise FileNotFoundError(f"[408] missing fold{k} arrays for assembly: {ad}")
        va = np.load(ad / "val_row_llr.npy", allow_pickle=False).astype(np.float64).reshape(-1)
        te = np.load(ad / "test_row_llr.npy", allow_pickle=False).astype(np.float64).reshape(-1)
        vf = np.load(ad / "val_field_llr.npy", allow_pickle=False).astype(np.float32)
        tf = np.load(ad / "test_field_llr.npy", allow_pickle=False).astype(np.float32)
        val_idx = np.flatnonzero(folds == k)
        if va.shape != (len(val_idx),) or te.shape != (int(n_test),) or vf.shape != (len(val_idx), 27) or tf.shape != (int(n_test), 27):
            raise ValueError(f"[408] fold{k} array shapes mismatch")
        if not all(np.isfinite(a).all() for a in (va, te, vf, tf)):
            raise ValueError(f"[408] fold{k} nonfinite arrays")
        oof_raw[val_idx] = va; test_folds[k] = te; val_field[val_idx] = vf; test_field_folds[k] = tf
        rp = out_dir / f"fold{k}" / "report.json"
        if rp.is_file():
            fold_reports.append(json.loads(rp.read_text(encoding="utf-8")))
    if not (np.isfinite(oof_raw).all() and np.isfinite(test_folds).all() and np.isfinite(val_field).all()):
        raise RuntimeError("[408] nonfinite assembled arrays")
    test_field = test_field_folds.mean(axis=0).astype(np.float32)
    test_mean = test_folds.mean(axis=0)
    sp_a1 = float(spearmanr(test_mean, np.asarray(a1_test, np.float64).ravel()).statistic)
    if not np.isfinite(sp_a1) or sp_a1 < 0.25:
        raise ValueError(f"[408] Sp(test,A1) fail-fast: {sp_a1:.6f} < 0.25")
    oof = per_fold_z(oof_raw, folds); test = global_z(test_mean)
    outputs = {"oof": oof, "oof_raw": oof_raw, "test_folds": test_folds, "test": test,
               "val_field_llr": val_field, "test_field_llr": test_field}
    files = {}
    for suf, arr in outputs.items():
        fn = f"{base}_{suf}.npy"; dt = np.float32 if "field" in suf else np.float64
        sh = atomic_npy(out_dir / fn, arr, dtype=dt)
        files[fn] = {"sha256": sh, "shape": list(np.asarray(arr).shape), "dtype": str(np.asarray(arr).dtype),
                     "bytes": int((out_dir / fn).stat().st_size)}
    fold_aucs = [auc(y[folds == k], oof_raw[folds == k]) for k in range(5)]
    report = {"suite": "408_clean_exact_deotte_s6e10_english_storyteller",
              "generated": now(), "script_sha256": sha_file(__file__), "status": "complete",
              "canonical_folds": "SKF5-42", "base": base, "n_train": int(len(y)), "n_test": int(n_test),
              "config": cfg, "oof_auc": auc(y, oof), "raw_oof_auc": auc(y, oof_raw),
              "fold_aucs": fold_aucs, "stdR": float(np.std(test) / (np.std(oof) + 1e-30)),
              "sp_test_A1": sp_a1, "files": files, "fold_reports": fold_reports,
              "full_vocab_size": 50257, "real_english_text": True, "zero_synthetic_tokens": True,
              "target_prefixes": PREFIX_TEXTS, "stage1_mode": cfg["stage1_mode"],
              "order_mode": cfg["order_mode"], "k_orders": int(cfg["k_orders"]),
              "zero_outer_val_early_stopping": True, "zero_outer_val_training_leakage": True,
              "zero_tabpfn_or_submission": True}
    atomic_json(out_dir / "report_408.json", report)
    lines = ["# #408 Clean Exact Deotte S6E10 Real-English Storyteller", "",
             f"- generated `{now()}`; script sha `{sha_file(__file__)}`",
             f"- size={cfg['size']} stage1_mode={cfg['stage1_mode']} order_mode={cfg['order_mode']} k={cfg['k_orders']} "
             f"epochs={cfg['epochs']} batch={cfg['batch']} lr={cfg['lr']} wd={cfg['wd']} ema={cfg['ema_decay']}",
             f"- OOF AUC **{report['oof_auc']:.7f}** | raw OOF AUC {report['raw_oof_auc']:.7f} | fold AUCs {[round(x,6) for x in fold_aucs]} | Sp(test,A1) {sp_a1:.6f}", ""]
    atomic_text(out_dir / "summary_408.md", "\n".join(lines) + "\n")
    manifest = {"task": "408 manifest", "script_sha256": sha_file(__file__), "n_files": 0, "files": {}}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "manifest_408.json" and not p.name.endswith(".tmp") and ".tmp." not in p.name:
            rel = p.relative_to(out_dir).as_posix()
            if rel.startswith("logs/"):
                continue
            rec = {"bytes": int(p.stat().st_size), "sha256": sha_file(p)}
            if p.suffix == ".npy":
                a = np.load(p, mmap_mode="r", allow_pickle=False)
                rec["shape"] = list(a.shape); rec["dtype"] = str(a.dtype)
            manifest["files"][rel] = rec
    manifest["n_files"] = len(manifest["files"])
    atomic_json(out_dir / "manifest_408.json", manifest)
    if log is not None:
        log(f"[408] ASSEMBLED base={base} oof_auc={report['oof_auc']:.7f} sp_A1={sp_a1:.6f}")
    return report


def run_fold_408(fwd, model, stage1_sd, tabs, pre, y, folds, fold, cfg, out_dir, log=None):
    log = log or (lambda *a: None)
    out = Path(out_dir); ad = out / f"fold{fold}" / "arrays"; ad.mkdir(parents=True, exist_ok=True)
    tr_rows = np.flatnonzero(folds != fold); va_rows = np.flatnonzero(folds == fold)
    te_rows = np.arange(N_TRAIN, N_TRAIN + N_TEST)
    need = ["val_row_llr.npy", "test_row_llr.npy", "val_field_llr.npy", "test_field_llr.npy"]
    rep_p = out / f"fold{fold}" / "report.json"
    if all((ad / fn).is_file() for fn in need) and rep_p.is_file() and not bool(cfg.get("force", False)):
        try:
            rj = json.loads(rep_p.read_text(encoding="utf-8"))
            if rj.get("cfg_sig") == _stage2_cfg_sig_408(cfg, fold, sha_bytes(np.ascontiguousarray(tr_rows, np.int64).tobytes())):
                log(f"[408] fold{fold} REUSED complete arrays/report")
                return rj
        except Exception:
            pass
    _reload_weights_408(fwd, model, stage1_sd)
    res = finetune_stage2_408(fwd, model, tabs, pre, tr_rows, y[tr_rows], int(tok_eos_global), fold, cfg, out,
                              log=log)
    if res.get("stopped_early"):
        return res
    orders = make_orders_408(int(cfg["k_orders"]), 27, int(cfg.get("order_seed", 2025)))
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _set_tf32_408(str(cfg["device"]).startswith("cuda"))
    model.eval()
    # exact target-first English tokens + K=30 deterministic orders
    t0 = time.time()
    saved_acts = fast_gelu_408(model)
    ll_val, f_val = score_ll_408(fwd, model, tabs, pre, va_rows, orders, int(tok_eos_global), cfg)
    ll_test, f_test = score_ll_408(fwd, model, tabs, pre, te_rows, orders, int(tok_eos_global), cfg)
    restore_gelu_408(model, saved_acts)
    llr_val = llr_from_ll_408(ll_val); llr_test = llr_from_ll_408(ll_test)
    if not all(np.isfinite(a).all() for a in (llr_val, llr_test, f_val, f_test)):
        raise RuntimeError(f"[408] fold{fold} nonfinite scores")
    shas = {}
    for fn, arr, dt in (("val_row_llr.npy", llr_val, np.float64), ("test_row_llr.npy", llr_test, np.float64),
                        ("val_field_llr.npy", f_val, np.float32), ("test_field_llr.npy", f_test, np.float32)):
        shas[fn] = atomic_npy(ad / fn, arr, dtype=dt)
    if bool(cfg.get("save_order_ll", False)):
        shas["val_order_ll.npy"] = atomic_npy(ad / "val_order_ll.npy", ll_val.astype(np.float32), dtype=np.float32)
        shas["test_order_ll.npy"] = atomic_npy(ad / "test_order_ll.npy", ll_test.astype(np.float32), dtype=np.float32)
    rj = {"task": "408 fold", "suite": "408_clean_exact_deotte_s6e10_english_storyteller",
          "fold": int(fold), "generated": now(), "script_sha256": sha_file(__file__),
          "cfg_sig": _stage2_cfg_sig_408(cfg, fold, sha_bytes(np.ascontiguousarray(tr_rows, np.int64).tobytes())),
          "size": cfg["size"], "stage1_mode": cfg["stage1_mode"], "order_mode": cfg["order_mode"],
          "k_orders": int(len(orders)), "epochs": int(cfg["epochs"]), "batch": int(cfg["batch"]),
          "lr": float(cfg["lr"]), "wd": float(cfg["wd"]), "ema_decay": float(cfg["ema_decay"]),
          "steps": int(res["step"]), "history": res["history"],
          "final_ema": res["final_ema"], "final_ema_sha256": res["final_ema_sha256"],
          "arrays": shas, "val_auc_posthoc": auc(y[va_rows], llr_val),
          "score_sec": round(time.time() - t0, 1),
          "zero_outer_val_training_leakage": True, "zero_outer_val_early_stopping": True}
    atomic_json(rep_p, rj)
    log(f"[408] fold{fold} DONE step={res['step']} val_auc={rj['val_auc_posthoc']:.6f} score={rj['score_sec']}s")
    return rj


tok_eos_global = 50256


def set_eos_408(eos):
    global tok_eos_global
    tok_eos_global = int(eos)


# ================================================================== selftest (CPU-only)
def _tiny_tabs_408(n_rows, n_fields=27, n_values=3, vocab=128, seed=408):
    rng = np.random.default_rng(int(seed))
    tabs = []; first0s = []
    for j in range(n_fields):
        codes = rng.integers(0, n_values, size=n_rows).astype(np.int64)
        first = [[10 + j] for _ in range(n_values)]
        later = [[40 + j] for _ in range(n_values)]
        first0 = [[70 + j] for _ in range(n_values)]
        tabs.append((codes, first, later)); first0s.append(first0)
    return tabs, first0s


def _tiny_model_408(vocab=128, dropout=0.1):
    from transformers import GPT2Config, GPT2LMHeadModel
    cfg = GPT2Config(vocab_size=vocab, n_positions=256, n_embd=32, n_layer=2, n_head=4, n_inner=64,
                     activation_function="gelu_new", resid_pdrop=dropout, embd_pdrop=dropout,
                     attn_pdrop=dropout, layer_norm_epsilon=1e-5, tie_word_embeddings=True, use_cache=False)
    model = GPT2LMHeadModel(cfg)
    model.tie_weights(); model.config.use_cache = False
    return model


def _tiny_cfg_408(device="cpu"):
    cfg = copy.deepcopy(DEFAULT_CFG)
    cfg.update({"device": device, "size": "small", "stage1_mode": "transductive999k", "epochs": 2, "batch": 32,
                "lr": 5e-5, "wd": 0.0, "ema_decay": 0.9999, "order_mode": "random", "k_orders": 2,
                "score_batch": 32, "score_precision_train": "fp32", "score_precision_eval": "fp32",
                "stage1_epochs": {"orig5k": 1, "transductive999k": 1},
                "stage1_batch": {"orig5k": 32, "transductive999k": 32}})
    return cfg


def selftest():
    t0 = time.perf_counter(); checks = []
    def chk(name, ok, info=""):
        checks.append({"name": name, "passed": bool(ok), "info": str(info)})
        print(f"[408 selftest] {'PASS' if ok else 'FAIL'} {name} {info}", flush=True)
        if not ok:
            raise AssertionError(f"[408] selftest FAILED {name}: {info}")
    SELFTEST_DIR.mkdir(parents=True, exist_ok=True)
    work = SELFTEST_DIR / "work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    out_before = {p.name: (int(p.stat().st_size), int(p.stat().st_mtime_ns)) for p in OUT_DEFAULT.iterdir() if p.is_file()} if OUT_DEFAULT.is_dir() else {}
    torch.set_num_threads(min(4, int(os.cpu_count() or 1)))
    # 0 AST clean + exact Deotte defaults
    src = Path(__file__).read_text(encoding="utf-8"); tree = ast.parse(src); bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0].lower() in FORBIDDEN_IMPORTS:
                    bad.append(a.name)
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0].lower() in FORBIDDEN_IMPORTS:
            bad.append(node.module)
    assert not bad, bad
    assert int(DEFAULT_CFG["epochs"]) == 8 and int(DEFAULT_CFG["batch"]) == 32
    assert abs(DEFAULT_CFG["lr"] - 5e-5) < 1e-12 and DEFAULT_CFG["wd"] == 0.0
    assert abs(DEFAULT_CFG["ema_decay"] - 0.9999) < 1e-12 and int(DEFAULT_CFG["k_orders"]) == 30
    assert DEFAULT_CFG["stage1_epochs"] == {"orig5k": 60, "transductive999k": 1}
    assert DEFAULT_CFG["stage1_batch"] == {"orig5k": 32, "transductive999k": 64}
    assert HF_NAME == {"small": "openai-community/gpt2", "medium": "openai-community/gpt2-medium",
                       "large": "openai-community/gpt2-large", "neo": "EleutherAI/gpt-neo-125M"}
    # verify non-GPT2 architecture hook: GPT-Neo uses transformer.h + lm_head, blocks expose mlp.act;
    # fast_gelu/restore also safely skip blocks without mlp.act.
    from transformers import GPTNeoConfig, GPTNeoForCausalLM
    neo_cfg = GPTNeoConfig(vocab_size=128, max_position_embeddings=64, hidden_size=32, num_layers=2,
                           num_heads=4, attention_types=[[["global", "local"], 1]], intermediate_size=64,
                           window_size=16, resid_dropout=0.0, embed_dropout=0.0, attention_dropout=0.0,
                           activation_function="gelu_new")
    neo = GPTNeoForCausalLM(neo_cfg); neo.config.use_cache = False
    assert hasattr(neo, "transformer") and hasattr(neo.transformer, "h") and hasattr(neo, "lm_head")
    neo_saved = fast_gelu_408(neo)
    assert all(isinstance(blk.mlp.act, GELUTanh408) for blk in neo.transformer.h)
    restore_gelu_408(neo, neo_saved)
    assert all(not isinstance(blk.mlp.act, GELUTanh408) for blk in neo.transformer.h)
    neo_h = neo.transformer(input_ids=torch.tensor([[1, 2, 3]]), attention_mask=torch.ones(1, 3, dtype=torch.long),
                            use_cache=False, return_dict=True).last_hidden_state
    assert tuple(neo_h.shape) == (1, 3, 32) and int(neo.lm_head.weight.shape[0]) == 128
    class _NoMlpBlock: pass
    class _NoMlpModel:
        transformer = type("_T", (), {"h": [_NoMlpBlock()]})()
    assert fast_gelu_408(_NoMlpModel()) == [None]
    chk("0_ast_clean_zero_tabpfn_network_submission_and_exact_deotte_defaults", True,
        {"ast_forbidden_imports": [], "epochs": 8, "batch": 32, "lr": 5e-5, "wd": 0.0, "ema_decay": 0.9999,
         "k_orders": 30, "full_vocab": 50257, "stage1_defaults": "orig5k 60ep/b32, transductive999k 1ep/b64",
         "sizes": HF_NAME, "neo_transformer_h_lm_head_fast_gelu_skip": True})
    # 1 real-CSV 200-row check_tokenization BIT-EXACT vs real local GPT-2 tokenizer
    tok = load_tokenizer_408(str(TOKENIZER_DIR) if TOKENIZER_DIR.is_dir() else None)
    frame200, _, _ = load_frame_408(nrows=200, load_orig=False)
    # nrows reads 200 train + 200 test rows; keep exactly first 200 train rows for check_tokenization
    frame200 = frame200.iloc[:200].reset_index(drop=True)
    tabs_real, _first0_real = fragment_tables_408(tok, frame200, first_space=" ")
    pre_real = target_prefixes_408(tok)
    assert tok.vocab_size == 50257 and tok.eos_token_id == 50256
    assert check_tokenization_408(tok, frame200, tabs_real, n=200)
    chk("1_real_csv_200row_check_tokenization_bit_exact_vs_real_gpt2_tokenizer", True,
        {"tokenizer_vocab": int(tok.vocab_size), "eos": int(tok.eos_token_id), "rows_checked": 200,
         "prefix_ids": [len(x) for x in pre_real], "bit_exact": True})
    # tiny model/tabs for checks 2..4
    n_tr, n_te = 120, 40
    total_rows = n_tr + n_te
    tabs_tiny, first0_tiny = _tiny_tabs_408(total_rows, n_fields=27, n_values=3, vocab=128, seed=408)
    pre_tiny = [[1], [2]]; eos_tiny = 127; set_eos_408(eos_tiny)
    rng = np.random.default_rng(408)
    y = rng.integers(0, 2, size=n_tr).astype(np.int64)
    folds = np.zeros(n_tr, np.int64)
    for k, (_a, ib) in enumerate(__import__("sklearn.model_selection").model_selection.StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n_tr, dtype=np.int8), y)):
        folds[ib] = k
    cfg = _tiny_cfg_408("cpu")
    # 2 fold0 outer-val label flip exact 0.0 row+field LLR
    base_model = _tiny_model_408(vocab=128, dropout=0.1)
    stage1_sd = _state_dict_cpu_408(base_model)
    fwd = base_model
    cfg1 = copy.deepcopy(cfg); cfg1["epochs"] = 1
    outA = work / "flip_base"; outB = work / "flip_val"
    # inject global N_TRAIN for tiny: use run_fold wrapper custom to tiny n_tr/n_te
    def tiny_run_fold(fold, y_use, out_dir, cfg_use, stop_epoch=None, tag=""):
        device = torch.device("cpu")
        _reload_weights_408(fwd, base_model, stage1_sd)
        tr_rows = np.flatnonzero(folds != fold); va_rows = np.flatnonzero(folds == fold)
        te_rows = np.arange(n_tr, total_rows)
        res = finetune_stage2_408(fwd, base_model, tabs_tiny, pre_tiny, tr_rows, y_use[tr_rows], eos_tiny,
                                  fold, cfg_use, out_dir, stop_epoch=stop_epoch, log=None)
        if res.get("stopped_early"):
            return res
        orders = make_orders_408(int(cfg_use["k_orders"]), 27, int(cfg_use["order_seed"]))
        base_model.eval()
        saved_acts = fast_gelu_408(base_model)
        ll_v, f_v = score_ll_408(fwd, base_model, tabs_tiny, pre_tiny, va_rows, orders, eos_tiny, cfg_use)
        ll_t, f_t = score_ll_408(fwd, base_model, tabs_tiny, pre_tiny, te_rows, orders, eos_tiny, cfg_use)
        restore_gelu_408(base_model, saved_acts)
        return {"stopped_early": False, "res": res, "val_llr": llr_from_ll_408(ll_v), "test_llr": llr_from_ll_408(ll_t),
                "val_field": f_v, "test_field": f_t, "ll_v": ll_v, "ll_t": ll_t}
    rA = tiny_run_fold(0, y, outA, cfg1)
    y_flip = y.copy(); y_flip[folds == 0] = 1 - y_flip[folds == 0]
    rB = tiny_run_fold(0, y_flip, outB, cfg1)
    fd = [float(np.max(np.abs(rA["val_llr"] - rB["val_llr"]))), float(np.max(np.abs(rA["test_llr"] - rB["test_llr"]))),
          float(np.max(np.abs(rA["val_field"] - rB["val_field"]))), float(np.max(np.abs(rA["test_field"] - rB["test_field"])))]
    assert fd == [0.0, 0.0, 0.0, 0.0], fd
    chk("2_tiny_2L_gpt2_fold0_outer_val_label_flip_exact_0.0_row_and_field_LLR", True,
        {"max_abs_diffs_val_row_test_row_val_field_test_field": fd, "tiny_vocab": 128, "k_orders": 2})
    # 3 atomic epoch-1 checkpoint resume WITH EMA=0.9999 exact 0.0 vs uninterrupted 2 epochs
    cfg2 = copy.deepcopy(cfg); cfg2["epochs"] = 2
    r_un = tiny_run_fold(0, y, work / "resume_un", cfg2)
    r_p1 = tiny_run_fold(0, y, work / "resume_split", cfg2, stop_epoch=1)
    assert r_p1.get("stopped_early") is True and r_p1.get("epoch") == 1
    assert (work / "resume_split" / "fold0" / "checkpoints" / "latest.pt").is_file()
    r_p2 = tiny_run_fold(0, y, work / "resume_split", cfg2)
    assert r_p2.get("stopped_early") is False
    rd = [float(np.max(np.abs(r_un["val_llr"] - r_p2["val_llr"]))), float(np.max(np.abs(r_un["test_llr"] - r_p2["test_llr"]))),
          float(np.max(np.abs(r_un["val_field"] - r_p2["val_field"]))), float(np.max(np.abs(r_un["test_field"] - r_p2["test_field"])))]
    assert rd == [0.0, 0.0, 0.0, 0.0], rd
    chk("3_atomic_epoch1_ckpt_resume_with_EMA_0.9999_exact_0.0_vs_uninterrupted_2epoch", True,
        {"max_abs_diffs_val_row_test_row_val_field_test_field": rd, "ema_decay": cfg2["ema_decay"]})
    # 4 stage1 transductive label-free invariance + 5-fold assemble-only canonical manifest SHA256
    m_s1 = _tiny_model_408(vocab=128, dropout=0.1)
    m_s1b = _tiny_model_408(vocab=128, dropout=0.1); m_s1b.load_state_dict(_state_dict_cpu_408(m_s1))
    rows_s1 = np.arange(0, 80, dtype=np.int64)
    s1cfg = copy.deepcopy(cfg); s1cfg["stage1_epochs"] = {"orig5k": 1, "transductive999k": 1}; s1cfg["stage1_batch"] = {"orig5k": 32, "transductive999k": 32}
    ckA = train_stage1_408(m_s1, m_s1, tabs_tiny, first0_tiny, rows_s1, eos_tiny, s1cfg, work / "stage1_a.pt", "transductive999k", labels_ignored=None)
    rng_y = np.random.default_rng(999); y_rand = rng_y.integers(0, 2, size=len(tabs_tiny[0][0])).astype(np.int64)
    ckB = train_stage1_408(m_s1b, m_s1b, tabs_tiny, first0_tiny, rows_s1, eos_tiny, s1cfg, work / "stage1_b.pt", "transductive999k", labels_ignored=y_rand)
    wdiff = max(float((ckA["model"][k].float() - ckB["model"][k].float()).abs().max()) for k in ckA["model"])
    assert wdiff == 0.0, wdiff
    # 5-fold assemble-only canonical manifest SHA check (synthetic nonconstant fold arrays)
    out5 = work / "full5"
    rng5 = np.random.default_rng(4085)
    test_fold_llrs = []
    for k in range(5):
        ad = out5 / f"fold{k}" / "arrays"; ad.mkdir(parents=True, exist_ok=True)
        n_va = int((folds == k).sum())
        va_llr = rng5.normal(size=n_va).astype(np.float64)
        te_llr = rng5.normal(size=n_te).astype(np.float64)
        test_fold_llrs.append(te_llr)
        atomic_npy(ad / "val_row_llr.npy", va_llr, dtype=np.float64)
        atomic_npy(ad / "test_row_llr.npy", te_llr, dtype=np.float64)
        atomic_npy(ad / "val_field_llr.npy", rng5.normal(size=(n_va, 27)).astype(np.float32), dtype=np.float32)
        atomic_npy(ad / "test_field_llr.npy", rng5.normal(size=(n_te, 27)).astype(np.float32), dtype=np.float32)
        rj = {"fold": k, "size": "small", "stage1_mode": "transductive999k", "order_mode": "random",
              "k_orders": 2, "epochs": 1, "batch": 32, "lr": 5e-5, "wd": 0.0, "ema_decay": 0.9999,
              "steps": 1, "val_auc_posthoc": auc(y[folds == k], va_llr)}
        atomic_json(out5 / f"fold{k}" / "report.json", rj)
    mean_test_llr = np.mean(np.stack(test_fold_llrs, axis=0), axis=0)
    a1_tiny = (mean_test_llr + rng_y.normal(scale=0.2, size=n_te)).astype(np.float64)
    # assemble uses N_TRAIN/N_TEST globals; temporarily adapt by local implementation? use direct call with tiny y/folds and n_te
    # (assemble_408 loops folds and uses len(y), n_test args; te arrays shape n_te, so works)
    rep = assemble_408(out5, cfg1, y, folds, n_te, a1_tiny, log=None)
    base = canonical_base_408(cfg1)
    for suf in ("oof", "oof_raw", "test_folds", "test", "val_field_llr", "test_field_llr"):
        p = out5 / f"{base}_{suf}.npy"; assert p.is_file(), p
        assert np.isfinite(np.load(p, allow_pickle=False)).all()
    assert (out5 / "report_408.json").is_file() and (out5 / "summary_408.md").is_file() and (out5 / "manifest_408.json").is_file()
    mj = json.loads((out5 / "manifest_408.json").read_text(encoding="utf-8"))
    rj = json.loads((out5 / "report_408.json").read_text(encoding="utf-8"))
    assert mj["script_sha256"] == sha_file(__file__) == rj["script_sha256"]
    for rel, rec in mj["files"].items():
        p = out5 / rel
        assert p.is_file() and sha_file(p) == rec["sha256"], (rel, rec["sha256"])
    rep2 = assemble_408(out5, cfg1, y, folds, n_te, a1_tiny, log=None)  # assemble-only path
    assert abs(rep2["oof_auc"] - rep["oof_auc"]) < 1e-15
    chk("4_stage1_transductive_label_free_invariance_exact_0.0_and_5fold_assemble_only_manifest_SHA", True,
        {"stage1_weight_max_abs_diff": wdiff, "base": base, "n_manifest_files": int(mj["n_files"]),
         "oof_auc": round(rep["oof_auc"], 6), "sp_test_A1": rep["sp_test_A1"]})
    shutil.rmtree(work, ignore_errors=True)
    out_after = {p.name: (int(p.stat().st_size), int(p.stat().st_mtime_ns)) for p in OUT_DEFAULT.iterdir() if p.is_file()} if OUT_DEFAULT.is_dir() else {}
    assert out_before == out_after
    report = {"task": "408 selftest", "checks": checks, "n_checks": len(checks), "n_pass": len(checks), "n_fail": 0,
              "selftest": "PASS", "script_sha256": sha_file(__file__),
              "elapsed_seconds": round(time.perf_counter() - t0, 3),
              "selftest_cfg_note": "CPU-only tiny selftest: real GPT-2 tokenizer 50257 on 200 real train rows for check1; tiny 2L GPT-2 vocab128 for checks2-4; k_orders=2, epochs=1/2 for speed; production DEFAULT exact (k30, epochs8, batch32, full vocab50257).",
              "results": {"flip_diffs": fd, "resume_diffs": rd, "stage1_weight_max_abs_diff": wdiff,
                          "base": base, "n_manifest_files": int(mj["n_files"]), "oof_auc": rep["oof_auc"]}}
    atomic_json(SELFTEST_JSON, report)
    print(f"[408 selftest] ALL {report['n_pass']}/{report['n_checks']} PASS elapsed={report['elapsed_seconds']}s report={SELFTEST_JSON}", flush=True)
    return report


# ================================================================== production
def _parse_fold_ids_408(s):
    vals = []
    for x in str(s).split(","):
        x = x.strip()
        if not x:
            continue
        v = int(x)
        if v < 0 or v > 4:
            raise ValueError(f"[408] fold out of range: {v}")
        if v not in vals:
            vals.append(v)
    if not vals:
        raise ValueError("[408] empty folds")
    return vals


def run_production(args):
    out_root = Path(args.out_dir).resolve() if args.out_dir else OUT_DEFAULT
    out_root.mkdir(parents=True, exist_ok=True)
    logp = out_root / "logs" / "408.log"; logp.parent.mkdir(parents=True, exist_ok=True)
    def lg(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(logp, "a", encoding="utf-8") as f: f.write(line + "\n")
    for p in (args.train_csv, args.test_csv, args.orig5k_csv, args.a1_test, args.y_path):
        if not Path(p).is_file():
            raise FileNotFoundError(f"[408] input missing: {p}")
    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else ("cpu" if args.device == "cpu" else "cuda"))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("[408] --device cuda requested but CUDA unavailable")
    fold_ids = _parse_fold_ids_408(args.folds)
    y = np.load(args.y_path, allow_pickle=False).astype(np.int64).ravel()
    folds = np.load(FOLDS_PATH, allow_pickle=False).astype(np.int64).ravel()
    a1_test = np.load(args.a1_test, allow_pickle=False).astype(np.float64).ravel()
    if y.shape != (N_TRAIN,) or folds.shape != (N_TRAIN,) or a1_test.shape != (N_TEST,):
        raise ValueError("[408] y/folds/A1 shape mismatch")
    if sorted(np.unique(folds).tolist()) != [0, 1, 2, 3, 4]:
        raise ValueError("[408] folds must be canonical SKF5-42")
    # exact Deotte English frame + tokenizer + fragment tables
    frame, n_tr, n_te = load_frame_408(nrows=None, load_orig=True)
    if len(frame) != N_TRAIN + N_TEST + N_ORIG:
        raise ValueError(f"[408] frame rows {len(frame)} != {N_TRAIN+N_TEST+N_ORIG}")
    tok = load_tokenizer_408(args.tokenizer_dir)
    set_eos_408(int(tok.eos_token_id))
    tabs, first0s = fragment_tables_408(tok, frame, first_space=" ")
    pre = target_prefixes_408(tok)
    check_tokenization_408(tok, frame, tabs, n=200)
    lg(f"[408] real-English tokenization exact check passed: vocab={tok.vocab_size} eos={tok.eos_token_id} "
       f"frame={frame.shape} prefix_lens={[len(p) for p in pre]}")
    cfg = copy.deepcopy(DEFAULT_CFG)
    cfg.update({"device": str(device), "size": args.size, "stage1_mode": args.stage1_mode,
                "epochs": int(args.epochs), "batch": int(args.batch), "lr": float(args.lr), "wd": float(args.wd),
                "ema_decay": float(args.ema_decay), "order_mode": args.order_mode,
                "fixed_order_seed": int(args.fixed_order_seed), "k_orders": int(args.k_orders),
                "save_order_ll": bool(args.save_order_ll), "score_batch": int(args.score_batch),
                "compile": bool(args.compile), "grad_accum": max(1, int(args.grad_accum))})
    if device.type == "cpu":
        cfg["score_precision_train"] = "fp32"; cfg["score_precision_eval"] = "fp32"
    if args.stage1_epochs is not None:
        cfg["stage1_epochs"] = {args.stage1_mode: int(args.stage1_epochs)}
    if args.assemble_only:
        rep = assemble_408(out_root, cfg, y, folds, n_test=N_TEST, a1_test=a1_test, log=lg)
        lg(f"[408] ASSEMBLE-ONLY DONE base={rep['base']} oof_auc={rep['oof_auc']:.7f}")
        return
    model = load_pretrained_408(args.size, device, log=lg)
    if int(model.config.vocab_size) != 50257:
        raise ValueError(f"[408] model vocab {model.config.vocab_size} != 50257")
    fwd = _maybe_compile_408(model, bool(args.compile), device, log=lg)
    # stage1 checkpoint reuse or train
    stage1_path = Path(args.stage1_ckpt) if args.stage1_ckpt else (out_root / f"stage1_{args.stage1_mode}.pt")
    if not stage1_path.is_file():
        lg(f"[408] Stage1 {args.stage1_mode} training -> {stage1_path}")
        if args.stage1_mode == "transductive999k":
            rows_s1 = np.arange(0, N_TRAIN + N_TEST, dtype=np.int64)
            train_stage1_408(model, fwd, tabs, first0s, rows_s1, int(tok.eos_token_id), cfg, stage1_path,
                             "transductive999k", labels_ignored=None, log=lg)
        else:
            og = pd.read_csv(args.orig5k_csv)
            og_y = og["attrition"].astype(str).str.strip().str.lower()
            if not set(og_y.unique().tolist()) <= {"yes", "no", "1", "0", "true", "false"}:
                raise ValueError("[408] unexpected orig5k target values")
            y_orig = og_y.isin(["yes", "1", "true"]).astype(np.int64).to_numpy()
            rows_s1 = np.arange(N_TRAIN + N_TEST, N_TRAIN + N_TEST + N_ORIG, dtype=np.int64)
            if len(rows_s1) != len(y_orig):
                raise ValueError("[408] orig5k row count mismatch")
            # target field fragments for GReaT-style target-at-random-position
            t0 = [tok.encode("attrition is No", add_special_tokens=False), tok.encode("attrition is Yes", add_special_tokens=False)]
            tl = [tok.encode(", attrition is No", add_special_tokens=False), tok.encode(", attrition is Yes", add_special_tokens=False)]
            train_stage1_408(model, fwd, tabs, first0s, rows_s1, int(tok.eos_token_id), cfg, stage1_path,
                             "orig5k", orig5k_y=y_orig, target_tokens0=t0, target_tokens_later=tl, log=lg)
    else:
        lg(f"[408] Stage1 checkpoint reuse: {stage1_path}")
    if bool(getattr(args, "stage1_only", False)):
        lg(f"[408] STAGE1-ONLY DONE -> {stage1_path}")
        return
    ck1 = torch.load(str(stage1_path), map_location="cpu", weights_only=False)
    if "model" not in ck1:
        raise ValueError("[408] stage1 checkpoint missing model state")
    stage1_sd = ck1["model"]
    if "config" in ck1 and int(ck1["config"].get("vocab_size", 0)) != 50257:
        raise ValueError("[408] stage1 config vocab != 50257")
    lg(f"[408] START stage2 size={args.size} stage1={args.stage1_mode} folds={fold_ids} "
       f"epochs={cfg['epochs']} batch={cfg['batch']} lr={cfg['lr']} ema={cfg['ema_decay']} k={cfg['k_orders']}")
    for k in fold_ids:
        t_k = time.time()
        rj = run_fold_408(fwd, model, stage1_sd, tabs, pre, y, folds, k, cfg, out_root, log=lg)
        if not rj.get("stopped_early"):
            lg(f"[408] fold{k} done elapsed={time.time()-t_k:.1f}s val_auc={rj.get('val_auc_posthoc', float('nan')):.6f}")
    have_all = all(all((out_root / f"fold{k}" / "arrays" / fn).is_file()
                       for fn in ("val_row_llr.npy", "test_row_llr.npy", "val_field_llr.npy", "test_field_llr.npy"))
                   for k in range(5))
    if have_all:
        rep = assemble_408(out_root, cfg, y, folds, n_test=N_TEST, a1_test=a1_test, log=lg)
        lg(f"[408] COMPLETE base={rep['base']} oof_auc={rep['oof_auc']:.7f} sp_A1={rep['sp_test_A1']:.6f}")
    else:
        lg("[408] partial folds requested/available -> skipping canonical assembly")


def build_parser():
    ap = argparse.ArgumentParser(description="#408 Clean Exact Deotte S6E10 Real-English Storyteller")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--size", choices=["small", "medium", "large", "neo"], default="small")
    ap.add_argument("--stage1-mode", choices=["orig5k", "transductive999k"], default="transductive999k")
    ap.add_argument("--stage1-ckpt", default="")
    ap.add_argument("--stage1-epochs", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--ema-decay", type=float, default=0.9999)
    ap.add_argument("--order-mode", choices=["random", "fixed"], default="random")
    ap.add_argument("--fixed-order-seed", type=int, default=2025)
    ap.add_argument("--k-orders", type=int, default=30)
    ap.add_argument("--save-order-ll", action="store_true")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--stage1-only", action="store_true")
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--score-batch", type=int, default=64)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--train-csv", default=str(TRAIN_CSV))
    ap.add_argument("--test-csv", default=str(TEST_CSV))
    ap.add_argument("--orig5k-csv", default=str(ORIG5K_CSV))
    ap.add_argument("--y-path", default=str(Y_PATH))
    ap.add_argument("--a1-test", default=str(A1_TEST_PATH))
    ap.add_argument("--tokenizer-dir", default=str(TOKENIZER_DIR) if TOKENIZER_DIR.is_dir() else None)
    return ap


def main():
    args = build_parser().parse_args()
    if args.selftest:
        selftest(); return
    run_production(args)


if __name__ == "__main__":
    main()
