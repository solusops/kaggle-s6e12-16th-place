#!/usr/bin/env python3
"""#393 Fast Deotte S6E10 GPT-Neo Target-First + GPT-2 Small Target-Anywhere + GPT-2 Large Target-First.

Models (--model):
  gptneo125m   : EleutherAI/gpt-neo-125M pruned to exact 1,474 GPT-2-BPE payload vocab.
                 Stage-1 orig5k GReaT replica 60 ep, batch=64, lr=1e-4, wd=0.01;
                 Stage-2 5-fold random-order Target-First FT: 6 ep, batch=256, lr=1.5e-4, wd=0.01, dropout=0.1;
                 scoring K=8 random feature orders LSE + (N,27) field_llr.
  gpt2small_ta : openai-community/gpt2 (12L d=768) pruned to exact 1,474 vocab.
                 Stage-1 orig5k GReaT replica 60 ep, batch=64, lr=1e-4, wd=0.01;
                 Stage-2 5-fold Deotte S6E10 Target-Anywhere FT (target clause at random slot among 28 fields):
                 10 ep, batch=256, lr=1.5e-4, wd=0.01, dropout=0.1;
                 scoring K=8 random orders/positions (mean per-order log-odds) + (N,27) field_llr + row_llr.
  gpt2large    : openai-community/gpt2-large (36L d=1280) pruned to exact 1,474 vocab.
                 Stage-1 orig5k GReaT replica 60 ep, batch=32, lr=5e-5, wd=0.01;
                 Stage-2 5-fold Target-First FT: 3 ep, batch=128, lr=6e-5, wd=0.01, dropout=0.1, optional --grad-ckpt;
                 scoring K=4 random feature orders LSE + (N,27) field_llr.

Speed/quality fixes vs 391C:
  * config bos/eos/pad ids sanitized after 1474-vocab pruning (zero out-of-range warnings);
  * compile ONCE per process; same compiled model reused across Stage-1/folds via _orig_mod.load_state_dict;
  * fast bf16 autocast scoring (--score-precision bf16|fp32, default bf16, --score-batch default 1024) + SDPA;
  * atomic per-fold checkpoints with RNG capture for exact resume + canonical SKF5-42 outputs;
  * strict zero outer-val ES / leakage; Sp(test,A1)<0.25 fail-fast; zero TabPFN/submissions.
CLI: --selftest | --model gptneo125m|gpt2small_ta|gpt2large [--folds 0,1,2,3,4] [--device auto]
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
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

R = Path(os.environ.get("S6E12_ROOT") or Path(__file__).resolve().parents[3]).resolve()
D = R / "agy_memory" / "night_20261224"
TMP = R / "_tmp"
BUNDLE = TMP / "vast_bundle_346" / "bundle_346"
PAYLOAD = BUNDLE / "gpt2_207_encoded.npz"
META_207 = BUNDLE / "gpt2_207_meta.json"
FOLDS_PATH = R / "banks" / "darius_super" / "folds_skf5_seed42.npy"
Y_PATH = BUNDLE / "y_train.npy"
A1_TEST_PATH = BUNDLE / "anchors" / "A1_Opt2_22u_test.npy"
OUT_DEFAULT = D / "fast_deotte_s6e10_393"
SELFTEST_DIR = TMP / "393_selftest"
SELFTEST_JSON = SELFTEST_DIR / "selftest.json"
ENCODED_SHA = "6830075ff1daf22470b3da60d137027b549c312ecebc3f1b0fb80d891f0541c4"
N_TRAIN, N_TEST = 699689, 299867

MODEL_SPECS = {
    "gptneo125m": {
        "arch": "gptneo", "head": "393_clean_gptneo125m_targetfirst_k8",
        "source_default": "EleutherAI/gpt-neo-125M", "env": "GPTNEO_LOCAL_DIR",
        "stage1_epochs": 60, "stage1_batch": 64, "stage1_lr": 1e-4, "stage1_wd": 0.01,
        "stage2_epochs": 6, "stage2_batch": 256, "stage2_lr": 1.5e-4, "stage2_wd": 0.01,
        "dropout": 0.1, "k_orders": 8, "scoring": "target_first", "combine": "lse",
        "score_precision": "fp16", "score_batch": 1024,
    },
    "gpt2small_ta": {
        "arch": "gpt2", "head": "393_clean_gpt2small_targetany_k8",
        "source_default": "openai-community/gpt2", "env": "GPT2_LOCAL_DIR",
        "stage1_epochs": 60, "stage1_batch": 64, "stage1_lr": 1e-4, "stage1_wd": 0.01,
        "stage2_epochs": 10, "stage2_batch": 256, "stage2_lr": 1.5e-4, "stage2_wd": 0.01,
        "dropout": 0.1, "k_orders": 8, "scoring": "target_anywhere", "combine": "mean",
        "score_precision": "fp16", "score_batch": 1024,
    },
    "gpt2large": {
        "arch": "gpt2", "head": "393_clean_gpt2large_targetfirst_k4",
        "source_default": "openai-community/gpt2-large", "env": "GPT2LARGE_LOCAL_DIR",
        "stage1_epochs": 60, "stage1_batch": 32, "stage1_lr": 5e-5, "stage1_wd": 0.01,
        "stage2_epochs": 3, "stage2_batch": 128, "stage2_lr": 6e-5, "stage2_wd": 0.01,
        "dropout": 0.1, "k_orders": 4, "scoring": "target_first", "combine": "lse",
        "score_precision": "fp16", "score_batch": 1024,
    },
    "gpt2medium": {
        "arch": "gpt2", "head": "393_clean_gpt2medium_targetfirst_k8",
        "source_default": "openai-community/gpt2-medium", "env": "GPT2MEDIUM_LOCAL_DIR",
        "stage1_epochs": 60, "stage1_batch": 32, "stage1_lr": 5e-5, "stage1_wd": 0.01,
        "stage2_epochs": 4, "stage2_batch": 128, "stage2_lr": 8e-5, "stage2_wd": 0.01,
        "dropout": 0.1, "k_orders": 8, "scoring": "target_first", "combine": "lse",
        "score_precision": "fp16", "score_batch": 1024,
    },
}

DEFAULT_CFG = {
    "model_mode": "gptneo125m", "scoring": "target_first", "combine": "lse",
    "stage1_epochs": 60, "stage1_batch": 64, "stage1_lr": 1e-4, "stage1_wd": 0.01,
    "stage2_epochs": 6, "stage2_batch": 256, "stage2_lr": 1.5e-4, "stage2_warmup": 300,
    "stage2_wd": 0.01, "stage2_grad_clip": 1.0, "dropout_override": 0.1,
    "k_orders": 8, "order_seed": 2025,
    "score_batch": 1024, "score_precision": "fp16", "train_amp": "bf16",
    "compile": True, "grad_ckpt": False,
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


def atomic_torch_save(obj, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}.pt")
    torch.save(obj, str(tmp))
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


def seed_all(seed):
    random.seed(int(seed)); np.random.seed(int(seed)); torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _capture_rng():
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state().detach().cpu()}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        st["cuda"] = [s.detach().cpu() for s in torch.cuda.get_rng_state_all()]
    return st


def _restore_rng(st):
    if not st:
        return
    try:
        random.setstate(st["python"])
    except Exception:
        pass
    try:
        np.random.set_state(st["numpy"])
    except Exception:
        pass
    ts = st.get("torch")
    if ts is not None:
        ts = ts.detach().to("cpu", dtype=torch.uint8).contiguous() if torch.is_tensor(ts) else torch.tensor(ts, dtype=torch.uint8)
        torch.set_rng_state(ts)
    if torch.cuda.is_available() and "cuda" in st and st["cuda"]:
        cs = []
        for c in st["cuda"]:
            cs.append(c.detach().to("cpu", dtype=torch.uint8).contiguous() if torch.is_tensor(c) else torch.tensor(c, dtype=torch.uint8))
        try:
            torch.cuda.set_rng_state_all(cs)
        except Exception:
            pass


def make_order_slots_393(mode, k_orders, seed=2025):
    """Return list of K order_slots arrays (28 columns each). Target-first: [0, perm(1..27)];
    Target-anywhere: target col 0 inserted at random slot among random feature permutation."""
    g = np.random.default_rng(int(seed))
    scoring = MODEL_SPECS[mode]["scoring"]
    out = []
    for _ in range(int(k_orders)):
        perm = (g.permutation(27) + 1).tolist()
        if scoring == "target_anywhere":
            p = int(g.integers(0, 28))
            slots = perm[:]
            slots.insert(p, 0)
        else:
            slots = [0] + perm
        out.append(slots)
    return out


def compute_max_len(codes_arrays, table_np):
    piece_len = (np.asarray(table_np) >= 0).sum(axis=1).astype(np.int64)
    mx = 0
    for arr in codes_arrays:
        if arr is None:
            continue
        a = arr.detach().cpu().numpy() if torch.is_tensor(arr) else np.asarray(arr, np.int64)
        if len(a) > 0:
            mx = max(mx, int(piece_len[a].sum(axis=1).max()) + 1)
    return mx


def sanitize_cfg_token_ids(cfg, eos):
    v = int(getattr(cfg, "vocab_size", 1474))
    e = int(eos) if (eos is not None and 0 <= int(eos) < v) else None
    cfg.bos_token_id = None
    cfg.eos_token_id = e
    cfg.pad_token_id = None
    cfg.decoder_start_token_id = None
    return cfg


def fix_model_token_ids(model, eos):
    sanitize_cfg_token_ids(model.config, eos)
    gc_ = getattr(model, "generation_config", None)
    if gc_ is not None:
        try:
            gc_.bos_token_id = model.config.bos_token_id
            gc_.eos_token_id = model.config.eos_token_id
            gc_.pad_token_id = model.config.pad_token_id
        except Exception:
            pass
    return model


def serialize_batch(codes, order_slots, table_g, eos, device, label_col=None, max_len=None):
    cod = codes if (torch.is_tensor(codes) and codes.device == device and codes.dtype == torch.long) else codes.to(device=device, dtype=torch.long)
    if label_col is not None:
        cod = cod.clone()
        cod[:, 0] = int(label_col)
    B = int(cod.shape[0])
    o = order_slots if (torch.is_tensor(order_slots) and order_slots.device == device and order_slots.dtype == torch.long) else order_slots.to(device=device, dtype=torch.long)
    if o.dim() == 1:
        o = o[None, :].expand(B, -1)
    elif o.shape[0] == 1:
        o = o.expand(B, -1)
    c = cod.gather(1, o)
    t = table_g[c]
    ok = t >= 0
    flat_ok = ok.reshape(B, -1)
    at = flat_ok.long().cumsum(1).reshape_as(ok) - 1
    ln = flat_ok.sum(1)
    L = int(max_len) if max_len is not None else (int(ln.max().item()) + 1)
    pos = torch.where(ok, at, torch.full_like(at, L - 1)).reshape(B, -1)
    vals = torch.where(ok, t, torch.full_like(t, int(eos))).reshape(B, -1)
    sl_src = o.unsqueeze(-1).expand_as(t)
    sl_vals = torch.where(ok, sl_src, torch.full_like(sl_src, 28)).reshape(B, -1)
    ids = torch.full((B, L), int(eos), dtype=torch.long, device=device)
    slot = torch.full((B, L), 28, dtype=torch.long, device=device)
    ids.scatter_(1, pos, vals)
    slot.scatter_(1, pos, sl_vals)
    ok_seq = torch.arange(L, device=device)[None, :] <= ln[:, None]
    return ids, slot, ok_seq


def patch_gptneo_sdpa(model):
    import types
    patched = 0
    for mod in model.modules():
        if mod.__class__.__name__ == "GPTNeoSelfAttention":
            def _sdpa_attn(self, query, key, value, attention_mask=None, head_mask=None):
                q_len, k_len = query.size(-2), key.size(-2)
                dp = float(self.attn_dropout.p) if (self.training and hasattr(self, "attn_dropout")) else 0.0
                if head_mask is None and attention_mask is None:
                    if (self.attention_type == "global" or q_len <= int(self.window_size)) and q_len == k_len:
                        out = F.scaled_dot_product_attention(query, key, value, attn_mask=None,
                                                             dropout_p=dp, is_causal=True, scale=1.0)
                        return out, None
                    cmask = self.bias[:, :, k_len - q_len: k_len, :k_len]
                    out = F.scaled_dot_product_attention(query, key, value, attn_mask=cmask,
                                                         dropout_p=dp, is_causal=False, scale=1.0)
                    return out, None
                cmask = self.bias[:, :, k_len - q_len: k_len, :k_len]
                amask = torch.zeros((1, 1, q_len, k_len), dtype=query.dtype, device=query.device)
                amask = amask.masked_fill(~cmask, torch.finfo(query.dtype).min)
                if attention_mask is not None:
                    amask = amask + attention_mask[:, :, :, :k_len].to(query.dtype)
                out = F.scaled_dot_product_attention(query, key, value, attn_mask=amask,
                                                     dropout_p=dp, is_causal=False, scale=1.0)
                return out, None
            mod._attn = types.MethodType(_sdpa_attn, mod)
            patched += 1
    return patched


def _maybe_compile_once(model, enabled, device, log=None):
    if not enabled or not str(device).startswith("cuda") or not sys.platform.startswith("linux"):
        return model
    try:
        cm = torch.compile(model, dynamic=True)
        if log:
            log("[393] torch.compile(dynamic=True) ENABLED (compile-once across all batch sizes & folds)")
        return cm
    except Exception as e:
        if log:
            log(f"[393] torch.compile skipped: {e}")
        return model


def reload_state_into(fwd, model, sd):
    """Reload weights into the SAME compiled model via _orig_mod.load_state_dict when compiled."""
    tgt = getattr(fwd, "_orig_mod", model)
    res = tgt.load_state_dict(sd, strict=True)
    return tgt, res


def _tf32_flags(enable):
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = bool(enable)
        torch.backends.cudnn.allow_tf32 = bool(enable)
        try:
            torch.set_float32_matmul_precision("high" if enable else "highest")
        except Exception:
            pass


class contextlib_null:
    def __enter__(self):
        return None
    def __exit__(self, *a):
        return False


def _train_autocast(device, cfg):
    if str(device).startswith("cuda") and str(cfg.get("train_amp", "bf16")).lower() == "bf16":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib_null()


def _forward_branch(fwd_fn, codes_rows, order_slots, table_g, eos, device, batch, label_col, vocab_size,
                    max_len=None, score_precision="fp16", include_label_tokens=False):
    N = int(codes_rows.shape[0])
    total = torch.empty(N, dtype=torch.float64, device=device)
    fields = torch.empty((N, 27), dtype=torch.float64, device=device)
    sprec = str(score_precision).lower()
    if sprec not in ("fp16", "bf16", "tf32", "fp32"):
        raise ValueError(f"unknown score_precision {score_precision}")
    amp_dev = "cuda" if str(device).startswith("cuda") else "cpu"
    use_amp = (sprec == "bf16") or (sprec == "fp16" and amp_dev == "cuda")
    amp_dtype = torch.float16 if sprec == "fp16" else torch.bfloat16
    with torch.inference_mode():
        for st in range(0, N, int(batch)):
            en = min(N, st + int(batch))
            cb = codes_rows[st:en]
            bb = int(cb.shape[0])
            ids, slot, ok = serialize_batch(cb, order_slots, table_g, eos, device, label_col=label_col, max_len=max_len)
            if use_amp:
                with torch.autocast(device_type=amp_dev, dtype=amp_dtype):
                    logits = fwd_fn(input_ids=ids).logits
            else:
                logits = fwd_fn(input_ids=ids).logits
            logits = logits.float()
            lg = logits[:, :-1, :]
            tgt = ids[:, 1:]
            lp = -F.cross_entropy(lg.reshape(-1, vocab_size), tgt.reshape(-1), reduction="none").reshape(bb, -1)
            okp = ok[:, 1:]; sp = slot[:, 1:]
            lp64 = lp.to(torch.float64) * okp.to(torch.float64)
            if include_label_tokens:
                # Target-anywhere: score log p(entire row text including label tokens after pos 0)
                tot = lp64.sum(dim=1)
            else:
                # Target-first: score log p(fields | label), masking label prefix slot 0
                tot = (lp64 * (okp & (sp > 0)).to(torch.float64)).sum(dim=1)
            z = torch.zeros((bb, 29), dtype=torch.float64, device=device)
            z.scatter_add_(1, sp, lp64)
            total[st:en] = tot
            fields[st:en] = z[:, 1:28]
    return total, fields


def score_rows_k_393(fwd_fn, codes_rows, table_g, eos, device, order_slots_list, batch=1024, vocab_size=1474,
                     max_len=None, score_precision="bf16", combine="lse", include_label_tokens=False, log=None, split_name=""):
    """K random orders scoring. target_first: LSE over orders (exclude label prefix);
    target_anywhere: mean per-order full-text log-odds (include label tokens!).
    Returns row_llr float64 (N,) and mean per-field LLR float32 (N,27)."""
    if combine not in ("lse", "mean"):
        raise ValueError(combine)
    old_mm = old_cudnn = None
    if str(device).startswith("cuda"):
        old_mm = torch.backends.cuda.matmul.allow_tf32; old_cudnn = torch.backends.cudnn.allow_tf32
    _tf32_flags(str(score_precision).lower() == "tf32")
    N = int(codes_rows.shape[0]); K = len(order_slots_list)
    field = torch.zeros((N, 27), dtype=torch.float64, device=device)
    if combine == "lse":
        lse1 = torch.full((N,), -float("inf"), dtype=torch.float64, device=device)
        lse0 = torch.full((N,), -float("inf"), dtype=torch.float64, device=device)
        sumd = None
    else:
        lse1 = lse0 = None
        sumd = torch.zeros((N,), dtype=torch.float64, device=device)
    t_sc = time.perf_counter()
    try:
        for oi, slots in enumerate(order_slots_list):
            o = torch.tensor([slots], dtype=torch.long, device=device)
            t1, f1 = _forward_branch(fwd_fn, codes_rows, o, table_g, eos, device, batch, 1, vocab_size,
                                     max_len=max_len, score_precision=score_precision,
                                     include_label_tokens=include_label_tokens)
            t0, f0 = _forward_branch(fwd_fn, codes_rows, o, table_g, eos, device, batch, 0, vocab_size,
                                     max_len=max_len, score_precision=score_precision,
                                     include_label_tokens=include_label_tokens)
            if combine == "lse":
                lse1 = torch.logaddexp(lse1, t1); lse0 = torch.logaddexp(lse0, t0)
            else:
                sumd.add_(t1 - t0)
            field.add_(f1 - f0)
            if log and (oi == 0 or (oi + 1) % max(1, K // 4) == 0 or oi + 1 == K):
                log(f"[393] score {split_name} ord={oi+1}/{K} prec={score_precision} combine={combine} inc_lbl={include_label_tokens} b={batch} elapsed={time.perf_counter()-t_sc:.1f}s")
        if combine == "lse":
            row_llr = (lse1 - lse0).cpu().numpy()
        else:
            row_llr = (sumd / float(max(K, 1))).cpu().numpy()
        field_np = (field / float(max(K, 1))).cpu().numpy().astype(np.float32)
    finally:
        if old_mm is not None:
            torch.backends.cuda.matmul.allow_tf32 = old_mm
            torch.backends.cudnn.allow_tf32 = old_cudnn
    if not (np.isfinite(row_llr).all() and np.isfinite(field_np).all()):
        raise ValueError("nonfinite row/field LLR")
    return row_llr, field_np


def serialize_training_batch(codes_batch, order_slots, table_g, eos, device, max_len=None):
    ids, slot, ok = serialize_batch(codes_batch, order_slots, table_g, eos, device, label_col=None, max_len=max_len)
    return ids, ok


def _causal_lm_loss(logits, ids, ok, vocab_size):
    lp = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, vocab_size),
                         ids[:, 1:].reshape(-1), reduction="none").reshape(ids.shape[0], -1)
    mask = ok[:, 1:].to(lp.dtype)
    n_tok = mask.sum().clamp_min(1.0)
    return (lp * mask).sum() / n_tok, n_tok


def _make_adamw(params, lr, weight_decay, device):
    kw = dict(lr=float(lr), weight_decay=float(weight_decay))
    if str(device).startswith("cuda"):
        kw["fused"] = True
    try:
        return torch.optim.AdamW(params, **kw)
    except (TypeError, RuntimeError):
        kw.pop("fused", None)
        return torch.optim.AdamW(params, **kw)


def state_dict_cpu(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _prune_init(model, base_wte, vocab, col_tids, prune_fn):
    with torch.no_grad():
        new_wte, prune_stats = prune_fn(base_wte, vocab, col_tids, name_offset=100000)
        model.transformer.wte.weight.copy_(new_wte)
        if hasattr(model, "lm_head"):
            model.lm_head.weight = model.transformer.wte.weight
    return prune_stats


def prune_wte_from_meta(base_wte, vocab_ids, col_name_token_ids, name_offset=100000):
    vocab_arr = np.asarray(vocab_ids, np.int64).ravel()
    d = int(base_wte.shape[1])
    new_wte = torch.empty((len(vocab_arr), d), dtype=base_wte.dtype, device=base_wte.device)
    n_bpe = 0; n_syn = 0
    for idx, tid in enumerate(vocab_arr.tolist()):
        if 0 <= tid < int(base_wte.shape[0]):
            new_wte[idx] = base_wte[tid]; n_bpe += 1
        elif tid >= int(name_offset):
            cj = tid - int(name_offset)
            if cj < 0 or cj >= len(col_name_token_ids):
                raise ValueError(f"synthetic column token {tid} out of range")
            cids = [int(t) for t in col_name_token_ids[cj]]
            new_wte[idx] = base_wte[cids].mean(dim=0); n_syn += 1
        else:
            raise ValueError(f"invalid vocab token id {tid}")
    if not torch.isfinite(new_wte).all():
        raise ValueError("nonfinite pruned wte")
    return new_wte, {"n_bpe": n_bpe, "n_synthetic_col": n_syn}


def _apply_model_dropout(cfg_obj, arch, dp):
    if dp is None or float(dp) < 0.0:
        return
    dp = float(dp)
    if arch == "gptneo":
        cfg_obj.resid_dropout = dp; cfg_obj.embed_dropout = dp; cfg_obj.attention_dropout = dp
    else:
        cfg_obj.resid_pdrop = dp; cfg_obj.embd_pdrop = dp; cfg_obj.attn_pdrop = dp


def _enable_grad_ckpt(model, log=None):
    try:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if log:
            log("[393] gradient checkpointing ENABLED")
    except Exception as e:
        if log:
            log(f"[393] gradient checkpointing skipped: {e}")


def build_model_from_stage1_393(mode, device, payload, cfg, ck, log=None):
    log = log or (lambda *a: None)
    from transformers import GPTNeoConfig, GPTNeoForCausalLM, GPT2Config, GPT2LMHeadModel
    spec = MODEL_SPECS[mode]; arch = spec["arch"]; eos = int(payload["eos"])
    cdict = dict(ck.get("config") or {})
    cdict.pop("_attn_implementation", None); cdict.pop("attn_implementation", None)
    cdict["vocab_size"] = 1474; cdict["use_cache"] = False
    if arch == "gptneo":
        cfg_obj = GPTNeoConfig.from_dict(cdict)
        sanitize_cfg_token_ids(cfg_obj, eos)
        _apply_model_dropout(cfg_obj, arch, cfg.get("dropout_override", -1.0))
        model = GPTNeoForCausalLM(cfg_obj)
        res = model.load_state_dict(ck["model"], strict=False)
        miss = [k for k in res.missing_keys if k != "lm_head.weight"]
        if miss:
            raise ValueError(f"[393] stage1 missing keys {miss[:5]}")
        model.tie_weights(); n_sdpa = patch_gptneo_sdpa(model); fix_model_token_ids(model, eos)
        extra = {"sdpa_layers": n_sdpa}
    else:
        cfg_obj = GPT2Config.from_dict(cdict)
        sanitize_cfg_token_ids(cfg_obj, eos)
        _apply_model_dropout(cfg_obj, arch, cfg.get("dropout_override", -1.0))
        cfg_obj._attn_implementation = "sdpa"
        model = GPT2LMHeadModel(cfg_obj)
        res = model.load_state_dict(ck["model"], strict=False)
        miss = [k for k in res.missing_keys if k != "lm_head.weight"]
        if miss:
            raise ValueError(f"[393] stage1 missing keys {miss[:5]}")
        model.tie_weights(); fix_model_token_ids(model, eos)
        model.config._attn_implementation = "sdpa"
        extra = {"attn": str(getattr(model.config, "_attn_implementation", "sdpa"))}
    if cfg.get("grad_ckpt"):
        _enable_grad_ckpt(model, log=log)
    model.to(device); model.train()
    info = {"params": int(sum(p.numel() for p in model.parameters())), "init": "stage1_ckpt", "stage1_reused": True}
    info.update(extra)
    return model, cfg_obj, info


def build_pruned_model_393(mode, device, source_arg, payload, cfg, log=None):
    log = log or (lambda *a: None)
    from transformers import AutoModelForCausalLM, GPTNeoConfig, GPTNeoForCausalLM, GPT2Config, GPT2LMHeadModel
    spec = MODEL_SPECS[mode]; arch = spec["arch"]; eos = int(payload["eos"])
    if not META_207.is_file():
        raise FileNotFoundError(f"missing column_name_token_ids meta: {META_207}")
    meta207 = json.loads(META_207.read_text(encoding="utf-8"))
    col_tids = meta207["column_name_token_ids"]
    vocab = np.asarray(payload["vocab"], np.int64)
    if len(vocab) != 1474:
        raise ValueError("payload vocab != 1474")
    env_src = os.environ.get(spec["env"], "").strip()
    if source_arg:
        p = Path(source_arg); local_only = p.exists(); source = str(source_arg)
    elif env_src:
        p = Path(env_src); local_only = p.exists(); source = env_src
    else:
        local_only = False; source = spec["source_default"]
    log(f"[393] loading {mode} from {source} local_only={local_only}")
    base = AutoModelForCausalLM.from_pretrained(source, local_files_only=local_only)
    base_cfg = copy.deepcopy(base.config)
    if arch == "gptneo":
        if base_cfg.model_type != "gpt_neo" or int(base_cfg.vocab_size) != 50257:
            raise ValueError(f"unexpected GPT-Neo config: {base_cfg.model_type}/{base_cfg.vocab_size}")
        if int(base_cfg.num_layers) != 12 or int(base_cfg.hidden_size) != 768:
            raise ValueError("unexpected GPT-Neo-125M dims")
        base_cfg.vocab_size = 1474; base_cfg.use_cache = False
        sanitize_cfg_token_ids(base_cfg, eos)
        _apply_model_dropout(base_cfg, arch, cfg.get("dropout_override", -1.0))
        model = GPTNeoForCausalLM(base_cfg)
        sd_base = base.state_dict()
        filtered = {k: v for k, v in sd_base.items() if k not in ("transformer.wte.weight", "lm_head.weight")}
        res = model.load_state_dict(filtered, strict=False)
        bad = [k for k in res.missing_keys if k not in ("transformer.wte.weight", "lm_head.weight")]
        if bad:
            raise ValueError(f"[393] GPT-Neo prune missing {bad[:5]}")
        prune_stats = _prune_init(model, base.transformer.wte.weight, vocab, col_tids, prune_wte_from_meta)
        model.tie_weights(); n_sdpa = patch_gptneo_sdpa(model); fix_model_token_ids(model, eos)
        extra = {"sdpa_layers": int(n_sdpa)}
    else:
        exp_layers, exp_embd = (12, 768) if mode == "gpt2small_ta" else ((24, 1024) if mode == "gpt2medium" else (36, 1280))
        if base_cfg.model_type != "gpt2" or int(base_cfg.vocab_size) != 50257:
            raise ValueError(f"unexpected GPT-2 config: {base_cfg.model_type}/{base_cfg.vocab_size}")
        if int(base_cfg.n_layer) != exp_layers or int(base_cfg.n_embd) != exp_embd:
            raise ValueError(f"unexpected GPT-2 dims {base_cfg.n_layer}/{base_cfg.n_embd}")
        base_cfg.vocab_size = 1474; base_cfg.use_cache = False
        sanitize_cfg_token_ids(base_cfg, eos)
        _apply_model_dropout(base_cfg, arch, cfg.get("dropout_override", -1.0))
        base_cfg._attn_implementation = "sdpa"
        model = GPT2LMHeadModel(base_cfg)
        sd_base = base.state_dict()
        filtered = {k: v for k, v in sd_base.items() if k not in ("transformer.wte.weight", "lm_head.weight")}
        res = model.load_state_dict(filtered, strict=False)
        bad = [k for k in res.missing_keys if k not in ("transformer.wte.weight", "lm_head.weight")]
        if bad:
            raise ValueError(f"[393] GPT-2 prune missing {bad[:5]}")
        prune_stats = _prune_init(model, base.transformer.wte.weight, vocab, col_tids, prune_wte_from_meta)
        model.tie_weights(); fix_model_token_ids(model, eos)
        model.config._attn_implementation = "sdpa"
        extra = {"attn": str(getattr(model.config, "_attn_implementation", "sdpa"))}
    if cfg.get("grad_ckpt"):
        _enable_grad_ckpt(model, log=log)
    model.to(device); model.train()
    del base; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    info = {"params": int(sum(p.numel() for p in model.parameters())), "source": source,
            "pruned_vocab": 1474, "prune_stats": prune_stats, "local_only": bool(local_only),
            "stage1_reused": False}
    info.update(extra)
    return model, base_cfg, info


def train_stage1_orig5k_393(fwd, model, payload, device, cfg, out_path, log=None, max_len=None):
    log = log or (lambda *a: None)
    code_og = np.asarray(payload["code_og"], np.int64)
    table = np.asarray(payload["table"], np.int64)
    eos = int(payload["eos"])
    if max_len is None:
        max_len = compute_max_len([code_og], table)
    vocab_size = int(model.config.vocab_size)
    table_g = torch.tensor(table, dtype=torch.long, device=device)
    codes_t = torch.tensor(code_og, dtype=torch.long, device=device)
    epochs = int(cfg["stage1_epochs"]); B = int(cfg["stage1_batch"])
    lr = float(cfg["stage1_lr"]); wd = float(cfg["stage1_wd"])
    opt = _make_adamw(model.parameters(), lr, wd, device)
    steps_epoch = math.ceil(len(code_og) / B); total_steps = steps_epoch * epochs
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: max(0.0, 1.0 - i / max(1, total_steps)))
    seed_all(42)
    start_ep = 0; history = []
    latest_path = Path(out_path).with_name(f"{cfg['model_mode']}_stage1_latest.pt") if out_path is not None else None
    if latest_path is not None and latest_path.is_file():
        ck = torch.load(str(latest_path), map_location="cpu", weights_only=False)
        if (ck.get("stage") == "393_stage1_latest" and int(ck.get("target_epochs", -1)) == epochs
                and int(ck.get("stage1_batch", -1)) == B and abs(float(ck.get("stage1_lr", -1.0)) - lr) < 1e-12
                and ck.get("model_mode") == cfg["model_mode"]):
            reload_state_into(fwd, model, ck["model"])
            opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"])
            _restore_rng(ck.get("rng"))
            start_ep = int(ck["epoch"]); history = ck.get("history", [])
            log(f"[393] Stage1 resumed at epoch {start_ep}/{epochs}")
    t0 = time.time()
    for ep in range(start_ep, epochs):
        model.train()
        loss_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        nt_t = torch.zeros((), dtype=torch.float64, device=device)
        row_perm = torch.randperm(len(code_og), device=device)
        perms = torch.argsort(torch.rand(len(code_og), 28, device=device), dim=1)
        for st in range(0, len(code_og), B):
            idx = row_perm[st:st + B]
            codes_b = codes_t[idx]
            order_b = perms[idx]
            ids, ok = serialize_training_batch(codes_b, order_b, table_g, eos, device, max_len=max_len)
            opt.zero_grad(set_to_none=True)
            with _train_autocast(device, cfg):
                logits = fwd(input_ids=ids).logits
                loss, n_tok = _causal_lm_loss(logits, ids, ok, vocab_size)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
            loss_sum_t = loss_sum_t + loss.detach().to(torch.float64) * n_tok.to(torch.float64)
            nt_t = nt_t + n_tok.to(torch.float64)
        ce_val = float((loss_sum_t / nt_t.clamp_min(1.0)).item())
        history.append({"epoch": ep + 1, "ce": ce_val, "elapsed": round(time.time() - t0, 1)})
        if (ep + 1) % 5 == 0 or ep == 0 or ep + 1 == epochs:
            log(f"[393] Stage1 ep{ep+1}/{epochs} ce={ce_val:.5f} elapsed={history[-1]['elapsed']}s")
        if latest_path is not None and ((ep + 1) % 5 == 0 or ep + 1 == epochs):
            atomic_torch_save({"stage": "393_stage1_latest", "epoch": ep + 1, "target_epochs": epochs,
                               "stage1_batch": B, "stage1_lr": lr, "stage1_wd": wd, "model_mode": cfg["model_mode"],
                               "model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                               "rng": _capture_rng(), "history": history}, latest_path)
    if out_path is not None:
        cfg_dict = model.config.to_dict() if hasattr(model, "config") else None
        atomic_torch_save({"stage": "stage1_orig5k_done", "epoch": epochs, "target_epochs": epochs,
                           "stage1_batch": B, "stage1_lr": lr, "stage1_wd": wd, "model_mode": cfg["model_mode"],
                           "config": cfg_dict, "model": model.state_dict(), "history": history}, out_path)
        if latest_path is not None:
            latest_path.unlink(missing_ok=True)
    return history


def train_stage2_fold_393(fwd, model, codes_train_t, table_g, eos, y, folds, fold, device, cfg, ckpt_path=None,
                          log=None, max_len=None, stop_epoch=None, head_tag=""):
    """Fixed-epoch target-first OR target-anywhere fine-tune; zero outer-val ES; exact resume via RNG state."""
    log = log or (lambda *a: None)
    train_rows = np.flatnonzero(folds != fold)
    if len(train_rows) == 0 or len(np.unique(y[train_rows])) < 2:
        raise ValueError("bad fold train rows")
    vocab_size = int(model.config.vocab_size)
    B = int(cfg["stage2_batch"]); epochs = int(cfg["stage2_epochs"])
    target_anywhere = MODEL_SPECS[cfg["model_mode"]]["scoring"] == "target_anywhere"
    opt = _make_adamw(model.parameters(), cfg["stage2_lr"], cfg["stage2_wd"], device)
    steps_epoch = math.ceil(len(train_rows) / B); total_steps = steps_epoch * epochs
    warm = min(int(cfg["stage2_warmup"]), max(0, total_steps - 1))
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, float(i + 1) / max(1, warm)) * max(0.0, 1.0 - max(0, i - warm) / max(1, total_steps - warm)))
    seed_all(1000 + int(fold))
    start_ep = 0; history = []
    if ckpt_path is not None and Path(ckpt_path).is_file():
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if int(ck.get("fold", -1)) == int(fold) and int(ck.get("epoch", 0)) > 0:
            reload_state_into(fwd, model, ck["model"])
            opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"])
            _restore_rng(ck.get("rng"))
            start_ep = int(ck["epoch"]); history = ck.get("history", [])
            log(f"[393] {head_tag} fold{fold} resumed at epoch {start_ep}/{epochs}")
    rows_t = torch.tensor(train_rows, dtype=torch.long, device=device)
    t0 = time.time()
    for ep in range(start_ep, epochs):
        t_ep = time.perf_counter()
        model.train()
        loss_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        nt_t = torch.zeros((), dtype=torch.float64, device=device)
        perm_pos = torch.randperm(len(rows_t), device=device)
        for st in range(0, len(perm_pos), B):
            pidx = perm_pos[st:st + B]
            idx = rows_t[pidx]
            bb = int(idx.shape[0])
            if target_anywhere:
                order_b = torch.argsort(torch.rand((bb, 28), device=device), dim=1)
            else:
                order_b = torch.cat([torch.zeros((bb, 1), dtype=torch.long, device=device),
                                     torch.argsort(torch.rand((bb, 27), device=device), dim=1) + 1], dim=1)
            ids, ok = serialize_training_batch(codes_train_t[idx], order_b, table_g, eos, device, max_len=max_len)
            opt.zero_grad(set_to_none=True)
            with _train_autocast(device, cfg):
                logits = fwd(input_ids=ids).logits
                loss, n_tok = _causal_lm_loss(logits, ids, ok, vocab_size)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["stage2_grad_clip"]))
            opt.step(); sch.step()
            loss_sum_t = loss_sum_t + loss.detach().to(torch.float64) * n_tok.to(torch.float64)
            nt_t = nt_t + n_tok.to(torch.float64)
        ce_val = float((loss_sum_t / nt_t.clamp_min(1.0)).item())
        ep_s = round(time.perf_counter() - t_ep, 2)
        history.append({"epoch": ep + 1, "ce": ce_val, "ep_s": ep_s, "elapsed": round(time.time() - t0, 1)})
        log(f"[393] {head_tag} fold{fold} ep{ep+1}/{epochs} ce={ce_val:.5f} ep_s={ep_s}s elapsed={history[-1]['elapsed']}s")
        if ckpt_path is not None:
            atomic_torch_save({"fold": int(fold), "epoch": ep + 1, "model": model.state_dict(),
                               "opt": opt.state_dict(), "sch": sch.state_dict(), "history": history,
                               "rng": _capture_rng(), "model_mode": cfg["model_mode"], "head": head_tag}, ckpt_path)
        if stop_epoch is not None and ep + 1 >= int(stop_epoch):
            break
    return history


def run_fold_for_model_393(fwd, model, head_dir, head, mode, codes_tr, code_te, table_g, eos, y, folds, fold,
                           device, cfg, vocab_size=1474, max_len=None, log=None):
    log = log or (lambda *a: None)
    fold_dir = Path(head_dir) / f"fold{fold}"; fold_dir.mkdir(parents=True, exist_ok=True)
    arrays_dir = fold_dir / "arrays"; arrays_dir.mkdir(exist_ok=True)
    ckpt = fold_dir / "checkpoints" / "comp_latest.pt"
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    history = train_stage2_fold_393(fwd, model, codes_tr, table_g, eos, y, folds, fold, device, cfg, ckpt,
                                    log=log, max_len=max_len, head_tag=head)
    model.eval()
    K = int(cfg["k_orders"])
    orders_val = make_order_slots_393(mode, K, int(cfg["order_seed"]))
    # Deotte S6E10 test-order diversity: each fold k scores K distinct orders -> 5*K unique orders on test!
    all_test_orders = make_order_slots_393(mode, 5 * K, int(cfg["order_seed"]) + 100)
    orders_test = all_test_orders[int(fold) * K : (int(fold) + 1) * K]
    combine = str(cfg["combine"])
    inc_lbl = (MODEL_SPECS[mode]["scoring"] == "target_anywhere")
    score_precision = str(cfg["score_precision"])
    batch = int(cfg["score_batch"])
    va = np.flatnonzero(folds == fold)
    vr, vf = score_rows_k_393(fwd, codes_tr[va], table_g, eos, device, orders_val, batch=batch, vocab_size=vocab_size,
                              max_len=max_len, score_precision=score_precision, combine=combine,
                              include_label_tokens=inc_lbl, log=log, split_name=f"f{fold}_val")
    tr, tf = score_rows_k_393(fwd, code_te, table_g, eos, device, orders_test, batch=batch, vocab_size=vocab_size,
                              max_len=max_len, score_precision=score_precision, combine=combine,
                              include_label_tokens=inc_lbl, log=log, split_name=f"f{fold}_test")
    peak_vram_gb = round((torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if str(device).startswith("cuda") else 0.0, 3)
    for nm, arr, dt in (("val_row_llr", vr, np.float64), ("val_field_llr", vf, np.float32),
                         ("test_row_llr", tr, np.float64), ("test_field_llr", tf, np.float32)):
        atomic_npy(arrays_dir / f"{nm}.npy", arr, dtype=dt)
    rep = {"fold": int(fold), "val_auc": auc(y[va], vr), "val_rows": int(len(va)),
           "val_field_shape": list(vf.shape), "test_field_shape": list(tf.shape),
           "orders_k": int(len(orders_val)), "scoring": str(MODEL_SPECS[mode]["scoring"]), "combine": combine,
           "epochs": len(history), "history": history,
           "n_params": int(sum(p.numel() for p in model.parameters())),
           "peak_vram_gb": peak_vram_gb, "train_amp": str(cfg.get("train_amp", "bf16")),
           "score_precision": score_precision, "max_len": int(max_len) if max_len is not None else None,
           "device": str(device), "script_sha256": sha_file(__file__)}
    atomic_json(fold_dir / "report.json", rep)
    atomic_json(fold_dir / "fold_manifest.json", {
        "fold": int(fold), "head": head, "model_mode": mode,
        "files": {p.name: {"sha256": sha_file(p), "bytes": int(p.stat().st_size)} for p in sorted(arrays_dir.glob("*.npy"))}})
    log(f"[393] {head} fold{fold} DONE val_auc={rep['val_auc']:.9f}")
    return rep


def assemble_model_393(head_dir, head, mode, y, folds, n_test, cfg, model_info=None, log=None):
    log = log or (lambda *a: None)
    hd = Path(head_dir)
    oof_raw = np.full(len(y), np.nan, np.float64)
    test_folds = np.zeros((5, n_test), np.float64)
    val_field = np.zeros((len(y), 27), np.float32)
    test_field_folds = np.zeros((5, n_test, 27), np.float32)
    fold_reports = []
    for k in range(5):
        fd = hd / f"fold{k}" / "arrays"
        need = ["val_row_llr.npy", "val_field_llr.npy", "test_row_llr.npy", "test_field_llr.npy"]
        if not all((fd / nm).is_file() for nm in need):
            log(f"[393] {head} incomplete fold {k}; assembly skipped")
            return None
        va = np.flatnonzero(folds == k)
        oof_raw[va] = np.load(fd / "val_row_llr.npy", allow_pickle=False).astype(np.float64)
        test_folds[k] = np.load(fd / "test_row_llr.npy", allow_pickle=False).astype(np.float64)
        val_field[va] = np.load(fd / "val_field_llr.npy", allow_pickle=False).astype(np.float32)
        test_field_folds[k] = np.load(fd / "test_field_llr.npy", allow_pickle=False).astype(np.float32)
        fold_reports.append(json.loads((hd / f"fold{k}" / "report.json").read_text(encoding="utf-8")))
    if not (np.isfinite(oof_raw).all() and np.isfinite(test_folds).all() and np.isfinite(val_field).all() and np.isfinite(test_field_folds).all()):
        raise ValueError("nonfinite assembled base arrays")
    test_mean = test_folds.mean(axis=0)
    test_field = test_field_folds.mean(axis=0).astype(np.float32)
    std_ratio = float(np.std(test_mean) / (np.std(oof_raw) + 1e-30))
    sp_a1 = None
    if A1_TEST_PATH.is_file():
        from scipy.stats import spearmanr
        a1_t = np.load(A1_TEST_PATH, allow_pickle=False).astype(np.float64).ravel()
        if len(a1_t) == n_test:
            sp_a1 = float(spearmanr(test_mean, a1_t).statistic)
            if not np.isfinite(sp_a1) or sp_a1 < 0.25:
                raise ValueError(f"[393] {head} sp_A1 fail-fast: {sp_a1:.6f} < 0.25")
    files = {}
    def save(name, arr, dt=np.float64):
        p = hd / name; sh = atomic_npy(p, arr, dtype=dt)
        files[name] = {"sha256": sh, "shape": list(np.asarray(arr).shape), "dtype": str(np.asarray(arr).dtype), "bytes": int(p.stat().st_size)}
    save(f"{head}_oof_raw.npy", oof_raw)
    save(f"{head}_oof.npy", per_fold_z(oof_raw, folds))
    save(f"{head}_test_folds.npy", test_folds)
    save(f"{head}_test.npy", global_z(test_mean))
    save("val_field_llr.npy", val_field, np.float32)
    save("test_field_llr.npy", test_field, np.float32)
    report = {"head": head, "model_mode": mode, "generated": now(), "script_sha256": sha_file(__file__),
              "canonical_folds": "SKF5-42", "n_train": int(len(y)), "n_test": int(n_test),
              "oof_auc": auc(y, per_fold_z(oof_raw, folds)),
              "fold_aucs": [auc(y[folds == k], oof_raw[folds == k]) for k in range(5)],
              "std_test_over_oof_raw": std_ratio, "sp_A1": sp_a1,
              "val_field_shape": list(val_field.shape), "test_field_shape": list(test_field.shape),
              "config": cfg, "model_info": model_info or {}, "fold_reports": fold_reports, "files": files,
              "zero_outer_val_early_stopping": True, "zero_outer_val_leakage": True,
              "zero_tabpfn_or_submission": True}
    atomic_json(hd / "report_393.json", report)
    lines = [f"# #393 {head}", "",
             f"- generated `{report['generated']}`; script sha `{report['script_sha256']}`; model `{mode}`",
             f"- canonical SKF5-42; OOF AUC `{report['oof_auc']:.9f}`; fold AUCs `{[round(x, 6) for x in report['fold_aucs']]}`",
             f"- std(test)/std(oof_raw) `{std_ratio:.5f}`; Sp(test,A1) `{sp_a1}`",
             f"- val_field_llr `{val_field.shape}` float32; test_field_llr `{test_field.shape}` float32", ""]
    atomic_text(hd / "summary_393.md", "\n".join(lines) + "\n")
    manifest = {"task": f"{head} manifest", "script_sha256": sha_file(__file__), "files": {}}
    for p in sorted(hd.rglob("*")):
        if p.is_file() and p.name != "manifest_393.json" and not p.name.endswith(".tmp"):
            rec = {"bytes": int(p.stat().st_size), "sha256": sha_file(p)}
            if p.suffix == ".npy":
                a = np.load(p, mmap_mode="r", allow_pickle=False); rec["shape"] = list(a.shape); rec["dtype"] = str(a.dtype)
            manifest["files"][p.relative_to(hd).as_posix()] = rec
    atomic_json(hd / "manifest_393.json", manifest)
    log(f"[393] {head} ASSEMBLED oof_auc={report['oof_auc']:.9f} sp_A1={sp_a1}")
    return report


def _build_tiny_393(mode, eos, dropout=0.1):
    arch = MODEL_SPECS[mode]["arch"]
    if arch == "gptneo":
        from transformers import GPTNeoConfig, GPTNeoForCausalLM
        cfg = GPTNeoConfig(vocab_size=1474, max_position_embeddings=256, hidden_size=32, num_layers=2,
                           attention_types=[[["global", "local"], 1]], num_heads=2, intermediate_size=64,
                           window_size=64, activation_function="gelu_new", resid_dropout=dropout,
                           embed_dropout=dropout, attention_dropout=dropout, layer_norm_epsilon=1e-5,
                           use_cache=False, tie_word_embeddings=True)
        sanitize_cfg_token_ids(cfg, eos)
        model = GPTNeoForCausalLM(cfg)
        patch_gptneo_sdpa(model)
        fix_model_token_ids(model, eos)
        return model, cfg
    from transformers import GPT2Config, GPT2LMHeadModel
    cfg = GPT2Config(vocab_size=1474, n_positions=256, n_embd=32, n_layer=2, n_head=2, n_inner=64,
                     activation_function="gelu_new", resid_pdrop=dropout, embd_pdrop=dropout,
                     attn_pdrop=dropout, layer_norm_epsilon=1e-5, tie_word_embeddings=True, use_cache=False)
    sanitize_cfg_token_ids(cfg, eos)
    cfg._attn_implementation = "sdpa"
    model = GPT2LMHeadModel(cfg)
    fix_model_token_ids(model, eos)
    return model, cfg


def _make_synthetic_393(seed=393, n_tr=60):
    rng = np.random.default_rng(seed)
    y = (rng.random(n_tr) < 0.3).astype(np.int64)
    if y.min() == y.max():
        y[: n_tr // 2] = 0; y[n_tr // 2:] = 1
    folds = np.zeros(n_tr, np.int64)
    for k, (_a, ib) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n_tr, dtype=np.int8), y)):
        folds[ib] = k
    return y, folds


def selftest():
    t0 = time.perf_counter(); checks = []
    def chk(name, ok, info=""):
        checks.append({"name": name, "passed": bool(ok), "info": str(info)})
        print(f"[393 selftest] {'PASS' if ok else 'FAIL'} {name} {info}", flush=True)
        if not ok:
            raise AssertionError(f"[393] selftest FAILED {name}: {info}")
    SELFTEST_DIR.mkdir(parents=True, exist_ok=True)
    work = SELFTEST_DIR / "work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    out_before = {p.name: (int(p.stat().st_size), int(p.stat().st_mtime_ns)) for p in OUT_DEFAULT.iterdir() if p.is_file()} if OUT_DEFAULT.is_dir() else {}
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src); bad = []
    forb = {"tabpfn", "tabpfn_client", "requests", "socket", "urllib", "http", "kaggle", "modal", "vastai", "wandb", "openai", "anthropic"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in forb:
                    bad.append(a.name)
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in forb:
            bad.append(node.module)
    assert not bad, bad
    # recipe defaults assertions
    for m, sp in MODEL_SPECS.items():
        assert sp["stage1_epochs"] == 60 and sp["dropout"] == 0.1
    assert MODEL_SPECS["gptneo125m"]["stage2_epochs"] == 6 and MODEL_SPECS["gptneo125m"]["stage2_batch"] == 256
    assert abs(MODEL_SPECS["gptneo125m"]["stage2_lr"] - 1.5e-4) < 1e-12 and MODEL_SPECS["gptneo125m"]["k_orders"] == 8
    assert MODEL_SPECS["gpt2small_ta"]["stage2_epochs"] == 10 and MODEL_SPECS["gpt2small_ta"]["scoring"] == "target_anywhere"
    assert MODEL_SPECS["gpt2small_ta"]["stage2_batch"] == 256 and MODEL_SPECS["gpt2small_ta"]["k_orders"] == 8
    assert MODEL_SPECS["gpt2large"]["stage2_epochs"] == 3 and MODEL_SPECS["gpt2large"]["stage2_batch"] == 128
    assert abs(MODEL_SPECS["gpt2large"]["stage2_lr"] - 6e-5) < 1e-12 and MODEL_SPECS["gpt2large"]["k_orders"] == 4
    assert abs(MODEL_SPECS["gpt2large"]["stage1_lr"] - 5e-5) < 1e-12 and MODEL_SPECS["gpt2large"]["stage1_batch"] == 32
    assert MODEL_SPECS["gptneo125m"]["stage1_batch"] == 64 and abs(MODEL_SPECS["gptneo125m"]["stage1_lr"] - 1e-4) < 1e-12
    assert DEFAULT_CFG["score_precision"] == "fp16" and DEFAULT_CFG["score_batch"] == 1024
    chk("0_ast_clean_and_393_recipe_defaults", True,
        "gptneo125m 6ep/b256/lr1.5e-4/k8 TF; gpt2small_ta 10ep/b256/TA/k8; gpt2large 3ep/b128/lr6e-5/k4; score fp16 b1024")
    if not PAYLOAD.is_file():
        raise FileNotFoundError(PAYLOAD)
    if sha_file(PAYLOAD) != ENCODED_SHA:
        raise ValueError("payload SHA mismatch")
    z = np.load(str(PAYLOAD), allow_pickle=False)
    code_tr = np.asarray(z["code_tr"], np.int64); code_te = np.asarray(z["code_te"], np.int64)
    table = np.asarray(z["table"], np.int64); eos = int(z["eos"])
    meta207 = json.loads(META_207.read_text(encoding="utf-8"))
    dummy_wte = torch.randn((50257, 16), dtype=torch.float32)
    pruned_wte, pstats = prune_wte_from_meta(dummy_wte, np.asarray(z["vocab"], np.int64), meta207["column_name_token_ids"])
    assert pruned_wte.shape == (1474, 16) and pstats["n_synthetic_col"] == 28 and pstats["n_bpe"] == 1446
    chk("0b_real_1474_vocab_synthetic_column_prune_ok", True, str(pstats))
    from transformers import GPT2Config
    ctest = GPT2Config(vocab_size=1474, bos_token_id=50256, eos_token_id=50256, pad_token_id=50256)
    sanitize_cfg_token_ids(ctest, eos)
    assert ctest.bos_token_id is None and int(ctest.eos_token_id) == int(eos) and ctest.pad_token_id is None
    chk("0c_token_ids_sanitized_bos_none_eos_pad_in_range", True, f"eos={eos} bos=None pad=None")
    y, folds = _make_synthetic_393(seed=393, n_tr=60)
    n_te = 12
    c_tr = torch.tensor(code_tr[:60].copy(), dtype=torch.long); c_tr[:, 0] = torch.tensor(y, dtype=torch.long)
    c_te = torch.tensor(code_te[:n_te], dtype=torch.long)
    table_g = torch.tensor(table, dtype=torch.long)
    max_len_st = compute_max_len([c_tr, c_te], table)
    cfg0 = dict(DEFAULT_CFG)
    cfg0.update({"stage2_epochs": 2, "stage2_batch": 16, "stage2_lr": 1.5e-4, "stage2_warmup": 2,
                 "stage2_wd": 0.01, "stage2_grad_clip": 1.0, "dropout_override": 0.1, "k_orders": 2,
                 "order_seed": 2025, "score_batch": 16, "score_precision": "fp32", "train_amp": "tf32",
                 "compile": False, "grad_ckpt": False})
    device = torch.device("cpu")
    modes = ("gptneo125m", "gpt2small_ta", "gpt2large")
    results = {}
    va = np.flatnonzero(folds == 0)

    class _OrigModShim:
        def __init__(self, m):
            self._orig_mod = m
        def __call__(self, *a, **k):
            return self._orig_mod(*a, **k)

    for mode in modes:
        spec = MODEL_SPECS[mode]
        cf = dict(cfg0); cf.update({"model_mode": mode, "scoring": spec["scoring"], "combine": spec["combine"]})
        model, _mcfg = _build_tiny_393(mode, eos=eos, dropout=0.1)
        assert model.config.bos_token_id is None and int(model.config.eos_token_id) == int(eos)
        fwd = _maybe_compile_once(model, False, device, log=None)
        base_sd = state_dict_cpu(model)
        orders = make_order_slots_393(mode, cf["k_orders"], cf["order_seed"])
        if spec["scoring"] == "target_anywhere":
            assert any(int(o[0]) != 0 for o in orders) or max(o.index(0) for o in orders) > 0
        else:
            assert all(int(o[0]) == 0 for o in orders)

        def score_now(codes_v, codes_t):
            model.eval()
            inc_lbl = (spec["scoring"] == "target_anywhere")
            vr, vf = score_rows_k_393(fwd, codes_v, table_g, eos, device, orders, batch=16, vocab_size=1474,
                                      max_len=max_len_st, score_precision="fp32", combine=cf["combine"],
                                      include_label_tokens=inc_lbl, log=None)
            tr, tf = score_rows_k_393(fwd, codes_t, table_g, eos, device, orders, batch=16, vocab_size=1474,
                                      max_len=max_len_st, score_precision="fp32", combine=cf["combine"],
                                      include_label_tokens=inc_lbl, log=None)
            return vr, vf, tr, tf

        # A: unflipped 2 epochs
        reload_state_into(fwd, model, base_sd)
        hA = train_stage2_fold_393(fwd, model, c_tr, table_g, eos, y, folds, 0, device, cf, ckpt_path=None,
                                   log=None, max_len=max_len_st, head_tag=f"selftest_{mode}")
        vrA, vfA, trA, tfA = score_now(c_tr[va], c_te)
        # B: flip fold0 outer-val labels in y and codes col0; training rows unchanged -> exact 0.0
        yf = y.copy(); m0 = folds == 0; yf[m0] = 1 - yf[m0]
        c_tr_f = c_tr.clone(); c_tr_f[m0, 0] = 1 - c_tr_f[m0, 0]
        reload_state_into(fwd, model, base_sd)
        hB = train_stage2_fold_393(fwd, model, c_tr_f, table_g, eos, yf, folds, 0, device, cf, ckpt_path=None,
                                   log=None, max_len=max_len_st, head_tag=f"selftest_{mode}")
        vrB, vfB, trB, tfB = score_now(c_tr_f[va], c_te)
        flip_diff = [float(np.max(np.abs(vrA - vrB))), float(np.max(np.abs(vfA - vfB))),
                     float(np.max(np.abs(trA - trB))), float(np.max(np.abs(tfA - tfB)))]
        assert all(x == 0.0 for x in flip_diff), (mode, flip_diff)
        # C: compile-once reload via _orig_mod path -> identical to A
        reload_state_into(_OrigModShim(model), model, base_sd)
        hC = train_stage2_fold_393(fwd, model, c_tr, table_g, eos, y, folds, 0, device, cf, ckpt_path=None,
                                   log=None, max_len=max_len_st, head_tag=f"selftest_{mode}")
        vrC, vfC, trC, tfC = score_now(c_tr[va], c_te)
        reload_diff = [float(np.max(np.abs(vrA - vrC))), float(np.max(np.abs(vfA - vfC))),
                       float(np.max(np.abs(trA - trC))), float(np.max(np.abs(tfA - tfC)))]
        assert all(x == 0.0 for x in reload_diff), (mode, reload_diff)
        # D: resume from epoch-1 checkpoint -> identical to uninterrupted A
        ckp = work / f"ckpt_{mode}.pt"
        if ckp.exists():
            ckp.unlink()
        reload_state_into(fwd, model, base_sd)
        hD1 = train_stage2_fold_393(fwd, model, c_tr, table_g, eos, y, folds, 0, device, cf, ckpt_path=ckp,
                                    log=None, max_len=max_len_st, stop_epoch=1, head_tag=f"selftest_{mode}")
        assert ckp.is_file() and len(hD1) == 1, (mode, len(hD1))
        reload_state_into(fwd, model, base_sd)
        hD2 = train_stage2_fold_393(fwd, model, c_tr, table_g, eos, y, folds, 0, device, cf, ckpt_path=ckp,
                                    log=None, max_len=max_len_st, stop_epoch=None, head_tag=f"selftest_{mode}")
        assert len(hD2) == 2, (mode, len(hD2))
        vrD, vfD, trD, tfD = score_now(c_tr[va], c_te)
        resume_diff = [float(np.max(np.abs(vrA - vrD))), float(np.max(np.abs(vfA - vfD))),
                       float(np.max(np.abs(trA - trD))), float(np.max(np.abs(tfA - tfD)))]
        assert all(x == 0.0 for x in resume_diff), (mode, resume_diff)
        # E: bf16 vs fp32 scoring max abs diff + Target-Anywhere label-last non-zero check
        model.eval()
        inc_lbl = (spec["scoring"] == "target_anywhere")
        vr16, vf16 = score_rows_k_393(fwd, c_tr[va], table_g, eos, device, orders, batch=16, vocab_size=1474,
                                      max_len=max_len_st, score_precision="bf16", combine=cf["combine"],
                                      include_label_tokens=inc_lbl, log=None)
        drow = float(np.max(np.abs(vr16 - vrA))); dfld = float(np.max(np.abs(vf16 - vfA)))
        assert np.isfinite(drow) and np.isfinite(dfld) and drow < 0.5 and dfld < 0.5, (mode, drow, dfld)
        if inc_lbl:
            lbl_last_ord = [list(range(1, 28)) + [0]]
            vr_last, _ = score_rows_k_393(fwd, c_tr[va], table_g, eos, device, lbl_last_ord, batch=16, vocab_size=1474,
                                          max_len=max_len_st, score_precision="fp32", combine="mean",
                                          include_label_tokens=True, log=None)
            assert float(np.max(np.abs(vr_last))) > 1e-4, f"target_anywhere label-last collapsed to zero: {vr_last}"
        results[mode] = {"flip_diff": flip_diff, "reload_diff": reload_diff, "resume_diff": resume_diff,
                         "bf16_vs_fp32_maxabs": [drow, dfld], "history_A": hA,
                         "epochs_A": len(hA), "epochs_D": len(hD2)}
        del model, fwd; gc.collect()
    chk("1_all_3_modes_tiny_2L_fold0_outer_val_flip_exact_0.0", True,
        {m: results[m]["flip_diff"] for m in modes})
    chk("2_compile_once_orig_mod_state_reload_equivalence_0.0", True,
        {m: results[m]["reload_diff"] for m in modes})
    chk("3_resume_from_fold_checkpoint_exact_0.0", True,
        {m: results[m]["resume_diff"] for m in modes})
    chk("4_bf16_vs_fp32_scoring_max_abs_diff", True,
        {m: results[m]["bf16_vs_fp32_maxabs"] for m in modes})
    # 4b: tiny Stage-1 orig5k serialization/training smoke + stage1-ckpt rebuild equivalence (all 3 modes)
    code_og = np.asarray(z["code_og"], np.int64)
    payload_fake = {"code_og": code_og[:16], "table": table, "eos": eos, "vocab": np.asarray(z["vocab"], np.int64)}
    st_diffs = {}
    for mode in modes:
        cf = dict(cfg0); cf.update({"model_mode": mode, "stage1_epochs": 1, "stage1_batch": 8,
                                    "stage1_lr": 1e-4, "stage1_wd": 0.01, "train_amp": "tf32"})
        model, _ = _build_tiny_393(mode, eos=eos, dropout=0.1)
        fwd = _maybe_compile_once(model, False, device, log=None)
        outp = work / f"stage1_{mode}_done.pt"
        hist = train_stage1_orig5k_393(fwd, model, payload_fake, device, cf, outp, log=None)
        assert outp.is_file() and len(hist) == 1 and np.isfinite(hist[0]["ce"])
        ckst = torch.load(str(outp), map_location="cpu", weights_only=False)
        m2, _cfg2, _info = build_model_from_stage1_393(mode, device, payload_fake, cf, ckst, log=None)
        sd1 = model.state_dict(); sd2 = m2.state_dict()
        assert set(sd1.keys()) == set(sd2.keys())
        wdiff = max(float((sd1[k].float() - sd2[k].float()).abs().max()) for k in sd1)
        assert wdiff == 0.0 and m2.config.bos_token_id is None and int(m2.config.eos_token_id) == int(eos)
        model.eval(); m2.eval()
        torch.manual_seed(393)
        xin = torch.randint(0, 1474, (4, 32))
        with torch.no_grad():
            l1 = model(input_ids=xin).logits; l2 = m2(input_ids=xin).logits
        ldiff = float((l1 - l2).abs().max())
        assert math.isfinite(ldiff) and ldiff < 1e-6, (mode, ldiff)
        st_diffs[mode] = {"ce": float(hist[0]["ce"]), "wdiff": wdiff, "logit_diff": ldiff}
        del model, m2, fwd; gc.collect()
    chk("4b_stage1_tiny_smoke_and_stage1_ckpt_rebuild_equivalence", True, st_diffs)
    # canonical assembly report/summary/manifest sha256 check on synthetic fold arrays
    hd = work / "assembly_head"
    if hd.exists():
        shutil.rmtree(hd)
    rng = np.random.default_rng(77)
    for k in range(5):
        fd = hd / f"fold{k}" / "arrays"; fd.mkdir(parents=True, exist_ok=True)
        vk = np.flatnonzero(folds == k); nva = len(vk)
        vr = rng.normal(size=nva); vf = rng.normal(size=(nva, 27)).astype(np.float32)
        tr = rng.normal(size=n_te); tf = rng.normal(size=(n_te, 27)).astype(np.float32)
        atomic_npy(fd / "val_row_llr.npy", vr); atomic_npy(fd / "val_field_llr.npy", vf, np.float32)
        atomic_npy(fd / "test_row_llr.npy", tr); atomic_npy(fd / "test_field_llr.npy", tf, np.float32)
        atomic_json(hd / f"fold{k}" / "report.json", {"fold": k, "val_auc": 0.5, "selftest": True})
    rep = assemble_model_393(hd, "393_selftest_head", "gptneo125m", y, folds, n_te, cfg0, model_info={"selftest": True}, log=None)
    assert rep is not None and rep["sp_A1"] is None
    for fn in ("report_393.json", "summary_393.md", "manifest_393.json", "393_selftest_head_oof.npy",
               "393_selftest_head_oof_raw.npy", "393_selftest_head_test_folds.npy", "393_selftest_head_test.npy",
               "val_field_llr.npy", "test_field_llr.npy"):
        assert (hd / fn).is_file(), fn
    mf = json.loads((hd / "manifest_393.json").read_text(encoding="utf-8"))
    assert mf["script_sha256"] == sha_file(__file__)
    repj = json.loads((hd / "report_393.json").read_text(encoding="utf-8"))
    assert repj["script_sha256"] == sha_file(__file__) and repj["canonical_folds"] == "SKF5-42"
    oof = np.load(hd / "393_selftest_head_oof.npy", allow_pickle=False)
    fm = max(abs(float(oof[folds == k].mean())) for k in range(5))
    assert fm < 1e-10 and oof.shape == (len(y),)
    chk("5_canonical_assembled_outputs_report_summary_manifest_sha256_ok", True,
        f"script_sha256={repj['script_sha256'][:16]} fold_mean_max={fm:.2e}")
    shutil.rmtree(work, ignore_errors=True)
    out_after = {p.name: (int(p.stat().st_size), int(p.stat().st_mtime_ns)) for p in OUT_DEFAULT.iterdir() if p.is_file()} if OUT_DEFAULT.is_dir() else {}
    assert out_before == out_after
    report = {"task": "393 selftest", "checks": checks, "n_checks": len(checks), "n_pass": len(checks),
              "n_fail": 0, "selftest": "PASS", "script_sha256": sha_file(__file__),
              "elapsed_seconds": round(time.perf_counter() - t0, 3),
              "results": {m: {k: results[m][k] for k in ("flip_diff", "reload_diff", "resume_diff", "bf16_vs_fp32_maxabs")} for m in modes}}
    atomic_json(SELFTEST_JSON, report)
    print(f"[393 selftest] ALL {report['n_pass']}/{report['n_checks']} PASS elapsed={report['elapsed_seconds']}s report={SELFTEST_JSON}", flush=True)
    return report


def resolve_cfg(args):
    spec = MODEL_SPECS[args.model]
    cfg = dict(DEFAULT_CFG)
    cfg.update({
        "model_mode": args.model, "scoring": spec["scoring"], "combine": spec["combine"],
        "stage1_epochs": int(args.stage1_epochs) if int(args.stage1_epochs) > 0 else int(spec["stage1_epochs"]),
        "stage1_batch": int(args.stage1_batch) if int(args.stage1_batch) > 0 else int(spec["stage1_batch"]),
        "stage1_lr": float(args.stage1_lr) if float(args.stage1_lr) > 0 else float(spec["stage1_lr"]),
        "stage1_wd": float(spec["stage1_wd"]),
        "stage2_epochs": int(args.stage2_epochs) if int(args.stage2_epochs) > 0 else int(spec["stage2_epochs"]),
        "stage2_batch": int(args.stage2_batch) if int(args.stage2_batch) > 0 else int(spec["stage2_batch"]),
        "stage2_lr": float(args.stage2_lr) if float(args.stage2_lr) > 0 else float(spec["stage2_lr"]),
        "stage2_wd": float(args.stage2_wd), "stage2_warmup": int(args.stage2_warmup),
        "dropout_override": float(args.dropout),
        "k_orders": int(args.k_orders) if int(args.k_orders) > 0 else int(spec["k_orders"]),
        "order_seed": int(args.order_seed),
        "score_batch": int(args.score_batch), "score_precision": str(args.score_precision),
        "train_amp": "bf16", "compile": bool(args.compile), "grad_ckpt": bool(args.grad_ckpt),
    })
    return cfg


def run_production(args):
    device = torch.device("cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    _tf32_flags(True)
    cfg = resolve_cfg(args)
    spec = MODEL_SPECS[args.model]
    out_root = Path(args.out_dir) if args.out_dir else OUT_DEFAULT
    out_root.mkdir(parents=True, exist_ok=True)
    logp = out_root / "logs" / "393.log"; logp.parent.mkdir(parents=True, exist_ok=True)

    def lg(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(logp, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    payload = np.load(str(PAYLOAD), allow_pickle=False)
    if sha_file(PAYLOAD) != ENCODED_SHA:
        raise ValueError("payload SHA mismatch")
    y = np.load(str(Y_PATH), allow_pickle=False).astype(np.int64).ravel()
    folds = np.load(str(FOLDS_PATH), allow_pickle=False).astype(np.int64).ravel()
    if len(y) != N_TRAIN or len(folds) != N_TRAIN:
        raise ValueError("canonical y/folds shape mismatch")
    code_tr = np.asarray(payload["code_tr"], np.int64); code_te = np.asarray(payload["code_te"], np.int64)
    code_og = np.asarray(payload["code_og"], np.int64)
    if not bool((code_tr[:, 0] == y).all()):
        raise ValueError("payload code_tr[:,0] != canonical y")
    table = np.asarray(payload["table"], np.int64); eos = int(payload["eos"])
    max_len = compute_max_len([code_og, code_tr, code_te], table)
    head = spec["head"] + str(args.head_suffix or "")
    head_dir = out_root / head; head_dir.mkdir(parents=True, exist_ok=True)
    lg(f"[393] START model={args.model} head={head} device={device} max_len={max_len} "
       f"stage1={cfg['stage1_epochs']}ep/b{cfg['stage1_batch']}/lr{cfg['stage1_lr']:g} "
       f"stage2={cfg['stage2_epochs']}ep/b{cfg['stage2_batch']}/lr{cfg['stage2_lr']:g} k={cfg['k_orders']} "
       f"score_precision={cfg['score_precision']} score_batch={cfg['score_batch']} compile={cfg['compile']} "
       f"grad_ckpt={cfg['grad_ckpt']}")
    if args.assemble_only:
        rep = assemble_model_393(head_dir, head, args.model, y, folds, N_TEST, cfg, model_info=None, log=lg)
        lg("[393] assemble-only complete")
        return
    folds_req = [int(x) for x in str(args.folds).split(",") if x.strip() != ""]
    table_g = torch.tensor(table, dtype=torch.long, device=device)
    codes_tr_t = torch.tensor(code_tr, dtype=torch.long, device=device)
    codes_te_t = torch.tensor(code_te, dtype=torch.long, device=device)
    stage1_path = head_dir / f"{args.model}_stage1_orig5k_ep{cfg['stage1_epochs']}.pt"
    stage1_done = False; minfo = {}
    if stage1_path.is_file():
        ck = torch.load(str(stage1_path), map_location="cpu", weights_only=False)
        ok_ck = (ck.get("stage") == "stage1_orig5k_done" and int(ck.get("epoch", 0)) == int(cfg["stage1_epochs"])
                 and int(ck.get("stage1_batch", -1)) == int(cfg["stage1_batch"])
                 and abs(float(ck.get("stage1_lr", -1.0)) - float(cfg["stage1_lr"])) < 1e-12
                 and ck.get("model_mode") == args.model)
        if ok_ck:
            model, base_cfg, minfo = build_model_from_stage1_393(args.model, device, payload, cfg, ck, log=lg)
            stage1_done = True
            lg(f"[393] reusing Stage1 {stage1_path}")
    if not stage1_done:
        src_arg = (args.gptneo_src if args.model == "gptneo125m"
                   else (args.gpt2_src if args.model == "gpt2small_ta"
                         else (args.gpt2medium_src if args.model == "gpt2medium" else args.gpt2large_src)))
        model, base_cfg, minfo = build_pruned_model_393(args.model, device, src_arg, payload, cfg, log=lg)
    # COMPILE ONCE per process (Stage-1 + all folds + scoring reuse the same compiled wrapper)
    fwd = _maybe_compile_once(model, bool(cfg["compile"]), device, log=lg)
    if not stage1_done:
        lg(f"[393] training Stage1 orig5k GReaT replica: {cfg['stage1_epochs']} ep b{cfg['stage1_batch']} lr{cfg['stage1_lr']:g} wd{cfg['stage1_wd']}")
        hist1 = train_stage1_orig5k_393(fwd, model, payload, device, cfg, stage1_path, log=lg, max_len=max_len)
        minfo["stage1_history"] = hist1
        lg(f"[393] Stage1 done final_ce={hist1[-1]['ce']:.5f} saved={stage1_path}")
    base_sd = state_dict_cpu(model)
    for fk in folds_req:
        fdir = head_dir / f"fold{fk}"
        if (fdir / "report.json").is_file() and (fdir / "arrays" / "test_field_llr.npy").is_file() and not args.force:
            lg(f"[393] {head} fold{fk} complete; skip")
            continue
        reload_state_into(fwd, model, base_sd)
        run_fold_for_model_393(fwd, model, head_dir, head, args.model, codes_tr_t, codes_te_t, table_g, eos, y, folds,
                               fk, device, cfg, vocab_size=1474, max_len=max_len, log=lg)
    rep = assemble_model_393(head_dir, head, args.model, y, folds, N_TEST, cfg, model_info=minfo, log=lg)
    lg("[393] requested work complete")


def build_parser():
    ap = argparse.ArgumentParser(description="#393 Fast Deotte S6E10 GPT-Neo/TA/GPT2-Large pruned-1474")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model", choices=["gptneo125m", "gpt2small_ta", "gpt2medium", "gpt2large"], default="gptneo125m")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--gptneo-src", default=None)
    ap.add_argument("--gpt2-src", default=None)
    ap.add_argument("--gpt2medium-src", default=None)
    ap.add_argument("--gpt2large-src", default=None)
    ap.add_argument("--stage1-epochs", type=int, default=0, help="0=auto per model (60)")
    ap.add_argument("--stage1-batch", type=int, default=0, help="0=auto (64/64/32)")
    ap.add_argument("--stage1-lr", type=float, default=0.0, help="0=auto (1e-4/1e-4/5e-5)")
    ap.add_argument("--stage2-epochs", type=int, default=0, help="0=auto (6/10/4/3)")
    ap.add_argument("--stage2-batch", type=int, default=0, help="0=auto (256/256/128/128)")
    ap.add_argument("--stage2-lr", type=float, default=0.0, help="0=auto (1.5e-4/1.5e-4/8e-5/6e-5)")
    ap.add_argument("--stage2-wd", type=float, default=0.01)
    ap.add_argument("--stage2-warmup", type=int, default=300)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--k-orders", type=int, default=0, help="0=auto (8/8/8/4)")
    ap.add_argument("--score-precision", choices=["fp16", "bf16", "tf32", "fp32"], default="fp16")
    ap.add_argument("--score-batch", type=int, default=1024)
    ap.add_argument("--order-seed", type=int, default=2025)
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (optional for gpt2large/high VRAM pressure)")
    ap.add_argument("--no-compile", dest="compile", action="store_false", default=True)
    ap.add_argument("--head-suffix", default="")
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    return ap


def main():
    args = build_parser().parse_args()
    if args.selftest:
        selftest(); return
    run_production(args)


if __name__ == "__main__":
    main()
