#!/usr/bin/env python3
"""#391 Clean GPT-Neo-125M + Storyteller GPT-2 12L pruned-1474, K=24 LSE + field LLR + wllr/QuadOnly.

Models:
  gptneo125m    -> 391_clean_gptneo125m_pruned1474_k24
                   EleutherAI/gpt-neo-125M pruned to exact payload 1474 GPT-2-BPE vocab;
                   Stage-1 orig5k GReaT replica (60 ep, batch16, lr5e-5, wd0.01, linear decay);
                   Stage-2 5-fold target-first random-row-order fine-tune (8 ep, batch32, lr5e-5,
                   warmup300 linear decay, bf16 train on CUDA, zero outer-val ES).
  storyteller1474 -> 391_clean_storyteller_gpt2_12l_1474_k24
                   GPT-2 12L d768 H12 pruned-1474, initialized from bundle orig_ep60.pt;
                   identical Stage-2 recipe.
Scoring (both models):
  - K=24 fixed random feature orders from np.random.default_rng(2025).permutation(27);
    row LLR = logsumexp_o logP(features+EOS | Yes) - logsumexp_o logP(features+EOS | No);
    strict FP32 / TF32 OFF forward, FP64 token-logprob accumulation.
  - Save (N,27) float32 val_field_llr.npy + test_field_llr.npy (mean per-field LLR over K orders).
  - Strictly outer-fold-isolated linear wllr (27 field_llr -> logistic) and QuadOnly
    (351 cross-field products only -> logistic) readout heads; test readout uses each fold's
    own fold-model test_field_llr.
  - Root outputs canonical per-fold z *_oof.npy, raw *_oof_raw.npy, raw *_test_folds.npy,
    global-z *_test.npy, plus readout heads; manifest/report/summary.
CLI: --selftest | [--models gptneo125m,storyteller1474] [--folds 0,1,2,3,4] [--device auto]
     [--out-dir DIR] [--gptneo-src PATH_OR_HF] [--stage1-epochs 60] [--stage2-epochs 8]
     [--k-orders 24] [--assemble-only]
Portable S6E12_ROOT; zero TabPFN/submission calls.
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
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

R = Path(os.environ.get("S6E12_ROOT") or Path(__file__).resolve().parents[3]).resolve()
D = R / "agy_memory" / "night_20261224"
TMP = R / "_tmp"
BUNDLE = TMP / "vast_bundle_346" / "bundle_346"
PAYLOAD = BUNDLE / "gpt2_207_encoded.npz"
META_207 = BUNDLE / "gpt2_207_meta.json"
ORIG_CKPT = BUNDLE / "orig_ep60.pt"
FOLDS_PATH = R / "banks" / "darius_super" / "folds_skf5_seed42.npy"
Y_PATH = BUNDLE / "y_train.npy"
A1_TEST_PATH = BUNDLE / "anchors" / "A1_Opt2_22u_test.npy"
OUT_DEFAULT = D / "clean_gptneo_storyteller_391"
SELFTEST_DIR = TMP / "391_selftest"
SELFTEST_JSON = SELFTEST_DIR / "selftest.json"
ENCODED_SHA = "6830075ff1daf22470b3da60d137027b549c312ecebc3f1b0fb80d891f0541c4"
N_TRAIN, N_TEST = 699689, 299867
HEAD_A = "391_clean_gptneo125m_pruned1474_k24"
HEAD_B = "391_clean_storyteller_gpt2_12l_1474_k24"
HEAD_C = "391_clean_gpt2medium_24l_pruned1474_k24"
HEAD_D = "391_clean_gpt2large_36l_pruned1474_k24"
DEFAULT_CFG = {
    "stage1_epochs": 60, "stage1_batch": 16, "stage1_lr": 5e-5, "stage1_wd": 0.01,
    "stage2_epochs": 8, "stage2_batch": 32, "stage2_lr": 5e-5, "stage2_warmup": 300,
    "stage2_wd": 0.0, "stage2_grad_clip": 1.0,
    "k_orders": 24, "order_seed": 2025,
    "score_batch_val": 512, "score_batch_test": 512,
    "precision": "tf32", "compile": True,
    "wllr_C": 1.0, "quad_C": 0.01, "wllr_maxiter": 300, "quad_maxiter": 150,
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
    if len(np.unique(y)) < 2: return 0.5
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
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(int(seed))


def make_orders(n_features=27, k=24, seed=2025):
    g = np.random.default_rng(int(seed))
    return [g.permutation(n_features).tolist() for _ in range(int(k))]


def compute_max_len(codes_arrays, table_np):
    """Precompute static max sequence length (28 pieces + 1 EOS) once for zero-sync static-shape GPU execution."""
    piece_len = (np.asarray(table_np) >= 0).sum(axis=1).astype(np.int64)
    mx = 0
    for arr in codes_arrays:
        if arr is None: continue
        a = arr.detach().cpu().numpy() if torch.is_tensor(arr) else np.asarray(arr, np.int64)
        if len(a) > 0:
            mx = max(mx, int(piece_len[a].sum(axis=1).max()) + 1)
    return mx


def serialize_batch(codes, order_slots, table_g, eos, device, label_col=None, max_len=None):
    """Zero-sync static-shape GPU serializer (zero .nonzero(), zero .item() when max_len is given)."""
    cod = codes if (torch.is_tensor(codes) and codes.device == device and codes.dtype == torch.long) else codes.to(device=device, dtype=torch.long)
    if label_col is not None:
        cod = cod.clone()
        cod[:, 0] = int(label_col)
    B = int(cod.shape[0])
    o = order_slots if (torch.is_tensor(order_slots) and order_slots.device == device and order_slots.dtype == torch.long) else order_slots.to(device=device, dtype=torch.long)
    if o.dim() == 1: o = o[None, :].expand(B, -1)
    elif o.shape[0] == 1: o = o.expand(B, -1)
    c = cod.gather(1, o)
    t = table_g[c]  # (B, 28, W)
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
    """Patch HF GPTNeoSelfAttention to fused F.scaled_dot_product_attention with EXACT scale=1.0 (zero quality loss)."""
    import types
    patched = 0
    for mod in model.modules():
        if mod.__class__.__name__ == "GPTNeoSelfAttention":
            def _sdpa_attn(self, query, key, value, attention_mask=None, head_mask=None):
                q_len, k_len = query.size(-2), key.size(-2)
                dp = float(self.attn_dropout.p) if (self.training and hasattr(self, "attn_dropout")) else 0.0
                if head_mask is None and attention_mask is None:
                    # Global attention OR local attention where seq_len <= window_size -> pure is_causal=True Flash/SDPA!
                    if (self.attention_type == "global" or q_len <= int(self.window_size)) and q_len == k_len:
                        out = F.scaled_dot_product_attention(query, key, value, attn_mask=None,
                                                             dropout_p=dp, is_causal=True, scale=1.0)
                        return out, None
                    cmask = self.bias[:, :, k_len - q_len : k_len, :k_len]
                    out = F.scaled_dot_product_attention(query, key, value, attn_mask=cmask,
                                                         dropout_p=dp, is_causal=False, scale=1.0)
                    return out, None
                # Fallback with explicit mask
                cmask = self.bias[:, :, k_len - q_len : k_len, :k_len]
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


def _maybe_compile(model, enabled, device, log=None):
    if not enabled or not str(device).startswith("cuda") or not sys.platform.startswith("linux"):
        return model
    try:
        cm = torch.compile(model, dynamic=False)
        if log: log("[391] torch.compile(dynamic=False) ENABLED")
        return cm
    except Exception as e:
        if log: log(f"[391] torch.compile skipped: {e}")
        return model


def _tf32_flags(enable):
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = bool(enable)
        torch.backends.cudnn.allow_tf32 = bool(enable)
        try:
            torch.set_float32_matmul_precision("high" if enable else "highest")
        except Exception:
            pass


def _autocast(device, precision="tf32"):
    # User rule: TF32 allowed for speedup, nothing lower (zero bf16/fp16 when precision=='tf32')
    if str(precision).lower() == "bf16" and str(device).startswith("cuda"):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib_null()

class contextlib_null:
    def __enter__(self): return None
    def __exit__(self, *a): return False


def _forward_branch(fwd_fn, codes_rows, order_slots, table_g, eos, device, batch, label_col, vocab_size,
                    max_len=None, allow_tf32=True):
    """Zero-sync FP32+TF32 GPU scoring -> GPU-resident (N,) total + (N,27) field log-probs in FP64."""
    N = int(codes_rows.shape[0])
    total = torch.empty(N, dtype=torch.float64, device=device)
    fields = torch.empty((N, 27), dtype=torch.float64, device=device)
    old_mm = old_cudnn = None
    if str(device).startswith("cuda"):
        old_mm = torch.backends.cuda.matmul.allow_tf32; old_cudnn = torch.backends.cudnn.allow_tf32
        _tf32_flags(bool(allow_tf32))
    try:
        with torch.inference_mode(), torch.autocast(device_type="cuda" if str(device).startswith("cuda") else "cpu", enabled=False):
            for st in range(0, N, int(batch)):
                en = min(N, st + int(batch))
                cb = codes_rows[st:en]
                bb = int(cb.shape[0])
                ids, slot, ok = serialize_batch(cb, order_slots, table_g, eos, device, label_col=label_col, max_len=max_len)
                # Right-padded causal LM: real positions 0..ln never attend to positions > ln -> attention_mask=None unlocks Flash SDPA!
                logits = fwd_fn(input_ids=ids).logits.float()
                lg = logits[:, :-1, :]
                tgt = ids[:, 1:]
                lp = -F.cross_entropy(lg.reshape(-1, vocab_size), tgt.reshape(-1), reduction="none").reshape(bb, -1)
                okp = ok[:, 1:]; sp = slot[:, 1:]
                lp64 = lp.to(torch.float64) * okp.to(torch.float64)
                tot = (lp64 * (okp & (sp > 0)).to(torch.float64)).sum(dim=1)
                z = torch.zeros((bb, 29), dtype=torch.float64, device=device)
                z.scatter_add_(1, sp, lp64)
                total[st:en] = tot
                fields[st:en] = z[:, 1:28]
    finally:
        if old_mm is not None:
            torch.backends.cuda.matmul.allow_tf32 = old_mm
            torch.backends.cudnn.allow_tf32 = old_cudnn
    return total, fields


def score_rows_k(model, codes_rows, table_g, eos, device, orders, feature_orders, batch=512, vocab_size=1474,
                 max_len=None, allow_tf32=True, fwd_fn=None, log=None, split_name=""):
    """K-order LSE row LLR + mean per-field LLR (N,27) float32; 100% GPU-resident across all K orders (single transfer)."""
    old_mm = old_cudnn = None
    if str(device).startswith("cuda"):
        old_mm = torch.backends.cuda.matmul.allow_tf32; old_cudnn = torch.backends.cudnn.allow_tf32
        _tf32_flags(bool(allow_tf32))
    model.eval()
    fn = fwd_fn if fwd_fn is not None else model
    N = int(codes_rows.shape[0]); K = len(feature_orders)
    lse1 = torch.full((N,), -float("inf"), dtype=torch.float64, device=device)
    lse0 = torch.full((N,), -float("inf"), dtype=torch.float64, device=device)
    field = torch.zeros((N, 27), dtype=torch.float64, device=device)
    t_sc = time.perf_counter()
    try:
        for oi, perm in enumerate(feature_orders):
            o = torch.tensor([[0] + [int(p) + 1 for p in perm]], dtype=torch.long, device=device)
            t1, f1 = _forward_branch(fn, codes_rows, o, table_g, eos, device, batch, 1, vocab_size,
                                     max_len=max_len, allow_tf32=allow_tf32)
            t0, f0 = _forward_branch(fn, codes_rows, o, table_g, eos, device, batch, 0, vocab_size,
                                     max_len=max_len, allow_tf32=allow_tf32)
            lse1 = torch.logaddexp(lse1, t1); lse0 = torch.logaddexp(lse0, t0)
            field.add_(f1 - f0)
            if log and (oi == 0 or (oi + 1) % max(1, K // 4) == 0 or oi + 1 == K):
                log(f"[391] score {split_name} ord={oi+1}/{K} tf32={allow_tf32} b={batch} elapsed={time.perf_counter()-t_sc:.1f}s")
        row_llr = (lse1 - lse0).cpu().numpy()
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
    """Exact token-averaged causal LM loss over shifted ok[:, 1:] tokens; zero Python/host syncs."""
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


def train_gptneo_stage1(model, payload, device, cfg, out_path, log=None):
    """Orig5k GReaT replica: 60 ep random 28-col order, full-row causal LM (zero-sync static shape, TF32)."""
    log = log or (lambda *a: None)
    code_og = np.asarray(payload["code_og"], np.int64)
    table = payload["table"].astype(np.int64)
    eos = int(payload["eos"])
    max_len = compute_max_len([code_og], table)
    vocab_size = int(model.config.vocab_size)
    table_g = torch.tensor(table, dtype=torch.long, device=device)
    codes_t = torch.tensor(code_og, dtype=torch.long, device=device)
    model = model.to(device)
    epochs = int(cfg["stage1_epochs"]); B = int(cfg["stage1_batch"])
    opt = _make_adamw(model.parameters(), cfg["stage1_lr"], cfg["stage1_wd"], device)
    steps_epoch = math.ceil(len(code_og) / B); total_steps = steps_epoch * epochs
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: max(0.0, 1.0 - i / max(1, total_steps)))
    seed_all(42); prec = str(cfg.get("precision", "tf32"))
    start_ep = 0; history = []
    if out_path is not None and Path(out_path).is_file():
        ck = torch.load(str(out_path), map_location="cpu", weights_only=False)
        if ck.get("stage") == "gptneo_stage1_orig5k_done" and int(ck.get("epoch", 0)) == epochs:
            model.load_state_dict(ck["model"]); log(f"[391] Stage1 reuse {out_path}")
            return model, ck.get("history", [])
    latest_path = Path(out_path).with_name("gptneo_stage1_latest.pt") if out_path is not None else None
    if latest_path is not None and latest_path.is_file():
        ck = torch.load(str(latest_path), map_location="cpu", weights_only=False)
        if ck.get("stage") == "gptneo_stage1_latest" and int(ck.get("target_epochs", -1)) == epochs:
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"])
            start_ep = int(ck["epoch"]); history = ck.get("history", [])
            log(f"[391] Stage1 resumed at epoch {start_ep}/{epochs}")
    fwd = _maybe_compile(model, bool(cfg.get("compile", True)), device, log=log)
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
            with _autocast(device, prec):
                logits = fwd(input_ids=ids).logits
                loss, n_tok = _causal_lm_loss(logits, ids, ok, vocab_size)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
            loss_sum_t = loss_sum_t + loss.detach().to(torch.float64) * n_tok.to(torch.float64)
            nt_t = nt_t + n_tok.to(torch.float64)
        ce_val = float((loss_sum_t / nt_t.clamp_min(1.0)).item())
        history.append({"epoch": ep + 1, "ce": ce_val, "elapsed": round(time.time() - t0, 1)})
        if (ep + 1) % 5 == 0 or ep == 0 or ep + 1 == epochs:
            log(f"[391] Stage1 ep{ep+1}/{epochs} ce={ce_val:.5f} elapsed={history[-1]['elapsed']}s")
        if latest_path is not None and ((ep + 1) % 5 == 0 or ep + 1 == epochs):
            atomic_torch_save({"stage": "gptneo_stage1_latest", "epoch": ep + 1, "target_epochs": epochs,
                               "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                               "opt": opt.state_dict(), "sch": sch.state_dict(), "history": history}, latest_path)
    if out_path is not None:
        cfg_dict = model.config.to_dict() if hasattr(model, "config") else None
        atomic_torch_save({"stage": "gptneo_stage1_orig5k_done", "epoch": epochs, "config": cfg_dict,
                           "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                           "history": history}, out_path)
        if latest_path is not None:
            latest_path.unlink(missing_ok=True)
    return model, history


def train_stage1_transductive_999k(model, code_tr, code_te, table, eos, device, cfg, out_path, log=None):
    """100% label-free 1-epoch unsupervised continual pretrain on all 999,556 train+test feature rows (ZERO target read)."""
    log = log or (lambda *a: None)
    # Physically zero col 0 (target) so labels NEVER enter the tensor
    tr_f = np.asarray(code_tr, np.int64).copy(); tr_f[:, 0] = 0
    te_f = np.asarray(code_te, np.int64).copy(); te_f[:, 0] = 0
    all_f = np.concatenate([tr_f, te_f], axis=0)
    max_len = compute_max_len([all_f], table)
    vocab_size = int(model.config.vocab_size)
    table_g = torch.tensor(table, dtype=torch.long, device=device)
    codes_t = torch.tensor(all_f, dtype=torch.long, device=device)
    model = model.to(device)
    B = int(cfg.get("stage1_trans_batch", cfg.get("stage2_batch", 64)))
    lr = float(cfg.get("stage1_trans_lr", 5e-5))
    wd = float(cfg.get("stage1_wd", 0.01))
    if out_path is not None and Path(out_path).is_file():
        ck = torch.load(str(out_path), map_location="cpu", weights_only=False)
        if ck.get("stage") == "transductive999k_ep1_done":
            model.load_state_dict(ck["model"]); log(f"[391] Stage1-999k reuse {out_path}")
            return model, ck.get("history", [])
    opt = _make_adamw(model.parameters(), lr, wd, device)
    total_steps = math.ceil(len(all_f) / B)
    warm = min(500, max(1, total_steps // 20))
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, float(i + 1) / max(1, warm)) * max(0.0, 1.0 - max(0, i - warm) / max(1, total_steps - warm)))
    seed_all(42); prec = str(cfg.get("precision", "tf32"))
    fwd = _maybe_compile(model, bool(cfg.get("compile", True)), device, log=log)
    t0 = time.time(); model.train()
    loss_sum_t = torch.zeros((), dtype=torch.float64, device=device)
    nt_t = torch.zeros((), dtype=torch.float64, device=device)
    row_perm = torch.randperm(len(all_f), device=device)
    log_every = max(1, total_steps // 10)
    for step, st in enumerate(range(0, len(all_f), B), 1):
        idx = row_perm[st:st + B]; bb = len(idx)
        # Strictly 27 feature columns 1..27 ONLY (never col 0!)
        order_b = torch.argsort(torch.rand((bb, 27), device=device), dim=1) + 1
        ids, ok = serialize_training_batch(codes_t[idx], order_b, table_g, eos, device, max_len=max_len)
        opt.zero_grad(set_to_none=True)
        with _autocast(device, prec):
            logits = fwd(input_ids=ids).logits
            loss, n_tok = _causal_lm_loss(logits, ids, ok, vocab_size)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()
        loss_sum_t = loss_sum_t + loss.detach().to(torch.float64) * n_tok.to(torch.float64)
        nt_t = nt_t + n_tok.to(torch.float64)
        if step == 1 or step % log_every == 0 or step == total_steps:
            ce_now = float((loss_sum_t / nt_t.clamp_min(1.0)).item())
            log(f"[391] Stage1-999k step={step}/{total_steps} ce={ce_now:.5f} elapsed={time.time()-t0:.1f}s")
    ce_val = float((loss_sum_t / nt_t.clamp_min(1.0)).item())
    history = [{"epoch": 1, "n_rows": int(len(all_f)), "label_free": True, "ce": ce_val, "elapsed": round(time.time() - t0, 1)}]
    if out_path is not None:
        cfg_dict = model.config.to_dict() if hasattr(model, "config") else None
        atomic_torch_save({"stage": "transductive999k_ep1_done", "epoch": 1, "label_free": True, "config": cfg_dict,
                           "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                           "history": history}, out_path)
    return model, history


def train_stage2_fold(model, codes_train_t, table_g, eos, y, folds, fold, device, cfg, ckpt_path=None,
                      log=None, max_len=None, fwd_fn=None):
    """Fixed-epoch target-first random- or fixed-order fine-tune; zero outer-val ES; zero-sync static shape."""
    log = log or (lambda *a: None)
    train_rows = np.flatnonzero(folds != fold)
    if len(train_rows) == 0 or len(np.unique(y[train_rows])) < 2:
        raise ValueError("bad fold train rows")
    vocab_size = int(model.config.vocab_size)
    B = int(cfg["stage2_batch"]); epochs = int(cfg["stage2_epochs"])
    order_mode = str(cfg.get("order_mode", "random"))
    o_fixed = None
    if order_mode == "fixed":
        fperm = make_orders(27, 1, int(cfg.get("fixed_order_seed", 2038)))[0]
        o_fixed = torch.tensor([[0] + [int(p) + 1 for p in fperm]], dtype=torch.long, device=device)
    opt = _make_adamw(model.parameters(), cfg["stage2_lr"], cfg["stage2_wd"], device)
    steps_epoch = math.ceil(len(train_rows) / B); total_steps = steps_epoch * epochs
    warm = int(cfg["stage2_warmup"])
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, float(i + 1) / max(1, warm)) * max(0.0, 1.0 - max(0, i - warm) / max(1, total_steps - warm)))
    prec = str(cfg.get("precision", "tf32"))
    seed_all(1000 + int(fold))
    start_ep = 0; history = []
    if ckpt_path is not None and Path(ckpt_path).is_file():
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if ck.get("fold") == int(fold):
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"])
            start_ep = int(ck["epoch"]); history = ck.get("history", [])
            log(f"[391] fold{fold} resumed at epoch {start_ep}/{epochs}")
    fwd = fwd_fn if fwd_fn is not None else _maybe_compile(model, bool(cfg.get("compile", True)), device, log=log)
    rows_t = torch.tensor(train_rows, dtype=torch.long, device=device)
    ids_fixed_all = ok_fixed_all = None
    if o_fixed is not None and start_ep < epochs:
        with torch.no_grad():
            n_tr_f = len(rows_t)
            L_fix = int(max_len) if max_len is not None else int(serialize_training_batch(codes_train_t[rows_t[:min(n_tr_f, 1024)]], o_fixed, table_g, eos, device, max_len=None)[0].shape[1])
            ids_fixed_all = torch.empty((n_tr_f, L_fix), dtype=torch.int16, device=device)
            ok_fixed_all = torch.empty((n_tr_f, L_fix), dtype=torch.bool, device=device)
            for s0 in range(0, n_tr_f, 16384):
                s1 = min(n_tr_f, s0 + 16384)
                id_c, ok_c = serialize_training_batch(codes_train_t[rows_t[s0:s1]], o_fixed, table_g, eos, device, max_len=L_fix)
                ids_fixed_all[s0:s1] = id_c.to(torch.int16)
                ok_fixed_all[s0:s1] = ok_c
    t0 = time.time()
    for ep in range(start_ep, epochs):
        t_ep = time.perf_counter()
        model.train()
        loss_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        nt_t = torch.zeros((), dtype=torch.float64, device=device)
        perm_pos = torch.randperm(len(rows_t), device=device)
        perm_rows = rows_t[perm_pos]
        for st in range(0, len(perm_pos), B):
            if ids_fixed_all is not None:
                pidx = perm_pos[st:st + B]
                ids = ids_fixed_all[pidx].to(torch.long)
                ok = ok_fixed_all[pidx]
            else:
                idx = perm_rows[st:st + B]; bb = len(idx)
                order_b = torch.cat([torch.zeros((bb, 1), dtype=torch.long, device=device),
                                     torch.argsort(torch.rand((bb, 27), device=device), dim=1) + 1], dim=1)
                ids, ok = serialize_training_batch(codes_train_t[idx], order_b, table_g, eos, device, max_len=max_len)
            opt.zero_grad(set_to_none=True)
            with _autocast(device, prec):
                logits = fwd(input_ids=ids).logits
                loss, n_tok = _causal_lm_loss(logits, ids, ok, vocab_size)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["stage2_grad_clip"]))
            opt.step(); sch.step()
            loss_sum_t = loss_sum_t + loss.detach().to(torch.float64) * n_tok.to(torch.float64)
            nt_t = nt_t + n_tok.to(torch.float64)
        ce_val = float((loss_sum_t / nt_t.clamp_min(1.0)).item())
        ep_s = round(time.perf_counter() - t_ep, 2)
        history.append({"epoch": ep + 1, "ce": ce_val, "ep_s": ep_s, "elapsed": round(time.time() - t0, 1)})
        log(f"[391] fold{fold} ep{ep+1}/{epochs} ce={ce_val:.5f} ep_s={ep_s}s elapsed={history[-1]['elapsed']}s")
        if ckpt_path is not None:
            atomic_torch_save({"fold": int(fold), "epoch": ep + 1, "model": model.state_dict(),
                               "opt": opt.state_dict(), "sch": sch.state_dict(), "history": history}, ckpt_path)
    return history


def fit_readout_heads(val_field, test_field_folds, y, folds, cfg, log=None):
    """Strictly outer-fold-isolated wllr (27 linear) and QuadOnly (351 cross products) heads."""
    log = log or (lambda *a: None)
    n = len(y); n_test = test_field_folds.shape[1]
    w_oof = np.full(n, np.nan); w_tf = np.zeros((5, n_test), np.float64)
    q_oof = np.full(n, np.nan); q_tf = np.zeros((5, n_test), np.float64)
    iu, ju = np.triu_indices(27, 1)
    for k in range(5):
        tr = np.flatnonzero(folds != k); va = np.flatnonzero(folds == k)
        sc = StandardScaler().fit(val_field[tr])
        Xtr = sc.transform(val_field[tr]).astype(np.float64)
        Xva = sc.transform(val_field[va]).astype(np.float64)
        Xte = sc.transform(test_field_folds[k]).astype(np.float64)
        wlr = LogisticRegression(C=float(cfg["wllr_C"]), max_iter=int(cfg["wllr_maxiter"]), solver="lbfgs")
        wlr.fit(Xtr, y[tr])
        w_oof[va] = wlr.decision_function(Xva)
        w_tf[k] = wlr.decision_function(Xte)
        Qtr = Xtr[:, iu] * Xtr[:, ju]; Qva = Xva[:, iu] * Xva[:, ju]; Qte = Xte[:, iu] * Xte[:, ju]
        qlr = LogisticRegression(C=float(cfg["quad_C"]), max_iter=int(cfg["quad_maxiter"]), solver="lbfgs")
        qlr.fit(Qtr, y[tr])
        q_oof[va] = qlr.decision_function(Qva)
        q_tf[k] = qlr.decision_function(Qte)
        log(f"[391] readout fold{k}: wllr_auc={auc(y[va], w_oof[va]):.6f} quad_auc={auc(y[va], q_oof[va]):.6f}")
    if not (np.isfinite(w_oof).all() and np.isfinite(q_oof).all() and np.isfinite(w_tf).all() and np.isfinite(q_tf).all()):
        raise ValueError("nonfinite readout outputs")
    return w_oof, w_tf, q_oof, q_tf


def build_gpt2_model(device):
    from transformers import GPT2Config, GPT2LMHeadModel
    if not ORIG_CKPT.is_file(): raise FileNotFoundError(ORIG_CKPT)
    ck = torch.load(str(ORIG_CKPT), map_location="cpu", weights_only=False)
    sd = ck["model"]
    cfg = GPT2Config(vocab_size=1474, n_positions=1024, n_embd=768, n_layer=12, n_head=12,
                     n_inner=3072, activation_function="gelu_new", resid_pdrop=0.1, embd_pdrop=0.1,
                     attn_pdrop=0.1, layer_norm_epsilon=1e-5, tie_word_embeddings=True,
                     use_cache=False, attn_implementation="sdpa")
    model = GPT2LMHeadModel(cfg)
    res = model.load_state_dict(sd, strict=True)
    model.to(device); model.train()
    return model, cfg, {"params": int(sum(p.numel() for p in model.parameters())), "init": str(ORIG_CKPT), "attn": "sdpa"}


def prune_wte_from_meta(base_wte, vocab_ids, col_name_token_ids, name_offset=100000):
    """Build pruned (len(vocab_ids), d) embedding table: BPE ids <50257 direct; NAME+j via column-name token mean."""
    vocab_arr = np.asarray(vocab_ids, np.int64).ravel()
    d = int(base_wte.shape[1])
    new_wte = torch.empty((len(vocab_arr), d), dtype=base_wte.dtype, device=base_wte.device)
    n_bpe = 0; n_syn = 0
    for idx, tid in enumerate(vocab_arr.tolist()):
        if 0 <= tid < int(base_wte.shape[0]):
            new_wte[idx] = base_wte[tid]
            n_bpe += 1
        elif tid >= int(name_offset):
            cj = tid - int(name_offset)
            if cj < 0 or cj >= len(col_name_token_ids):
                raise ValueError(f"synthetic column token {tid} out of range for {len(col_name_token_ids)} columns")
            cids = [int(t) for t in col_name_token_ids[cj]]
            new_wte[idx] = base_wte[cids].mean(dim=0)
            n_syn += 1
        else:
            raise ValueError(f"invalid vocab token id {tid}")
    if not torch.isfinite(new_wte).all():
        raise ValueError("nonfinite pruned wte")
    return new_wte, {"n_bpe": n_bpe, "n_synthetic_col": n_syn}


def build_gptneo_model(device, src, payload, stage1_path, cfg, log=None):
    log = log or (lambda *a: None)
    from transformers import GPTNeoConfig, GPTNeoForCausalLM, AutoModelForCausalLM
    vocab = np.asarray(payload["vocab"], np.int64)
    if len(vocab) != 1474: raise ValueError("payload vocab != 1474")
    if stage1_path is not None and Path(stage1_path).is_file():
        ck = torch.load(str(stage1_path), map_location="cpu", weights_only=False)
        if (ck.get("stage") == "transductive999k_ep1_done" or
                (ck.get("stage") == "gptneo_stage1_orig5k_done" and int(ck.get("epoch", 0)) == int(cfg["stage1_epochs"]))):
            sd = ck["model"]
            if isinstance(ck.get("config"), dict):
                new_cfg = GPTNeoConfig(**ck["config"])
            else:
                new_cfg = GPTNeoConfig(vocab_size=1474, max_position_embeddings=2048, hidden_size=768, num_layers=12,
                                       attention_types=[[["global", "local"], 6]], num_heads=12, intermediate_size=3072,
                                       window_size=256, activation_function="gelu_new", resid_dropout=0.0,
                                       embed_dropout=0.0, attention_dropout=0.0, layer_norm_epsilon=1e-5,
                                       use_cache=False, tie_word_embeddings=True)
            if float(cfg.get("dropout_override", -1.0)) >= 0.0:
                dp = float(cfg["dropout_override"])
                new_cfg.resid_dropout = dp; new_cfg.embed_dropout = dp; new_cfg.attention_dropout = dp
            model = GPTNeoForCausalLM(new_cfg)
            res = model.load_state_dict(sd, strict=False)
            miss = [k for k in res.missing_keys if k != "lm_head.weight"]
            if miss: raise ValueError(f"GPTNeo stage1 missing keys {miss[:5]}")
            model.tie_weights(); n_sdpa = patch_gptneo_sdpa(model); model.to(device)
            return model, new_cfg, {"params": int(sum(p.numel() for p in model.parameters())), "init": str(stage1_path), "sdpa_layers": n_sdpa}
    if not META_207.is_file():
        raise FileNotFoundError(f"missing column_name_token_ids meta: {META_207}")
    meta207 = json.loads(META_207.read_text(encoding="utf-8"))
    col_tids = meta207["column_name_token_ids"]
    env_src = os.environ.get("GPTNEO_LOCAL_DIR", "").strip()
    if src:
        p = Path(src); local_only = p.exists(); source = str(src)
    elif env_src:
        p = Path(env_src); local_only = p.exists(); source = env_src
    else:
        local_only = False; source = "EleutherAI/gpt-neo-125M"
    log(f"[391] loading GPT-Neo from {source} local_only={local_only}")
    base = AutoModelForCausalLM.from_pretrained(source, local_files_only=local_only)
    if base.config.model_type != "gpt_neo" or base.config.vocab_size != 50257:
        raise ValueError("unexpected GPT-Neo config")
    base_cfg = copy.deepcopy(base.config)
    base_cfg.vocab_size = 1474; base_cfg.use_cache = False
    if float(cfg.get("dropout_override", -1.0)) >= 0.0:
        dp = float(cfg["dropout_override"])
        base_cfg.resid_dropout = dp; base_cfg.embed_dropout = dp; base_cfg.attention_dropout = dp
    model = GPTNeoForCausalLM(base_cfg)
    sd_base = base.state_dict()
    filtered = {k: v for k, v in sd_base.items() if k not in ("transformer.wte.weight", "lm_head.weight")}
    res = model.load_state_dict(filtered, strict=False)
    bad_missing = [k for k in res.missing_keys if k not in ("transformer.wte.weight", "lm_head.weight")]
    if bad_missing: raise ValueError(f"GPTNeo prune missing {bad_missing[:5]}")
    with torch.no_grad():
        new_wte, prune_stats = prune_wte_from_meta(base.transformer.wte.weight, vocab, col_tids, name_offset=100000)
        model.transformer.wte.weight.copy_(new_wte)
        if hasattr(model, "lm_head"):
            model.lm_head.weight = model.transformer.wte.weight
    model.tie_weights(); n_sdpa = patch_gptneo_sdpa(model); model.to(device); model.train()
    del base; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    info = {"params": int(sum(p.numel() for p in model.parameters())), "source": source,
            "pruned_vocab": 1474, "prune_stats": prune_stats, "sdpa_layers": n_sdpa, "local_only": local_only}
    return model, base_cfg, info


def build_gpt2_scaled_model(device, src, payload, stage1_path, cfg, size="medium", log=None):
    """Pruned-1474 GPT-2 Medium (24L d=1024) or Large (36L d=1280) with SDPA + exact column-name mean embedding init."""
    log = log or (lambda *a: None)
    from transformers import GPT2Config, GPT2LMHeadModel, AutoModelForCausalLM
    spec = {
        "medium": {"n_layer": 24, "n_embd": 1024, "n_head": 16, "n_inner": 4096,
                   "hf": "openai-community/gpt2-medium", "env": "GPT2MEDIUM_LOCAL_DIR"},
        "large": {"n_layer": 36, "n_embd": 1280, "n_head": 20, "n_inner": 5120,
                  "hf": "openai-community/gpt2-large", "env": "GPT2LARGE_LOCAL_DIR"},
    }[size]
    vocab = np.asarray(payload["vocab"], np.int64)
    if len(vocab) != 1474: raise ValueError("payload vocab != 1474")
    if stage1_path is not None and Path(stage1_path).is_file():
        ck = torch.load(str(stage1_path), map_location="cpu", weights_only=False)
        if (ck.get("stage") == "transductive999k_ep1_done" or
                (ck.get("stage") == "gptneo_stage1_orig5k_done" and int(ck.get("epoch", 0)) == int(cfg["stage1_epochs"]))):
            sd = ck["model"]
            if isinstance(ck.get("config"), dict):
                cdict = dict(ck["config"]); cdict["attn_implementation"] = "sdpa"; cdict["use_cache"] = False
                new_cfg = GPT2Config(**cdict)
            else:
                new_cfg = GPT2Config(vocab_size=1474, n_positions=1024, n_embd=spec["n_embd"], n_layer=spec["n_layer"],
                                     n_head=spec["n_head"], n_inner=spec["n_inner"], activation_function="gelu_new",
                                     resid_pdrop=0.1, embd_pdrop=0.1, attn_pdrop=0.1, layer_norm_epsilon=1e-5,
                                     tie_word_embeddings=True, use_cache=False, attn_implementation="sdpa")
            model = GPT2LMHeadModel(new_cfg)
            res = model.load_state_dict(sd, strict=False)
            miss = [k for k in res.missing_keys if k != "lm_head.weight"]
            if miss: raise ValueError(f"GPT2-{size} stage1 missing keys {miss[:5]}")
            model.tie_weights()
            if size == "large":
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.to(device)
            return model, new_cfg, {"params": int(sum(p.numel() for p in model.parameters())), "init": str(stage1_path), "attn": "sdpa", "size": size}
    if not META_207.is_file():
        raise FileNotFoundError(f"missing column_name_token_ids meta: {META_207}")
    meta207 = json.loads(META_207.read_text(encoding="utf-8"))
    col_tids = meta207["column_name_token_ids"]
    env_src = os.environ.get(spec["env"], "").strip()
    if src:
        p = Path(src); local_only = p.exists(); source = str(src)
    elif env_src:
        p = Path(env_src); local_only = p.exists(); source = env_src
    else:
        local_only = False; source = spec["hf"]
    log(f"[391] loading GPT-2 {size} ({spec['n_layer']}L d={spec['n_embd']}) from {source} local_only={local_only}")
    base = AutoModelForCausalLM.from_pretrained(source, local_files_only=local_only)
    if base.config.model_type != "gpt2" or base.config.vocab_size != 50257 or int(base.config.n_layer) != spec["n_layer"]:
        raise ValueError(f"unexpected GPT-2 {size} config: {base.config}")
    base_cfg = copy.deepcopy(base.config)
    base_cfg.vocab_size = 1474; base_cfg.use_cache = False; base_cfg._attn_implementation = "sdpa"
    model = GPT2LMHeadModel(base_cfg)
    sd_base = base.state_dict()
    filtered = {k: v for k, v in sd_base.items() if k not in ("transformer.wte.weight", "lm_head.weight")}
    res = model.load_state_dict(filtered, strict=False)
    bad_missing = [k for k in res.missing_keys if k not in ("transformer.wte.weight", "lm_head.weight")]
    if bad_missing: raise ValueError(f"GPT2-{size} prune missing {bad_missing[:5]}")
    with torch.no_grad():
        new_wte, prune_stats = prune_wte_from_meta(base.transformer.wte.weight, vocab, col_tids, name_offset=100000)
        model.transformer.wte.weight.copy_(new_wte)
        if hasattr(model, "lm_head"):
            model.lm_head.weight = model.transformer.wte.weight
    model.tie_weights()
    if size == "large":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device); model.train()
    del base; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    info = {"params": int(sum(p.numel() for p in model.parameters())), "source": source,
            "pruned_vocab": 1474, "prune_stats": prune_stats, "attn": "sdpa", "size": size, "local_only": local_only}
    return model, base_cfg, info


def state_dict_cpu(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def run_fold_for_model(model, head_dir, head, codes_tr, code_te, table_g, eos, y, folds, fold,
                       device, cfg, vocab_size, max_len=None, log=None):
    log = log or (lambda *a: None)
    fold_dir = Path(head_dir) / f"fold{fold}"; fold_dir.mkdir(parents=True, exist_ok=True)
    arrays_dir = fold_dir / "arrays"; arrays_dir.mkdir(exist_ok=True)
    ckpt = fold_dir / "checkpoints" / "comp_latest.pt"
    model = model.to(device)
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    fwd = _maybe_compile(model, bool(cfg.get("compile", True)), device, log=log)
    history = train_stage2_fold(model, codes_tr, table_g, eos, y, folds, fold, device, cfg, ckpt,
                                log=log, max_len=max_len, fwd_fn=fwd)
    model.eval()
    del fwd
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    score_tf32 = bool(cfg.get("score_tf32", True))
    if str(device).startswith("cuda"):
        _tf32_flags(score_tf32)
    fwd_eval = _maybe_compile(model, bool(cfg.get("compile", True)), device, log=log)
    if str(cfg.get("order_mode", "random")) == "fixed":
        orders = make_orders(27, 1, int(cfg.get("fixed_order_seed", 2038)))
    else:
        orders = make_orders(27, int(cfg["k_orders"]), int(cfg["order_seed"]))
    va = np.flatnonzero(folds == fold)
    vr, vf = score_rows_k(model, codes_tr[va], table_g, eos, device, orders, orders,
                          batch=int(cfg["score_batch_val"]), vocab_size=vocab_size,
                          max_len=max_len, allow_tf32=score_tf32, fwd_fn=fwd_eval, log=log, split_name=f"f{fold}_val")
    tr, tf = score_rows_k(model, code_te, table_g, eos, device, orders, orders,
                          batch=int(cfg["score_batch_test"]), vocab_size=vocab_size,
                          max_len=max_len, allow_tf32=score_tf32, fwd_fn=fwd_eval, log=log, split_name=f"f{fold}_test")
    del fwd_eval
    peak_vram_gb = round((torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if str(device).startswith("cuda") else 0.0, 3)
    for nm, arr, dt in (("val_row_llr", vr, np.float64), ("val_field_llr", vf, np.float32),
                         ("test_row_llr", tr, np.float64), ("test_field_llr", tf, np.float32)):
        atomic_npy(arrays_dir / f"{nm}.npy", arr, dtype=dt)
    rep = {"fold": int(fold), "val_auc": auc(y[va], vr), "val_rows": int(len(va)),
           "val_field_shape": list(vf.shape), "test_field_shape": list(tf.shape),
           "orders_k": len(orders), "epochs": len(history), "history": history,
           "n_params": int(sum(p.numel() for p in model.parameters())),
           "peak_vram_gb": peak_vram_gb, "precision": str(cfg.get("precision", "tf32")),
           "max_len": int(max_len) if max_len is not None else None,
           "device": str(device), "score_tf32": score_tf32, "strict_fp32_tf32_off_scoring": (not score_tf32)}
    atomic_json(fold_dir / "report.json", rep)
    atomic_json(fold_dir / "fold_manifest.json", {
        "fold": int(fold), "head": head,
        "files": {p.name: {"sha256": sha_file(p), "bytes": int(p.stat().st_size)} for p in sorted(arrays_dir.glob("*.npy"))}})
    log(f"[391] {head} fold{fold} DONE val_auc={rep['val_auc']:.9f}")
    return rep


def assemble_model(head_dir, head, y, folds, n_test, cfg, log=None):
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
            log(f"[391] {head} incomplete fold {k}; assembly skipped")
            return None
        va = np.flatnonzero(folds == k)
        oof_raw[va] = np.load(fd / "val_row_llr.npy", allow_pickle=False).astype(np.float64)
        test_folds[k] = np.load(fd / "test_row_llr.npy", allow_pickle=False).astype(np.float64)
        val_field[va] = np.load(fd / "val_field_llr.npy", allow_pickle=False).astype(np.float32)
        test_field_folds[k] = np.load(fd / "test_field_llr.npy", allow_pickle=False).astype(np.float32)
        fold_reports.append(json.loads((hd / f"fold{k}" / "report.json").read_text(encoding="utf-8")))
    if not (np.isfinite(oof_raw).all() and np.isfinite(test_folds).all() and np.isfinite(val_field).all() and np.isfinite(test_field_folds).all()):
        raise ValueError("nonfinite assembled base arrays")
    test_mean = test_folds.mean(axis=0); test_field = test_field_folds.mean(axis=0).astype(np.float32)
    std_ratio = float(np.std(test_mean) / (np.std(oof_raw) + 1e-30))
    sp_a1 = None
    if A1_TEST_PATH.is_file():
        from scipy.stats import spearmanr
        a1_t = np.load(A1_TEST_PATH, allow_pickle=False).astype(np.float64).ravel()
        if len(a1_t) == n_test:
            sp_a1 = float(spearmanr(test_mean, a1_t).statistic)
            if not np.isfinite(sp_a1) or sp_a1 < 0.25:
                raise ValueError(f"[391] {head} sp_A1 fail-fast: {sp_a1:.6f} < 0.25")
    w_oof, w_tf, q_oof, q_tf = fit_readout_heads(val_field, test_field_folds, y, folds, cfg, log=log)
    files = {}
    def save(name, arr, dt=np.float64):
        p = hd / name; sh = atomic_npy(p, arr, dtype=dt)
        files[name] = {"sha256": sh, "shape": list(np.asarray(arr).shape), "dtype": str(np.asarray(arr).dtype), "bytes": int(p.stat().st_size)}
    save(f"{head}_oof_raw.npy", oof_raw); save(f"{head}_oof.npy", per_fold_z(oof_raw, folds))
    save(f"{head}_test_folds.npy", test_folds); save(f"{head}_test.npy", global_z(test_mean))
    save("val_field_llr.npy", val_field, np.float32); save("test_field_llr.npy", test_field, np.float32)
    for tag, oof, tf in (("wllr", w_oof, w_tf), ("quadonly", q_oof, q_tf)):
        save(f"{head}_{tag}_oof_raw.npy", oof); save(f"{head}_{tag}_oof.npy", per_fold_z(oof, folds))
        save(f"{head}_{tag}_test_folds.npy", tf); save(f"{head}_{tag}_test.npy", global_z(tf.mean(0)))
    report = {"head": head, "generated": now(), "script_sha256": sha_file(__file__),
              "canonical_folds": "SKF5-42", "n_train": int(len(y)), "n_test": int(n_test),
              "oof_auc": auc(y, per_fold_z(oof_raw, folds)), "fold_aucs": [auc(y[folds == k], oof_raw[folds == k]) for k in range(5)],
              "std_test_over_oof_raw": std_ratio, "sp_A1": sp_a1,
              "val_field_shape": list(val_field.shape), "test_field_shape": list(test_field.shape),
              "wllr_oof_auc": auc(y, w_oof), "quadonly_oof_auc": auc(y, q_oof),
              "seeds": {"stage1": 42, "stage2_base": 1000},
              "config": cfg, "fold_reports": fold_reports, "files": files}
    atomic_json(hd / "report_391.json", report)
    lines = [f"# #391 {head}", "", f"- generated `{report['generated']}`; script sha `{report['script_sha256']}`",
             f"- canonical SKF5-42; OOF AUC `{report['oof_auc']:.9f}`; fold AUCs `{[round(x,6) for x in report['fold_aucs']]}`",
             f"- wllr OOF AUC `{report['wllr_oof_auc']:.9f}`; QuadOnly OOF AUC `{report['quadonly_oof_auc']:.9f}`",
             f"- val_field_llr `{val_field.shape}` float32; test_field_llr `{test_field.shape}` float32", ""]
    (hd / "summary_391.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {"task": f"{head} manifest", "script_sha256": sha_file(__file__), "files": {}}
    for p in sorted(hd.rglob("*")):
        if p.is_file() and p.name != "manifest_391.json" and not p.name.endswith(".tmp"):
            rec = {"bytes": int(p.stat().st_size), "sha256": sha_file(p)}
            if p.suffix == ".npy":
                a = np.load(p, mmap_mode="r", allow_pickle=False); rec["shape"] = list(a.shape); rec["dtype"] = str(a.dtype)
            manifest["files"][p.relative_to(hd).as_posix()] = rec
    atomic_json(hd / "manifest_391.json", manifest)
    log(f"[391] {head} ASSEMBLED oof_auc={report['oof_auc']:.9f} wllr={report['wllr_oof_auc']:.9f} quad={report['quadonly_oof_auc']:.9f}")
    return report


def _tiny_cfg():
    cfg = dict(DEFAULT_CFG)
    cfg.update({"stage1_epochs": 1, "stage1_batch": 16, "stage2_epochs": 1, "stage2_batch": 16,
                "stage2_warmup": 2, "k_orders": 2, "score_batch_val": 16, "score_batch_test": 16,
                "wllr_maxiter": 80, "quad_maxiter": 60})
    return cfg


def _build_tiny_model(arch, vocab_size=1474):
    if arch == "gpt2":
        from transformers import GPT2Config, GPT2LMHeadModel
        cfg = GPT2Config(vocab_size=vocab_size, n_positions=256, n_embd=16, n_layer=1, n_head=2,
                         n_inner=32, activation_function="gelu_new", resid_pdrop=0.0, embd_pdrop=0.0,
                         attn_pdrop=0.0, layer_norm_epsilon=1e-5, tie_word_embeddings=True)
        return GPT2LMHeadModel(cfg), cfg
    from transformers import GPTNeoConfig, GPTNeoForCausalLM
    cfg = GPTNeoConfig(vocab_size=vocab_size, max_position_embeddings=256, hidden_size=16, num_layers=1,
                       attention_types=[[["global"], 1]], num_heads=2, intermediate_size=32, window_size=16,
                       activation_function="gelu_new", resid_dropout=0.0, embed_dropout=0.0, attention_dropout=0.0,
                       layer_norm_epsilon=1e-5, use_cache=False, tie_word_embeddings=True)
    return GPTNeoForCausalLM(cfg), cfg


def _make_synthetic_391(seed=391, n_tr=120, n_te=24):
    rng = np.random.default_rng(seed)
    y = (rng.random(n_tr) < 0.3).astype(np.int64)
    if y.min() == y.max(): y[: n_tr // 2] = 0; y[n_tr // 2:] = 1
    folds = np.zeros(n_tr, np.int64)
    for k, (_a, ib) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n_tr, dtype=np.int8), y)):
        folds[ib] = k
    return y, folds


def selftest():
    t0 = time.perf_counter(); checks = []
    def chk(name, ok, info=""):
        checks.append({"name": name, "passed": bool(ok), "info": str(info)})
        print(f"[391 selftest] {'PASS' if ok else 'FAIL'} {name} {info}", flush=True)
        if not ok: raise AssertionError(f"[391] selftest FAILED {name}: {info}")
    SELFTEST_DIR.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).read_text(encoding="utf-8"); tree = ast.parse(src); bad = []
    forb = {"tabpfn", "tabpfn_client", "requests", "socket", "urllib", "http", "kaggle", "modal", "vastai", "wandb", "openai", "anthropic"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in forb: bad.append(a.name)
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in forb:
            bad.append(node.module)
    assert not bad, bad
    assert DEFAULT_CFG["stage2_epochs"] == 8 and DEFAULT_CFG["k_orders"] == 24 and DEFAULT_CFG["stage2_batch"] == 32
    chk("0_ast_clean_and_recipe_8ep_batch32_k24", True, f"epochs={DEFAULT_CFG['stage2_epochs']} k={DEFAULT_CFG['k_orders']}")
    if not PAYLOAD.is_file(): raise FileNotFoundError(PAYLOAD)
    if sha_file(PAYLOAD) != ENCODED_SHA: raise ValueError("payload SHA mismatch")
    z = np.load(str(PAYLOAD), allow_pickle=False)
    code_tr = np.asarray(z["code_tr"], np.int64); code_te = np.asarray(z["code_te"], np.int64)
    code_og = np.asarray(z["code_og"], np.int64); table = np.asarray(z["table"], np.int64); eos = int(z["eos"])
    y_all = np.asarray(z["code_tr"][:, 0], np.int64)  # placeholder; overwritten synthetic below
    device = torch.device("cpu")
    y, folds = _make_synthetic_391()
    n_tr = len(y); n_te = 24
    c_tr = torch.tensor(code_tr[:n_tr].copy(), dtype=torch.long)
    c_tr[:, 0] = torch.tensor(y, dtype=torch.long)
    c_te = torch.tensor(code_te[:n_te], dtype=torch.long)
    table_g = torch.tensor(table, dtype=torch.long)
    meta207 = json.loads(META_207.read_text(encoding="utf-8"))
    dummy_wte = torch.randn((50257, 16), dtype=torch.float32)
    pruned_wte, pstats = prune_wte_from_meta(dummy_wte, np.asarray(z["vocab"], np.int64), meta207["column_name_token_ids"])
    assert pruned_wte.shape == (1474, 16) and pstats["n_synthetic_col"] == 28 and pstats["n_bpe"] == 1446
    chk("0b_real_1474_vocab_synthetic_column_prune_ok", True, str(pstats))
    # verify GPT-Neo SDPA (scale=1.0) matches stock eager GPTNeoForCausalLM to <1e-5 for BOTH global & local!
    from transformers import GPTNeoConfig, GPTNeoForCausalLM
    ncfg = GPTNeoConfig(vocab_size=1474, max_position_embeddings=256, hidden_size=32, num_layers=2,
                        attention_types=[[["global", "local"], 1]], num_heads=2, intermediate_size=64,
                        window_size=256, activation_function="gelu_new", resid_dropout=0.0,
                        embed_dropout=0.0, attention_dropout=0.0, use_cache=False)
    seed_all(77); m_eager = GPTNeoForCausalLM(ncfg).eval()
    m_sdpa = copy.deepcopy(m_eager).eval(); n_p = patch_gptneo_sdpa(m_sdpa)
    x_eq = torch.randint(0, 1474, (4, 64))
    with torch.no_grad():
        eq_diff = float((m_eager(input_ids=x_eq).logits - m_sdpa(input_ids=x_eq).logits).abs().max().item())
    assert n_p == 2 and eq_diff < 1e-5, (n_p, eq_diff)
    chk("0c_gptneo_sdpa_scale1_exact_parity_vs_eager", True, f"layers={n_p} max_abs_diff={eq_diff:.2e}")
    max_len_st = compute_max_len([c_tr, c_te], table)
    cfg = _tiny_cfg(); orders = make_orders(27, cfg["k_orders"], cfg["order_seed"])
    results = {}
    for arch in ("gpt2", "gptneo"):
        model0, _ = _build_tiny_model(arch)
        if arch == "gptneo": patch_gptneo_sdpa(model0)
        s0 = state_dict_cpu(model0)
        # train fold0 on unflipped y + c_tr[:,0]
        seed_all(123); modelA, _ = _build_tiny_model(arch)
        if arch == "gptneo": patch_gptneo_sdpa(modelA)
        modelA.load_state_dict(s0); modelA.to(device)
        h0 = train_stage2_fold(modelA, c_tr, table_g, eos, y, folds, 0, device, cfg, ckpt_path=None, max_len=max_len_st)
        modelA.eval()
        va = np.flatnonzero(folds == 0)
        vr0, vf0 = score_rows_k(modelA, c_tr[va], table_g, eos, device, orders, orders, batch=16, vocab_size=1474, max_len=max_len_st)
        tr0, tf0 = score_rows_k(modelA, c_te, table_g, eos, device, orders, orders, batch=16, vocab_size=1474, max_len=max_len_st)
        # flip fold0 labels in BOTH y and c_tr[:,0]: fold0 model fit rows folds!=0 unchanged -> exact 0.0
        yf = y.copy(); m0 = folds == 0; yf[m0] = 1 - yf[m0]
        c_tr_f = c_tr.clone(); c_tr_f[m0, 0] = 1 - c_tr_f[m0, 0]
        seed_all(123); modelB, _ = _build_tiny_model(arch)
        if arch == "gptneo": patch_gptneo_sdpa(modelB)
        modelB.load_state_dict(s0); modelB.to(device)
        h1 = train_stage2_fold(modelB, c_tr_f, table_g, eos, yf, folds, 0, device, cfg, ckpt_path=None, max_len=max_len_st)
        modelB.eval()
        vr1, vf1 = score_rows_k(modelB, c_tr_f[va], table_g, eos, device, orders, orders, batch=16, vocab_size=1474, max_len=max_len_st)
        tr1, tf1 = score_rows_k(modelB, c_te, table_g, eos, device, orders, orders, batch=16, vocab_size=1474, max_len=max_len_st)
        dr = float(np.max(np.abs(vr0 - vr1))); df = float(np.max(np.abs(vf0 - vf1)))
        dt = float(np.max(np.abs(tr0 - tr1))); dtf = float(np.max(np.abs(tf0 - tf1)))
        assert dr == 0.0 and df == 0.0 and dt == 0.0 and dtf == 0.0, (arch, dr, df, dt, dtf)
        results[arch] = {"vr": vr0, "vf": vf0, "tr": tr0, "tf": tf0,
                         "diff": [dr, df, dt, dtf], "loss": [h0[-1]["ce"], h1[-1]["ce"]]}
    chk("1_both_models_tiny_stage2_fold0_flip_exact_0.0_row_test_and_field_llr",
        True, {a: results[a]["diff"] for a in results})
    # field LLR finite shapes + readout heads: fit on FIXED base field arrays; flip fold0 y -> fold0 readout exact 0.0
    n5 = 120; folds5 = np.tile(np.arange(5), n5 // 5)
    val_field = np.random.default_rng(7).normal(size=(n5, 27)).astype(np.float32)
    test_field_folds = np.random.default_rng(8).normal(size=(5, 16, 27)).astype(np.float32)
    y5 = (np.random.default_rng(9).random(n5) < 0.35).astype(np.int64)
    cfg_ro = dict(cfg); cfg_ro.update({"wllr_maxiter": 80, "quad_maxiter": 50, "wllr_C": 1.0, "quad_C": 0.01})
    w0, wt0, q0, qt0 = fit_readout_heads(val_field, test_field_folds, y5, folds5, cfg_ro, log=lambda *a: None)
    y5f = y5.copy(); m0 = folds5 == 0; y5f[m0] = 1 - y5f[m0]
    w1, wt1, q1, qt1 = fit_readout_heads(val_field, test_field_folds, y5f, folds5, cfg_ro, log=lambda *a: None)
    dw = float(np.max(np.abs(w0[m0] - w1[m0]))); dq = float(np.max(np.abs(q0[m0] - q1[m0])))
    dwt = float(np.max(np.abs(wt0[0] - wt1[0]))); dqt = float(np.max(np.abs(qt0[0] - qt1[0])))
    assert dw == 0.0 and dq == 0.0 and dwt == 0.0 and dqt == 0.0, (dw, dq, dwt, dqt)
    assert w0.shape == (n5,) and q0.shape == (n5,) and wt0.shape == (5, 16) and qt0.shape == (5, 16)
    assert np.isfinite(w0).all() and np.isfinite(q0).all() and np.isfinite(wt0).all() and np.isfinite(qt0).all()
    chk("2_wllr_27_and_quadonly_351_fixed_field_flip_exact_0.0_all_outputs", True,
        f"d_oof_w={dw} d_oof_q={dq} d_testfold0_w={dwt} d_testfold0_q={dqt}")
    # stage1 tiny serialization/training one epoch smoke (pruned GPTNeo tiny, 16 orig rows)
    seed_all(42); mstage, _ = _build_tiny_model("gptneo")
    class TinyPayload(dict): pass
    tp = {"code_og": code_og[:16], "table": table, "eos": eos}
    out_ck = SELFTEST_DIR / "tiny_stage1_tmp.pt"
    if out_ck.exists(): out_ck.unlink()
    cfg_st = dict(cfg); cfg_st.update({"stage1_epochs": 1, "stage1_batch": 8, "stage1_lr": 5e-5, "stage1_wd": 0.01})
    mstage, hist = train_gptneo_stage1(mstage, tp, device, cfg_st, out_ck, log=lambda *a: None)
    assert out_ck.is_file() and len(hist) == 1 and np.isfinite(hist[0]["ce"])
    out_ck.unlink(missing_ok=True)
    chk("3_stage1_orig5k_serialization_tiny_smoke_finite", True, f"ce={hist[0]['ce']:.4f}")
    # per_fold_z/global_z semantics
    oz = per_fold_z(np.arange(len(y), dtype=np.float64), folds)
    fm = max(abs(float(oz[folds == k].mean())) for k in range(5))
    assert fm < 1e-10 and abs(float(global_z(results["gpt2"]["tr"]).mean())) < 1e-10
    chk("4_canonical_per_fold_z_oof_and_global_z_test", True, f"max_fold_mean={fm:.2e}")
    rep = {"task": "391 selftest", "checks": checks, "n_checks": len(checks), "n_pass": len(checks),
           "n_fail": 0, "selftest": "PASS", "script_sha256": sha_file(__file__),
           "elapsed_seconds": round(time.perf_counter() - t0, 3)}
    atomic_json(SELFTEST_JSON, rep)
    print(f"[391 selftest] ALL {rep['n_pass']}/{rep['n_checks']} PASS elapsed={rep['elapsed_seconds']}s report={SELFTEST_JSON}", flush=True)
    return rep


def run_production(args):
    from transformers import GPT2Config, GPTNeoConfig
    device = torch.device("cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    if str(device).startswith("cuda"):
        _tf32_flags(True)
    out_root = Path(args.out_dir) if args.out_dir else OUT_DEFAULT
    out_root.mkdir(parents=True, exist_ok=True)
    logp = out_root / "logs" / "391.log"; logp.parent.mkdir(parents=True, exist_ok=True)
    def lg(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(logp, "a", encoding="utf-8") as f: f.write(line + "\n")
    cfg = dict(DEFAULT_CFG)
    auto_sb = int(args.score_batch)
    if auto_sb <= 0:
        if str(device).startswith("cuda") and torch.cuda.get_device_properties(0).total_memory >= 24 * 1024 ** 3:
            auto_sb = 1024
        elif str(device).startswith("cuda") and torch.cuda.get_device_properties(0).total_memory >= 20 * 1024 ** 3:
            auto_sb = 512
        else:
            auto_sb = 256
    cfg.update({"stage1_epochs": int(args.stage1_epochs), "stage2_epochs": int(args.stage2_epochs),
                "stage2_batch": int(args.stage2_batch), "stage2_wd": float(args.stage2_wd),
                "k_orders": int(args.k_orders),
                "score_batch_val": auto_sb, "score_batch_test": auto_sb,
                "precision": str(args.precision), "compile": bool(args.compile),
                "score_tf32": bool(args.score_tf32),
                "order_mode": str(args.order_mode), "fixed_order_seed": int(args.fixed_order_seed),
                "stage1_mode": str(args.stage1_mode), "dropout_override": float(args.dropout)})
    payload = np.load(str(PAYLOAD), allow_pickle=False)
    if sha_file(PAYLOAD) != ENCODED_SHA: raise ValueError("payload SHA mismatch")
    y = np.load(str(Y_PATH), allow_pickle=False).astype(np.int64).ravel()
    folds = np.load(str(FOLDS_PATH), allow_pickle=False).astype(np.int64).ravel()
    if len(y) != N_TRAIN or len(folds) != N_TRAIN: raise ValueError("canonical y/folds shape mismatch")
    code_tr = np.asarray(payload["code_tr"], np.int64); code_te = np.asarray(payload["code_te"], np.int64)
    if not bool((code_tr[:, 0] == y).all()):
        raise ValueError("payload code_tr[:,0] != canonical y")
    table = np.asarray(payload["table"], np.int64); eos = int(payload["eos"])
    max_len = compute_max_len([code_tr, code_te], table)
    lg(f"[391] START device={device} max_len={max_len} precision={cfg['precision']} compile={cfg['compile']} score_batch={auto_sb}")
    table_g = torch.tensor(table, dtype=torch.long, device=device)
    codes_tr_t = torch.tensor(code_tr, dtype=torch.long, device=device)
    codes_te_t = torch.tensor(code_te, dtype=torch.long, device=device)
    folds_req = [int(x) for x in str(args.folds).split(",") if x.strip() != ""]
    models = [x.strip() for x in str(args.models).split(",") if x.strip()]
    model_map = {"gptneo125m": HEAD_A, "storyteller1474": HEAD_B, "gpt2medium": HEAD_C, "gpt2large": HEAD_D}
    for m in models:
        if m not in model_map: raise ValueError(f"unknown model {m}")
    for m in models:
        head = model_map[m] + str(args.head_suffix or "")
        head_dir = out_root / head; head_dir.mkdir(parents=True, exist_ok=True)
        if args.assemble_only:
            assemble_model(head_dir, head, y, folds, N_TEST, cfg, log=lg); continue
        s1_mode = str(cfg.get("stage1_mode", "orig5k"))
        if m == "gptneo125m":
            stage1_path = Path(args.stage1_path) if args.stage1_path else (head_dir / ("gptneo_stage1_trans999k_ep1.pt" if s1_mode == "transductive999k" else "gptneo_stage1_orig5k_ep60.pt"))
            model0, base_cfg, minfo = build_gptneo_model(device, args.gptneo_src, payload, stage1_path, cfg, log=lg)
            if not stage1_path.is_file():
                if s1_mode == "transductive999k":
                    lg("[391] training GPT-Neo Stage-1 transductive 999k label-free 1ep")
                    model0, hist1 = train_stage1_transductive_999k(model0, code_tr, code_te, table, eos, device, cfg, stage1_path, log=lg)
                else:
                    lg("[391] training GPT-Neo Stage-1 orig5k replica 60ep")
                    model0, hist1 = train_gptneo_stage1(model0, payload, device, cfg, stage1_path, log=lg)
                minfo["stage1_history"] = hist1
            else:
                lg(f"[391] reusing Stage1 {stage1_path}")
            base_sd = state_dict_cpu(model0); del model0; gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        elif m in ("gpt2medium", "gpt2large"):
            sz = "medium" if m == "gpt2medium" else "large"
            stage1_path = head_dir / (f"gpt2{sz}_stage1_trans999k_ep1.pt" if s1_mode == "transductive999k" else f"gpt2{sz}_stage1_orig5k_ep60.pt")
            src_arg = args.gpt2medium_src if sz == "medium" else args.gpt2large_src
            model0, base_cfg, minfo = build_gpt2_scaled_model(device, src_arg, payload, stage1_path, cfg, size=sz, log=lg)
            if not stage1_path.is_file():
                if s1_mode == "transductive999k":
                    lg(f"[391] training GPT-2 {sz} Stage-1 transductive 999k label-free 1ep")
                    model0, hist1 = train_stage1_transductive_999k(model0, code_tr, code_te, table, eos, device, cfg, stage1_path, log=lg)
                else:
                    lg(f"[391] training GPT-2 {sz} Stage-1 orig5k replica 60ep")
                    model0, hist1 = train_gptneo_stage1(model0, payload, device, cfg, stage1_path, log=lg)
                minfo["stage1_history"] = hist1
            else:
                lg(f"[391] reusing Stage1 {stage1_path}")
            base_sd = state_dict_cpu(model0); del model0; gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        else:
            model0, base_cfg, minfo = build_gpt2_model(device)
            base_sd = state_dict_cpu(model0); del model0; gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        m_cfg = dict(cfg)
        if int(args.score_batch) <= 0:
            if m == "gpt2medium":
                m_cfg["score_batch_val"] = min(int(cfg["score_batch_val"]), 1024)
                m_cfg["score_batch_test"] = min(int(cfg["score_batch_test"]), 1024)
            elif m == "gpt2large":
                m_cfg["score_batch_val"] = min(int(cfg["score_batch_val"]), 512)
                m_cfg["score_batch_test"] = min(int(cfg["score_batch_test"]), 512)
        for fk in folds_req:
            fdir = head_dir / f"fold{fk}"
            if (fdir / "report.json").is_file() and (fdir / "arrays" / "test_field_llr.npy").is_file() and not args.force:
                lg(f"[391] {head} fold{fk} complete; skip")
                continue
            if m == "gptneo125m":
                model, _, _ = build_gptneo_model(device, args.gptneo_src, payload, stage1_path, m_cfg, log=lg)
            elif m in ("gpt2medium", "gpt2large"):
                sz = "medium" if m == "gpt2medium" else "large"
                src_arg = args.gpt2medium_src if sz == "medium" else args.gpt2large_src
                model, _, _ = build_gpt2_scaled_model(device, src_arg, payload, stage1_path, m_cfg, size=sz, log=lg)
            else:
                model, _, _ = build_gpt2_model(device)
            model.load_state_dict(base_sd)
            run_fold_for_model(model, head_dir, head, codes_tr_t, codes_te_t, table_g, eos, y, folds, fk,
                               device, m_cfg, vocab_size=1474, max_len=max_len, log=lg)
            del model; gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        rep = assemble_model(head_dir, head, y, folds, N_TEST, m_cfg, log=lg)
        if rep is not None:
            rep["model_info"] = minfo
            atomic_json(head_dir / "report_391.json", rep)
    lg("[391] requested work complete")


def build_parser():
    ap = argparse.ArgumentParser(description="#391 GPT-Neo-125M + Storyteller GPT-2 1474 K24 field LLR")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--models", default="gptneo125m,storyteller1474")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--gptneo-src", default=None)
    ap.add_argument("--gpt2medium-src", default=None)
    ap.add_argument("--gpt2large-src", default=None)
    ap.add_argument("--stage1-epochs", type=int, default=60)
    ap.add_argument("--stage2-epochs", type=int, default=8)
    ap.add_argument("--stage2-batch", type=int, default=32)
    ap.add_argument("--stage2-wd", type=float, default=0.01)
    ap.add_argument("--dropout", type=float, default=-1.0)
    ap.add_argument("--stage1-path", default=None)
    ap.add_argument("--k-orders", type=int, default=24)
    ap.add_argument("--score-batch", type=int, default=0, help="0=auto (512 on >=20GB VRAM, 256 otherwise)")
    ap.add_argument("--precision", choices=["tf32", "bf16"], default="tf32")
    ap.add_argument("--order-mode", choices=["random", "fixed"], default="random")
    ap.add_argument("--fixed-order-seed", type=int, default=2038)
    ap.add_argument("--stage1-mode", choices=["orig5k", "transductive999k"], default="orig5k")
    ap.add_argument("--head-suffix", default="")
    ap.add_argument("--strict-fp32-scoring", dest="score_tf32", action="store_false", default=True)
    ap.add_argument("--no-compile", dest="compile", action="store_false", default=True)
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
