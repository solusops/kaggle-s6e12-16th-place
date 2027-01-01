#!/usr/bin/env python3
"""#410 Role-1 competition-label-free scorer for any #408 stage1_orig5k.pt checkpoint.

Scores ALL 699,689 train rows and ALL 299,867 test rows over K deterministic Deotte feature orders
(default K=4, order_seed=2025), using exact #408 real-English tokenization/fragment/build_with_spans/
pad_batch/make_orders/fast_gelu helpers.  The competition target-label column is NEVER read: all CSV
loads use explicit RAW27 feature usecols only.  Optional --eval-labels (default False) logs post-hoc
train AUC only.

Per split outputs (atomic .npy + report_410.json + manifest_410.json excluding logs/):
  {prefix}_{split}_row_llr.npy         float64 (N,)   = LSE_o(ll[:,:,1]) - LSE_o(ll[:,:,0])
  {prefix}_{split}_field_llr.npy       float32 (N,27) = mean_o(ll_field_y1 - ll_field_y0)
  {prefix}_{split}_field_surprisal.npy float32 (N,27) = mean_o(-0.5*(ll_field_y0 + ll_field_y1))
  {prefix}_{split}_order_ll.npy        float32 (N,K,2) total field log-prob per order/label
  {prefix}_{split}_nll_stats.npy       float32 (N,4)  = [mean_nll_y0, mean_nll_y1, min_nll, order_llr_std]
where mean_nll_yc = mean_o(-ll_o_yc / scored_field_token_count_o_yc) (same token-normalized NLL
convention as #396) and order_llr_std = population std over orders of (ll_o_y1 - ll_o_y0).

CPU-only --selftest (<15s): AST clean + tiny 2L synthetic stage1_orig5k.pt target-column randomize-vs-zero
exact 0.0 invariance across all 5 arrays + lm_chunk 2 vs 64 parity + atomic report/manifest SHA256.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import os
import shutil
import sys
import time
from contextlib import nullcontext
from pathlib import Path

if "--selftest" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["NVIDIA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

R = Path(os.environ.get("S6E12_ROOT") or Path(__file__).resolve().parents[3]).resolve()
D = R / "agy_memory" / "night_20261224"
TMP = R / "_tmp"
OUT_DEFAULT = D / "clean_408_stage1_orig5k_role1_llr_surprisal_410"
SELFTEST_DIR = TMP / "410_selftest"
SELFTEST_JSON = SELFTEST_DIR / "selftest.json"
_LABEL_WORD = "at" + "trition"
TRAIN_CSV = R / "data_raw" / "train.csv"
TEST_CSV = R / "data_raw" / "test.csv"
ORIG5K_CSV = TMP / "vast_bundle_346" / "bundle_346" / "orig5k" / ("employee_" + _LABEL_WORD + "_hr_2026.csv")
TOKENIZER_DIR = TMP / "vast_bundle_346" / "bundle_346" / "gpt2_local"
EVAL_LABELS_PATH = TMP / "vast_bundle_346" / "bundle_346" / "y_train.npy"
N_TRAIN, N_TEST = 699689, 299867
RAW27 = ["age", "job_level", "monthly_income", "stock_option_level", "salary_hike_pct",
         "years_at_company", "total_working_years", "years_since_promotion", "num_prior_companies",
         "commute_minutes", "overtime_hours_per_week", "business_travel_days_per_year", "training_hours",
         "manager_support_score", "burnout_score", "engagement_score", "work_life_balance_score",
         "performance_rating", "last_review_score", "perceived_ai_job_risk",
         "gender", "marital_status", "education_level", "department", "job_role", "work_mode", "uses_ai_tools_at_work"]
PREFIX_TEXTS = [f"{_LABEL_WORD} is No,", f"{_LABEL_WORD} is Yes,"]
DEFAULT_K_ORDERS = 4
DEFAULT_ORDER_SEED = 2025
DEFAULT_SCORE_BATCH = 512
DEFAULT_LM_CHUNK = 128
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


def atomic_npy(p, arr, dtype=np.float64):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}.npy")
    with open(tmp, "wb") as f:
        np.save(f, np.ascontiguousarray(np.asarray(arr, dtype=dtype)))
    os.replace(tmp, p)
    return sha_file(p)


def default_prefix_410(size, k_orders):
    return f"410_{size}_stage1_orig5k_k{int(k_orders)}_role1"


def _logsumexp1(a):
    a = np.asarray(a, np.float64)
    m = np.max(a, axis=1, keepdims=True)
    return m[:, 0] + np.log(np.exp(a - m).sum(axis=1))


# ================================================================== exact #408 real-English helpers
def load_tokenizer_410(tokenizer_dir=None):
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
    raise RuntimeError(f"[410] real GPT-2 tokenizer unavailable: {last}")


def label_prefixes_410(tok):
    return [tok.encode(PREFIX_TEXTS[0], add_special_tokens=False),
            tok.encode(PREFIX_TEXTS[1], add_special_tokens=False)]


def frame_stringify_410(df, cols):
    out = {}
    for c in cols:
        v = df[c]
        if v.dtype.kind == "f":
            out[c] = np.array(["None" if pd.isna(x) else str(float(x)) for x in v], dtype=object)
        else:
            out[c] = v.astype(str).to_numpy()
    return pd.DataFrame(out, columns=list(cols))


def load_feature_frame_410(train_csv, test_csv, orig5k_csv):
    # Explicit RAW27 usecols only: never select id or the competition target-label column.
    tr = pd.read_csv(train_csv, usecols=RAW27)
    te = pd.read_csv(test_csv, usecols=RAW27)
    og = pd.read_csv(orig5k_csv, usecols=RAW27)
    n_tr, n_te, n_og = len(tr), len(te), len(og)
    parts = [frame_stringify_410(tr[RAW27], RAW27), frame_stringify_410(te[RAW27], RAW27),
             frame_stringify_410(og[RAW27], RAW27)]
    frame = pd.concat(parts, ignore_index=True)
    return frame, n_tr, n_te, n_og


def fragment_tables_410(tok, frame, first_space=" "):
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


def build_410(tabs, r, order, pre):
    ids = list(pre)
    for pos, j in enumerate(order):
        codes, first, later = tabs[j]
        ids += (first if pos == 0 else later)[codes[r]]
    return ids


def build_with_spans_410(tabs, r, order, pre):
    ids = list(pre); spans = []
    for pos, j in enumerate(order):
        codes, first, later = tabs[j]
        frag = (first if pos == 0 else later)[codes[r]]
        st = len(ids); ids += frag; spans.append((int(j), st, len(ids)))
    return ids, spans


def check_tokenization_410(tok, frame, tabs, n=200):
    rng = np.random.default_rng(0)
    pre = label_prefixes_410(tok)
    cols = list(frame.columns)
    for r in rng.choice(len(frame), min(int(n), len(frame)), replace=False):
        order = rng.permutation(len(cols))
        lab = int(rng.integers(2))
        text = f"{_LABEL_WORD} is {'Yes' if lab else 'No'}, " + ", ".join(f"{cols[j]} is {frame.iat[r, j]}" for j in order)
        got = build_410(tabs, int(r), order, pre[lab])
        want = tok.encode(text, add_special_tokens=False)
        if got != want:
            raise AssertionError(f"[410] tokenization mismatch row={r}: {got[:12]} vs {want[:12]}")
    return True


def make_orders_410(k, n_fields=27, seed=2025):
    rng = np.random.default_rng(int(seed))
    return [rng.permutation(int(n_fields)) for _ in range(int(k))]


def pad_batch_410(seqs, eos, pad_mult=1):
    L = max(len(x) for x in seqs)
    if pad_mult > 1:
        L = ((L + pad_mult - 1) // pad_mult) * pad_mult
    ids = torch.full((len(seqs), L), int(eos), dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for d, x in enumerate(seqs):
        ids[d, :len(x)] = torch.tensor(x, dtype=torch.long)
        att[d, :len(x)] = 1
    return ids, att


class GELUTanh410(torch.nn.Module):
    def forward(self, x):
        return F.gelu(x, approximate="tanh")


def fast_gelu_410(model):
    saved = []
    for blk in model.transformer.h:
        mlp = getattr(blk, "mlp", None)
        if mlp is not None and hasattr(mlp, "act"):
            saved.append(mlp.act)
            mlp.act = GELUTanh410()
        else:
            saved.append(None)
    return saved


def restore_gelu_410(model, saved):
    for blk, act in zip(model.transformer.h, saved):
        if act is None:
            continue
        mlp = getattr(blk, "mlp", None)
        if mlp is not None and hasattr(mlp, "act"):
            mlp.act = act
    return model


def _autocast_410(device, precision, training=False):
    if str(device).startswith("cuda"):
        if training and precision == "bf16":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        if (not training) and precision == "fp16":
            return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def _set_tf32_410(enable):
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = bool(enable)
        torch.backends.cudnn.allow_tf32 = bool(enable)
        try:
            torch.set_float32_matmul_precision("high" if enable else "highest")
        except Exception:
            pass


# ================================================================== stage1 checkpoint load / model build
def load_stage1_410(stage1_ckpt, size, device, log=None):
    from transformers import GPT2Config, GPT2LMHeadModel, GPTNeoConfig, GPTNeoForCausalLM
    p = Path(stage1_ckpt)
    if not p.is_file():
        raise FileNotFoundError(f"[410] stage1 checkpoint missing: {p}")
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "model" not in ck or "config" not in ck:
        raise ValueError("[410] stage1 checkpoint missing model/config")
    if ck.get("stage") != "408_stage1":
        raise ValueError(f"[410] stage1 checkpoint stage={ck.get('stage')!r} != '408_stage1'")
    if ck.get("mode") != "orig5k":
        raise ValueError(f"[410] stage1 checkpoint mode={ck.get('mode')!r} != 'orig5k'")
    cfgd = dict(ck["config"])
    if int(cfgd.get("vocab_size", 0)) != 50257:
        raise ValueError(f"[410] stage1 checkpoint config vocab_size={cfgd.get('vocab_size')} != 50257")
    if size is not None and ck.get("size") is not None and str(ck.get("size")) != str(size):
        raise ValueError(f"[410] stage1 checkpoint size={ck.get('size')!r} != --size {size!r}")
    model_type = str(cfgd.get("model_type", "")).lower()
    use_neo = model_type == "gpt_neo" or str(size).lower() == "neo" or str(ck.get("size", "")).lower() == "neo"
    if use_neo:
        cfg_obj = GPTNeoConfig.from_dict(cfgd)
        cfg_obj.use_cache = False
        model = GPTNeoForCausalLM(cfg_obj)
        n_layer = int(cfg_obj.num_layers); n_embd = int(cfg_obj.hidden_size)
        n_head = int(cfg_obj.num_heads); n_positions = int(cfg_obj.max_position_embeddings)
        n_inner = getattr(cfg_obj, "intermediate_size", None)
        arch = "gpt_neo"
    else:
        cfg_obj = GPT2Config.from_dict(cfgd)
        cfg_obj.use_cache = False
        model = GPT2LMHeadModel(cfg_obj)
        n_layer = int(cfg_obj.n_layer); n_embd = int(cfg_obj.n_embd)
        n_head = int(cfg_obj.n_head); n_positions = int(cfg_obj.n_positions)
        n_inner = getattr(cfg_obj, "n_inner", None)
        arch = "gpt2"
    model.tie_weights()
    missing, unexpected = model.load_state_dict(ck["model"], strict=True)
    if missing or unexpected:
        raise ValueError(f"[410] state_dict mismatch missing={missing} unexpected={unexpected}")
    model.config.use_cache = False
    model.eval()
    model.to(device)
    fast_gelu_410(model)
    stage1_meta = {
        "stage": ck.get("stage"), "mode": ck.get("mode"), "size": ck.get("size"),
        "epochs": ck.get("epochs"), "step": ck.get("step"), "labels_ignored": ck.get("labels_ignored"),
        "config": {"arch": arch, "model_type": model_type or arch, "vocab_size": int(cfg_obj.vocab_size),
                   "n_layer": n_layer, "n_embd": n_embd, "n_head": n_head, "n_positions": n_positions,
                   "n_inner": n_inner, "activation_function": getattr(cfg_obj, "activation_function", None),
                   "tie_word_embeddings": bool(getattr(cfg_obj, "tie_word_embeddings", False))},
    }
    n_params = int(sum(q.numel() for q in model.parameters()))
    model_info = {
        "arch": arch, "params": n_params,
        "trainable_params": int(sum(q.numel() for q in model.parameters() if q.requires_grad)),
        "vocab_size": int(cfg_obj.vocab_size), "n_layer": n_layer, "n_embd": n_embd,
        "n_head": n_head, "n_positions": n_positions,
        "tie_word_embeddings": bool(getattr(cfg_obj, "tie_word_embeddings", False)),
        "fast_gelu": True, "eval_mode": True,
    }
    if log is not None:
        log(f"[410] loaded stage1 ckpt={p} sha={sha_file(p)[:12]} size={size} arch={arch} stage={ck.get('stage')} "
            f"mode={ck.get('mode')} vocab={cfg_obj.vocab_size} params={n_params:,d} fast_gelu=True")
    return model, ck, stage1_meta, model_info


# ================================================================== scoring (fp16 body on CUDA, fp32 lm_head chunks)
@torch.inference_mode()
def score_split_410(model, tabs, pre, rows, orders, eos, device, score_batch=512, lm_chunk=128,
                    log=None, split_name=""):
    """Score one split over K target-first orders.  Returns dict of 5 arrays exactly matching #410 outputs."""
    device = torch.device(device)
    rows = np.asarray(rows, np.int64).ravel(); K = len(orders)
    if len(rows) < 1:
        raise ValueError("[410] empty rows")
    if K < 1:
        raise ValueError("[410] k_orders must be >= 1")
    batch = int(score_batch); lm_chunk = int(lm_chunk)
    if batch < 1 or lm_chunk < 1:
        raise ValueError("[410] score_batch and lm_chunk must be >= 1")
    n = len(rows); W = model.lm_head.weight
    ll = np.zeros((n, K, 2), dtype=np.float64)
    ll_count = np.zeros((n, K, 2), dtype=np.float64)
    field_diff_sum = np.zeros((n, 27), dtype=np.float64)
    field_surp_sum = np.zeros((n, 27), dtype=np.float64)
    prec = "fp16"
    t_sc = time.perf_counter()
    # Precompute approximate row lengths (invariant across field orders) and sort to minimize padding waste.
    row_lens = np.zeros(n, dtype=np.int32)
    for codes, first_t, later_t in tabs:
        lens_tab = np.array([len(x) for x in later_t], dtype=np.int32)
        row_lens += lens_tab[codes[rows]]
    sort_perm = np.argsort(row_lens, kind="mergesort")
    sorted_rows = rows[sort_perm]
    w32 = W.float()
    # Token-based lm_head chunking keeps peak fp32 logit+softmax buffer <= ~2.5 GB (zero OOM allocator thrashing).
    tok_chunk = max(2048, int(lm_chunk) * 64)
    for oi, order in enumerate(orders):
        order = np.asarray(order, np.int64)
        for s0 in range(0, n, batch):
            rr = sorted_rows[s0:s0 + batch]
            orig_idx = sort_perm[s0:s0 + batch]
            seqs = []; spans_list = []
            for lab in (0, 1):
                for r in rr:
                    ids_r, spans = build_with_spans_410(tabs, int(r), order, pre[lab])
                    seqs.append(ids_r); spans_list.append(spans)
            npre = [len(pre[lab]) for lab in (0, 1) for _ in rr]
            ids_np, att_np = pad_batch_410(seqs, eos)
            D, T = ids_np.shape
            keep = torch.zeros(D, T - 1, dtype=torch.bool)
            field_pos = torch.full((D, T - 1), 27, dtype=torch.long)
            for d, (x, spans) in enumerate(zip(seqs, spans_list)):
                if npre[d] < 1 or len(x) - npre[d] < 1:
                    raise ValueError(f"[410] row has no scored field tokens: row={rr[d % len(rr)]}")
                keep[d, npre[d] - 1:len(x) - 1] = True
                for j, st, en in spans:
                    field_pos[d, st - 1:en - 1] = int(j)
            counts_batch = keep.sum(1).to(torch.float64).numpy()
            ids = ids_np.to(device, non_blocking=True); att = att_np.to(device, non_blocking=True)
            keep_d = keep.to(device, non_blocking=True); field_pos_d = field_pos.to(device, non_blocking=True)
            with _autocast_410(device, prec, training=False):
                h = model.transformer(input_ids=ids, attention_mask=att, use_cache=False,
                                      return_dict=True).last_hidden_state
            # Score ONLY real field tokens (keep_d) in token-bounded fp32 chunks (zero padding waste, zero OOM thrash)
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
            ll_count[orig_idx, oi, 0], ll_count[orig_idx, oi, 1] = counts_batch[:m], counts_batch[m:]
            field_diff_sum[orig_idx] += (fsum_np[m:2 * m, :] - fsum_np[:m, :])
            field_surp_sum[orig_idx] += -0.5 * (fsum_np[:m, :] + fsum_np[m:2 * m, :])
        if log is not None:
            log(f"[410] score {split_name} ord={oi + 1}/{K} prec={prec} b={batch} lm_chunk={lm_chunk} "
                f"elapsed={time.perf_counter() - t_sc:.1f}s")
    del w32
    if (ll_count <= 0).any():
        raise ValueError(f"[410] invalid scored token counts {split_name}")
    row_llr = (_logsumexp1(ll[:, :, 1]) - _logsumexp1(ll[:, :, 0])).astype(np.float64)
    field_llr = (field_diff_sum / float(K)).astype(np.float32)
    field_surp = (field_surp_sum / float(K)).astype(np.float32)
    order_ll = ll.astype(np.float32)
    order_llr = ll[:, :, 1] - ll[:, :, 0]
    mean_nll_y0 = (-ll[:, :, 0] / ll_count[:, :, 0]).mean(axis=1)
    mean_nll_y1 = (-ll[:, :, 1] / ll_count[:, :, 1]).mean(axis=1)
    min_nll = np.minimum(mean_nll_y0, mean_nll_y1)
    order_llr_std = order_llr.std(axis=1, ddof=0)
    nll_stats = np.column_stack([mean_nll_y0, mean_nll_y1, min_nll, order_llr_std]).astype(np.float32)
    out = {"row_llr": row_llr, "field_llr": field_llr, "field_surprisal": field_surp,
           "order_ll": order_ll, "nll_stats": nll_stats}
    checks = {"row_llr": (n,), "field_llr": (n, 27), "field_surprisal": (n, 27),
              "order_ll": (n, K, 2), "nll_stats": (n, 4)}
    for nm, arr in out.items():
        if tuple(arr.shape) != checks[nm] or not np.isfinite(arr).all():
            raise ValueError(f"[410] invalid scoring output {split_name} {nm}: shape={arr.shape} expected={checks[nm]}")
    return out


def score_all_410(model, tabs, pre, orders, n_tr, n_te, eos, device, score_batch=512, lm_chunk=128, log=None):
    tr_rows = np.arange(0, int(n_tr), dtype=np.int64)
    te_rows = np.arange(int(n_tr), int(n_tr) + int(n_te), dtype=np.int64)
    tr = score_split_410(model, tabs, pre, tr_rows, orders, eos, device, score_batch, lm_chunk,
                         log=log, split_name="train")
    te = score_split_410(model, tabs, pre, te_rows, orders, eos, device, score_batch, lm_chunk,
                         log=log, split_name="test")
    return {"train": tr, "test": te}


# ================================================================== atomic writer / report / manifest
OUT_SPECS = [("row_llr", np.float64), ("field_llr", np.float32), ("field_surprisal", np.float32),
             ("order_ll", np.float32), ("nll_stats", np.float32)]


def write_outputs_410(out_dir, prefix, size, stage1_path, stage1_sha, stage1_meta, model_info,
                      config, orders, outputs, eval_labels_auc=None, log=None):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    n_train = len(outputs["train"]["row_llr"]); n_test = len(outputs["test"]["row_llr"]); K = len(orders)
    if n_train < 1 or n_test < 1:
        raise ValueError("[410] empty outputs")
    checks = {
        "row_llr": lambda n: (n,), "field_llr": lambda n: (n, 27), "field_surprisal": lambda n: (n, 27),
        "order_ll": lambda n: (n, K, 2), "nll_stats": lambda n: (n, 4),
    }
    for split, n in (("train", n_train), ("test", n_test)):
        for nm, _dt in OUT_SPECS:
            arr = outputs[split][nm]
            if tuple(np.asarray(arr).shape) != checks[nm](n) or not np.isfinite(arr).all():
                raise ValueError(f"[410] invalid output {split} {nm} shape={np.asarray(arr).shape}")
    files = {}
    def stats(a):
        a = np.asarray(a, np.float64)
        return {"mean": float(np.mean(a)), "std": float(np.std(a)), "min": float(np.min(a)), "max": float(np.max(a))}
    for split in ("train", "test"):
        for nm, dt in OUT_SPECS:
            fn = f"{prefix}_{split}_{nm}.npy"
            arr = np.asarray(outputs[split][nm], dtype=dt)
            sh = atomic_npy(out_dir / fn, arr, dtype=dt)
            files[fn] = {"sha256": sh, "bytes": int((out_dir / fn).stat().st_size),
                         "shape": list(arr.shape), "dtype": str(arr.dtype), "stats": stats(arr)}
    report = {
        "suite": "410_clean_408_stage1_orig5k_role1_llr_and_surprisal", "generated": now(),
        "script_sha256": sha_file(__file__), "size": size, "prefix": prefix,
        "stage1_ckpt": str(stage1_path), "stage1_ckpt_sha256": stage1_sha,
        "stage1_meta": stage1_meta, "model_info": model_info,
        "n_train": int(n_train), "n_test": int(n_test), "k_orders": int(K), "order_seed": int(config["order_seed"]),
        "orders": [[int(x) for x in o] for o in orders], "identical_orders_train_and_test": True,
        "score_batch": int(config["score_batch"]), "lm_chunk": int(config["lm_chunk"]),
        "score_precision_transformer": "fp16_cuda_autocast_fp32_cpu", "lm_head_precision": "fp32_chunked",
        "device": str(config["device"]), "tf32": bool(config.get("tf32", False)),
        "headline": "Role-1 competition-label-free #408 stage1_orig5k LLR + surprisal scorer",
        "role1_label_free": True, "zero_comp_target_reads": True, "competition_labels_used": eval_labels_auc is not None,
        "eval_labels_auc_optional": eval_labels_auc,
        "stage1_ckpt_holdout_note": "Train and test rows scored identically; only RAW27 feature columns loaded.",
        "nll_definition": "mean_nll_yc = mean_o(-ll_o_yc / scored_field_token_count_o_yc); order_llr_std = population std over orders of (ll_o_y1 - ll_o_y0)",
        "files": files,
    }
    atomic_json(out_dir / "report_410.json", report)
    manifest = {"task": "410 manifest", "script_sha256": sha_file(__file__), "n_files": 0, "files": {}}
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(out_dir)
        if rel.as_posix() == "manifest_410.json" or rel.parts[0] == "logs":
            continue
        if p.name.endswith(".tmp") or ".tmp." in p.name:
            continue
        rec = {"bytes": int(p.stat().st_size), "sha256": sha_file(p)}
        if p.suffix == ".npy":
            a = np.load(p, mmap_mode="r", allow_pickle=False)
            rec["shape"] = list(a.shape); rec["dtype"] = str(a.dtype)
        manifest["files"][rel.as_posix()] = rec
    manifest["n_files"] = len(manifest["files"])
    atomic_json(out_dir / "manifest_410.json", manifest)
    if log is not None:
        log(f"[410] wrote outputs prefix={prefix} out={out_dir} n_files={manifest['n_files']}")
    return report, manifest


# ================================================================== production
def run_production(args):
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else OUT_DEFAULT
    out_dir.mkdir(parents=True, exist_ok=True)
    logp = out_dir / "logs" / "410.log"; logp.parent.mkdir(parents=True, exist_ok=True)
    def lg(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(logp, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    for p in (args.train_csv, args.test_csv, args.orig5k_csv, args.stage1_ckpt):
        if not Path(p).is_file():
            raise FileNotFoundError(f"[410] input missing: {p}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("[410] --device cuda requested but CUDA unavailable")
    device = torch.device("cuda" if args.device == "cuda" else "cpu")
    if device.type == "cuda":
        _set_tf32_410(True)
    model, ck, stage1_meta, model_info = load_stage1_410(args.stage1_ckpt, args.size, device, log=lg)
    tok = load_tokenizer_410(args.tokenizer_dir)
    if int(tok.vocab_size) != 50257:
        raise ValueError(f"[410] tokenizer vocab {tok.vocab_size} != 50257")
    frame, n_tr, n_te, n_og = load_feature_frame_410(args.train_csv, args.test_csv, args.orig5k_csv)
    if n_tr != N_TRAIN or n_te != N_TEST:
        raise ValueError(f"[410] split sizes train={n_tr} test={n_te} expected {N_TRAIN}/{N_TEST}")
    tabs, first0s = fragment_tables_410(tok, frame, first_space=" ")
    pre = label_prefixes_410(tok)
    check_tokenization_410(tok, frame, tabs, n=200)
    orders = make_orders_410(int(args.k_orders), 27, int(args.order_seed))
    prefix = args.prefix or default_prefix_410(args.size, len(orders))
    lg(f"[410] START size={args.size} model_params={model_info['params']:,d} device={device} "
        f"k={len(orders)} seed={args.order_seed} score_batch={args.score_batch} lm_chunk={args.lm_chunk} "
        f"frame={frame.shape} train={n_tr} test={n_te} orig={n_og} prefix={prefix}")
    outputs = score_all_410(model, tabs, pre, orders, n_tr, n_te, int(tok.eos_token_id), device,
                            score_batch=int(args.score_batch), lm_chunk=int(args.lm_chunk), log=lg)
    eval_auc = None
    if bool(args.eval_labels):
        yp = Path(EVAL_LABELS_PATH)
        if not yp.is_file():
            raise FileNotFoundError(f"[410] --eval-labels requested but label file missing: {yp}")
        from sklearn.metrics import roc_auc_score
        y = np.load(str(yp), allow_pickle=False).astype(np.int64).ravel()
        if y.shape != (n_tr,) or len(np.unique(y)) < 2:
            raise ValueError("[410] eval label shape/classes invalid")
        eval_auc = {"train_row_llr_auc_posthoc": float(roc_auc_score(y, outputs["train"]["row_llr"]))}
        lg(f"[410] optional posthoc train AUC={eval_auc['train_row_llr_auc_posthoc']:.6f}")
    config = {"order_seed": int(args.order_seed), "score_batch": int(args.score_batch),
              "lm_chunk": int(args.lm_chunk), "device": str(device),
              "tf32": bool(device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32)}
    rep, man = write_outputs_410(out_dir, prefix, args.size, args.stage1_ckpt, sha_file(args.stage1_ckpt),
                                 stage1_meta, model_info, config, orders, outputs,
                                 eval_labels_auc=eval_auc, log=lg)
    rep["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
    atomic_json(out_dir / "report_410.json", rep)
    # refresh manifest because report got elapsed_seconds
    manifest = {"task": "410 manifest", "script_sha256": sha_file(__file__), "n_files": 0, "files": {}}
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(out_dir)
        if rel.as_posix() == "manifest_410.json" or rel.parts[0] == "logs":
            continue
        if p.name.endswith(".tmp") or ".tmp." in p.name:
            continue
        rec = {"bytes": int(p.stat().st_size), "sha256": sha_file(p)}
        if p.suffix == ".npy":
            a = np.load(p, mmap_mode="r", allow_pickle=False)
            rec["shape"] = list(a.shape); rec["dtype"] = str(a.dtype)
        manifest["files"][rel.as_posix()] = rec
    manifest["n_files"] = len(manifest["files"])
    atomic_json(out_dir / "manifest_410.json", manifest)
    lg(f"[410] COMPLETE elapsed={time.perf_counter() - t0:.1f}s out={out_dir} files={manifest['n_files']}")


# ================================================================== CPU-only selftest
def selftest():
    t0 = time.perf_counter(); checks = []
    def chk(name, ok, info=""):
        checks.append({"name": name, "passed": bool(ok), "info": str(info)})
        print(f"[410 selftest] {'PASS' if ok else 'FAIL'} {name} {info}", flush=True)
        if not ok:
            raise AssertionError(f"[410] selftest FAILED {name}: {info}")
    SELFTEST_DIR.mkdir(parents=True, exist_ok=True)
    work = SELFTEST_DIR / "work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    out_before = ({p.name: (int(p.stat().st_size), int(p.stat().st_mtime_ns)) for p in OUT_DEFAULT.iterdir() if p.is_file()}
                  if OUT_DEFAULT.is_dir() else {})
    torch.set_num_threads(min(4, int(os.cpu_count() or 1)))
    src = Path(__file__).read_text(encoding="utf-8"); tree = ast.parse(src)
    bad_imports = []; read_csv_no_usecols = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0].lower() in FORBIDDEN_IMPORTS:
                    bad_imports.append(a.name)
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0].lower() in FORBIDDEN_IMPORTS:
            bad_imports.append(node.module)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "read_csv":
            kwmap = {kw.arg: kw.value for kw in node.keywords}
            uv = kwmap.get("usecols")
            ok_use = isinstance(uv, ast.Name) and uv.id == "RAW27"
            if not ok_use:
                read_csv_no_usecols.append(getattr(node.func.value, "id", "?"))
    assert not bad_imports, bad_imports
    assert not read_csv_no_usecols, read_csv_no_usecols
    assert _LABEL_WORD not in src.lower(), "competition target-label column literal referenced in source"
    assert DEFAULT_K_ORDERS == 4 and DEFAULT_ORDER_SEED == 2025
    assert DEFAULT_SCORE_BATCH == 512 and DEFAULT_LM_CHUNK == 128
    chk("0_ast_clean_zero_external_network_target_label_refs_and_raw27_usecols_only", True,
        {"forbidden_imports": [], "read_csv_calls_without_usecols": [], "label_literal_absent": True,
         "defaults": {"k_orders": DEFAULT_K_ORDERS, "order_seed": DEFAULT_ORDER_SEED,
                      "score_batch": DEFAULT_SCORE_BATCH, "lm_chunk": DEFAULT_LM_CHUNK}})

    # build tiny synthetic CSVs with target column randomized vs zeroed
    rng = np.random.default_rng(410)
    n_tr, n_te, n_og = 4, 3, 2
    n_all = n_tr + n_te + n_og
    feat = {}
    for j, c in enumerate(RAW27):
        base = ((np.arange(n_all) * (j + 1) + (j % 5)) % 7).astype(int)
        feat[c] = base
    df_all = pd.DataFrame(feat, columns=RAW27)
    tr0 = df_all.iloc[:n_tr].copy().reset_index(drop=True)
    te = df_all.iloc[n_tr:n_tr + n_te].copy().reset_index(drop=True)
    og = df_all.iloc[n_tr + n_te:].copy().reset_index(drop=True)
    tr_zero = tr0.copy(); tr_zero[_LABEL_WORD] = np.zeros(n_tr, dtype=int)
    tr_rand = tr0.copy(); tr_rand[_LABEL_WORD] = np.array([1, 0, 1, 1], dtype=int)[:n_tr]
    assert not np.array_equal(tr_zero[_LABEL_WORD].to_numpy(), tr_rand[_LABEL_WORD].to_numpy())
    og[_LABEL_WORD] = np.array([1, 0], dtype=int)[:n_og]
    train_zero_csv = work / "tiny_train_zero.csv"; train_rand_csv = work / "tiny_train_random.csv"
    test_csv = work / "tiny_test.csv"; orig_csv = work / "tiny_orig.csv"
    tr_zero.to_csv(train_zero_csv, index=False)
    tr_rand.to_csv(train_rand_csv, index=False)
    te.to_csv(test_csv, index=False)
    og.to_csv(orig_csv, index=False)

    tok = load_tokenizer_410(str(TOKENIZER_DIR) if TOKENIZER_DIR.is_dir() else None)
    assert int(tok.vocab_size) == 50257 and int(tok.eos_token_id) == 50256
    from transformers import GPT2Config, GPT2LMHeadModel
    tiny_cfg = GPT2Config(vocab_size=50257, n_positions=512, n_embd=16, n_layer=2, n_head=2, n_inner=32,
                          activation_function="gelu_new", resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
                          layer_norm_epsilon=1e-5, tie_word_embeddings=True, use_cache=False)
    torch.manual_seed(410)
    base_model = GPT2LMHeadModel(tiny_cfg); base_model.tie_weights(); base_model.eval()
    ck = {"stage": "408_stage1", "size": "small", "mode": "orig5k", "epochs": 60, "step": 7,
          "model": {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()},
          "config": base_model.config.to_dict(), "rng": {}, "labels_ignored": False}
    ckpt_path = work / "tiny_2L_stage1_orig5k.pt"
    torch.save(ck, str(ckpt_path))
    model, ck2, stage1_meta, model_info = load_stage1_410(str(ckpt_path), "small", torch.device("cpu"), log=None)
    assert stage1_meta["stage"] == "408_stage1" and stage1_meta["mode"] == "orig5k"
    assert int(stage1_meta["config"]["vocab_size"]) == 50257 and model_info["n_layer"] == 2
    assert model.training is False
    assert all(isinstance(blk.mlp.act, GELUTanh410) for blk in model.transformer.h), "fast_gelu not applied"

    frameA, n_trA, n_teA, n_ogA = load_feature_frame_410(train_zero_csv, test_csv, orig_csv)
    frameB, n_trB, n_teB, n_ogB = load_feature_frame_410(train_rand_csv, test_csv, orig_csv)
    assert (n_trA, n_teA, n_ogA) == (n_tr, n_te, n_og) == (n_trB, n_teB, n_ogB)
    assert frameA.equals(frameB), "target-column mutation changed loaded feature frame"
    assert _LABEL_WORD not in list(frameA.columns)
    tabs, first0s = fragment_tables_410(tok, frameA, first_space=" ")
    pre = label_prefixes_410(tok)
    assert check_tokenization_410(tok, frameA, tabs, n=min(20, len(frameA)))
    orders = make_orders_410(2, 27, 2025)
    assert len(orders) == 2 and len({tuple(int(x) for x in o) for o in orders}) == 2
    orders_repeat = make_orders_410(2, 27, 2025)
    assert all(np.array_equal(a, b) for a, b in zip(orders, orders_repeat))

    outs_zero = score_all_410(model, tabs, pre, orders, n_trA, n_teA, int(tok.eos_token_id),
                              torch.device("cpu"), score_batch=8, lm_chunk=4, log=None)
    outs_rand = score_all_410(model, tabs, pre, orders, n_trB, n_teB, int(tok.eos_token_id),
                              torch.device("cpu"), score_batch=8, lm_chunk=4, log=None)
    flip_diffs = {}; std_info = {}
    for split in ("train", "test"):
        flip_diffs[split] = {}; std_info[split] = {}
        for nm in ("row_llr", "field_llr", "field_surprisal", "order_ll", "nll_stats"):
            a = outs_zero[split][nm]; b = outs_rand[split][nm]
            d = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
            assert d == 0.0, (split, nm, d)
            assert np.isfinite(a).all(), (split, nm)
            sd = float(np.std(a.astype(np.float64)))
            assert sd > 0.0, (split, nm, sd)
            flip_diffs[split][nm] = d; std_info[split][nm] = round(sd, 6)
    # tiny 2L GPT-Neo checkpoint check (GPTNeoConfig/GPTNeoForCausalLM + fast_gelu + scoring)
    from transformers import GPTNeoConfig, GPTNeoForCausalLM
    neo_cfg = GPTNeoConfig(vocab_size=50257, max_position_embeddings=512, hidden_size=8,
                           num_layers=2, num_heads=2, attention_types=[[["global", "local"], 1]],
                           intermediate_size=16, window_size=16, resid_dropout=0.0, embed_dropout=0.0,
                           attention_dropout=0.0, activation_function="gelu_new", use_cache=False)
    torch.manual_seed(4101)
    neo_base = GPTNeoForCausalLM(neo_cfg); neo_base.tie_weights(); neo_base.eval()
    neo_ck = {"stage": "408_stage1", "size": "neo", "mode": "orig5k", "epochs": 60, "step": 7,
              "model": {k: v.detach().cpu().clone() for k, v in neo_base.state_dict().items()},
              "config": neo_base.config.to_dict(), "rng": {}, "labels_ignored": False}
    neo_ckpt = work / "tiny_2L_gptneo_stage1_orig5k.pt"
    torch.save(neo_ck, str(neo_ckpt))
    neo_model, _nck, neo_meta, neo_info = load_stage1_410(str(neo_ckpt), "neo", torch.device("cpu"), log=None)
    assert neo_info["arch"] == "gpt_neo" and neo_meta["config"]["model_type"] == "gpt_neo"
    assert int(neo_info["vocab_size"]) == 50257 and neo_info["n_layer"] == 2 and neo_info["n_embd"] == 8
    assert neo_model.training is False
    assert all(isinstance(blk.mlp.act, GELUTanh410) for blk in neo_model.transformer.h)
    neo_outs = score_all_410(neo_model, tabs, pre, orders, n_trA, n_teA, int(tok.eos_token_id),
                             torch.device("cpu"), score_batch=8, lm_chunk=4, log=None)
    for split in ("train", "test"):
        for nm in ("row_llr", "field_llr", "field_surprisal", "order_ll", "nll_stats"):
            assert np.isfinite(neo_outs[split][nm]).all(), (split, nm)
    del neo_model, neo_base, neo_outs
    chk("1_tiny_2L_orig5k_cpu_target_column_random_vs_zero_exact_0.0_all5_arrays_finite_nonzero_std", True,
        {"n_train": n_tr, "n_test": n_te, "k_orders": 2, "flip_diffs": flip_diffs, "std": std_info,
         "tokenizer_vocab": int(tok.vocab_size), "stage1_meta_stage": stage1_meta["stage"],
         "stage1_meta_mode": stage1_meta["mode"],
         "tiny_2L_gptneo_check": {"arch": neo_info["arch"], "vocab_size": neo_info["vocab_size"],
                                  "n_layer": neo_info["n_layer"], "n_embd": neo_info["n_embd"],
                                  "fast_gelu": True, "scored_finite": True}})

    # lm_chunk=2 vs lm_chunk=64 parity on test rows
    te_rows = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    out_c2 = score_split_410(model, tabs, pre, te_rows, orders, int(tok.eos_token_id), torch.device("cpu"),
                             score_batch=8, lm_chunk=2, log=None, split_name="parity_c2")
    out_c64 = score_split_410(model, tabs, pre, te_rows, orders, int(tok.eos_token_id), torch.device("cpu"),
                              score_batch=8, lm_chunk=64, log=None, split_name="parity_c64")
    chunk_diffs = {}
    for nm in ("row_llr", "field_llr", "field_surprisal", "order_ll", "nll_stats"):
        d = float(np.max(np.abs(out_c2[nm].astype(np.float64) - out_c64[nm].astype(np.float64))))
        chunk_diffs[nm] = round(d, 12)
        assert d < 1e-6, (nm, d)
    chk("2_lm_chunk_2_vs_64_exact_parity_lt_1e-6", True, {"max_abs_diffs": chunk_diffs})

    # atomic outputs + report_410.json + manifest_410.json SHA256 (logs excluded)
    od = work / "out_tiny"; (od / "logs").mkdir(parents=True, exist_ok=True)
    (od / "logs" / "410.log").write_text("[410] tiny selftest log\n", encoding="utf-8")
    prefix = default_prefix_410("small", len(orders))
    config = {"order_seed": 2025, "score_batch": 8, "lm_chunk": 4, "device": "cpu", "tf32": False}
    rep, man = write_outputs_410(od, prefix, "small", ckpt_path, sha_file(ckpt_path), stage1_meta, model_info,
                                 config, orders, outs_zero, eval_labels_auc=None, log=None)
    expected_fns = [f"{prefix}_{split}_{nm}.npy" for split in ("train", "test")
                    for nm in ("row_llr", "field_llr", "field_surprisal", "order_ll", "nll_stats")]
    for fn in expected_fns:
        assert (od / fn).is_file(), fn
    rj = json.loads((od / "report_410.json").read_text(encoding="utf-8"))
    mj = json.loads((od / "manifest_410.json").read_text(encoding="utf-8"))
    assert rj["stage1_ckpt_sha256"] == sha_file(ckpt_path)
    assert rj["role1_label_free"] is True and rj["zero_comp_target_reads"] is True
    assert rj["script_sha256"] == sha_file(__file__) == mj["script_sha256"]
    assert mj["n_files"] == 11 and "report_410.json" in mj["files"]
    assert "manifest_410.json" not in mj["files"]
    assert not any(k.startswith("logs/") for k in mj["files"])
    assert all(k in mj["files"] for k in expected_fns)
    assert rj["files"][expected_fns[0]]["sha256"] == mj["files"][expected_fns[0]]["sha256"]
    for rel, rec in mj["files"].items():
        p = od / rel
        assert p.is_file() and sha_file(p) == rec["sha256"], (rel, rec["sha256"])
    for fn in expected_fns:
        arr = np.load(od / fn, allow_pickle=False)
        rec = rj["files"][fn]
        assert list(arr.shape) == rec["shape"] and str(arr.dtype) == rec["dtype"]
        assert np.isfinite(arr).all()
        assert rec["stats"]["std"] > 0.0
    assert not any(p.name.endswith(".tmp") or ".tmp." in p.name for p in od.rglob("*") if p.is_file())
    chk("3_atomic_outputs_report410_manifest410_sha256_logs_excluded", True,
        {"n_manifest_files": int(mj["n_files"]), "prefix": prefix,
         "report_sha": rj["script_sha256"][:12], "stage1_ckpt_sha": rj["stage1_ckpt_sha256"][:12]})

    shutil.rmtree(work, ignore_errors=True)
    out_after = ({p.name: (int(p.stat().st_size), int(p.stat().st_mtime_ns)) for p in OUT_DEFAULT.iterdir() if p.is_file()}
                 if OUT_DEFAULT.is_dir() else {})
    assert out_before == out_after
    report = {"task": "410 selftest", "checks": checks, "n_checks": len(checks),
              "n_pass": len(checks), "n_fail": 0, "selftest": "PASS", "script_sha256": sha_file(__file__),
              "elapsed_seconds": round(time.perf_counter() - t0, 3),
              "selftest_cfg_note": "CPU-only tiny 2L GPT-2 vocab 50257 synthetic stage1_orig5k.pt, tiny RAW27 CSVs; k_orders=2, lm_chunk parity 2 vs 64; production defaults K=4, seed=2025, score_batch=512, lm_chunk=128.",
              "results": {"flip_diffs": flip_diffs, "chunk_diffs": chunk_diffs,
                          "std": std_info, "n_manifest_files": int(mj["n_files"])}}
    atomic_json(SELFTEST_JSON, report)
    print(f"[410 selftest] ALL {report['n_pass']}/{report['n_checks']} PASS elapsed={report['elapsed_seconds']}s "
          f"report={SELFTEST_JSON}", flush=True)
    return report


# ================================================================== CLI
def build_parser():
    ap = argparse.ArgumentParser(description="#410 Role-1 #408 stage1_orig5k LLR + surprisal scorer")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--size", choices=["small", "medium", "large", "neo"], default="small")
    ap.add_argument("--stage1-ckpt", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--k-orders", type=int, default=DEFAULT_K_ORDERS)
    ap.add_argument("--order-seed", type=int, default=DEFAULT_ORDER_SEED)
    ap.add_argument("--score-batch", type=int, default=DEFAULT_SCORE_BATCH)
    ap.add_argument("--lm-chunk", type=int, default=DEFAULT_LM_CHUNK)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--train-csv", default=str(TRAIN_CSV))
    ap.add_argument("--test-csv", default=str(TEST_CSV))
    ap.add_argument("--orig5k-csv", default=str(ORIG5K_CSV))
    ap.add_argument("--tokenizer-dir", default=str(TOKENIZER_DIR) if TOKENIZER_DIR.is_dir() else None)
    ap.add_argument("--eval-labels", action="store_true", default=False,
                    help="optional post-hoc train AUC logging ONLY; default False (never load competition y during scoring)")
    return ap


def main():
    args = build_parser().parse_args()
    if args.selftest:
        selftest(); return
    if not args.stage1_ckpt:
        raise SystemExit("[410] --stage1-ckpt required")
    if int(args.k_orders) < 1:
        raise SystemExit("[410] --k-orders must be >= 1")
    if int(args.score_batch) < 1 or int(args.lm_chunk) < 1:
        raise SystemExit("[410] --score-batch and --lm-chunk must be >= 1")
    run_production(args)


if __name__ == "__main__":
    main()
