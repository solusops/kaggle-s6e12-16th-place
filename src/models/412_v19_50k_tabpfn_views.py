#!/usr/bin/env python3
"""#412 Role-1 label-free V19-family 50k TabPFN-4 view builder + #351c exact FREE CPU Fold-0 proxy gate.

Role-1 builder (strictly CPU-only, no competition labels/folds/anchors/network/TabPFN API):
  - Loads existing V19_Compact_PureABC_Raw27 (134 cols: RAW27 + 14 summaries + 27 B5 field LLR + 27 C2 field LLR +
    27 C2-B5 field LLR + 12 V19 surprisal selected cols) from --v19-dir, SHA/width/name/cat_idx verified.
  - Loads comma-separated --role1-dirs containing #410 outputs:
    *_{train,test}_{row_llr,field_llr,field_surprisal,nll_stats}.npy; M=2..4 scales S/M/L/Neo inferred from prefix.
  - Builds three compact views, all beginning with canonical RAW27 and exact cat_idx=[20..26]:
    V24_Pure50k_SML             RAW27 + per-scale row/nll(4) + cross-scale row mean/std/pairwise diffs +
                                primary-scale top27 field_llr + cross-scale field mean/std + canonical pairwise
                                field_llr diffs (Large-Med, Large-Small, Med-Small where present) + 12 V19-order
                                field_surprisal cols.
    V25_V19_Plus_50kLargeMed    existing V19(134) + compact 50k row/nll_min summary + cross-scale row mean/std/diffs +
                                Large-Med field_llr diff(27) + 12 V19-order field_surprisal cols (175-195 cols).
    V26_Compact50k_LargeMed_Raw27 RAW27 + Large field_llr(27) + Med field_llr(27) + Large-Med diff(27) +
                                12 field_surprisal + 14 row summaries (exact V19 width 134).
  - Saves float32 {view}_train.npy/{view}_test.npy + manifest/audit + Role-1 checks (finite, nonconstant,
    zero duplicate columns, no forbidden names, exact RAW27/cat_idx, max width 250).
  - AST-enforced: builder functions have zero tabpfn/network/submission/target-label reads (no CSV/labels/folds).

Role-2 FREE CPU proxy gate (separate functions, zero API/GPU/submission):
  - Exact #351c Fold-0 proxy: Ridge alpha=10 closed-form standardized on outer-train + LightGBM 300 trees depth3
    (exact params), rank-average blend; Fold-0 AUC solo/blend; Spearman vs V2/V19/A1/A2; direct best delta_u
    vs A1/A2 and Track_16u/Track_22u; baseline V19 evaluated on the exact same Fold-0 split.
  - Writes report_412.json + report_412.md + manifest_412.json (logs excluded).

CLI: --selftest | --role1-dirs DIR[,DIR...] [--v19-dir DIR] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import os
import re
import shutil
import time
import warnings
from pathlib import Path

import numpy as np

R = Path(os.environ.get("S6E12_ROOT") or Path(__file__).resolve().parents[3]).resolve()
D = R / "agy_memory" / "night_20261224"
TMP = R / "_tmp"
V19_DIR_DEFAULT = D / "tabpfn4_ortho_views_342"
OUT_DEFAULT = D / "v19_50k_tabpfn_views_412"
SELFTEST_DIR = TMP / "412_selftest"
SELFTEST_JSON = SELFTEST_DIR / "selftest.json"
BUNDLE_DIR = TMP / "vast_bundle_346" / "bundle_346"
Y_PATH = BUNDLE_DIR / "y_train.npy"
FOLDS_PATH = R / "banks" / "darius_super" / "folds_skf5_seed42.npy"
A1_OOF = BUNDLE_DIR / "anchors" / "A1_Opt2_22u_oof.npy"
A2_OOF = BUNDLE_DIR / "anchors" / "A2_CleanV2_16u_oof.npy"
TRACK16_OOF = TMP / "audit_398_391C_on_395_v2" / "Track_16u" / "Base_Track_16u_oof.npy"
TRACK22_OOF = TMP / "audit_398_391C_on_395_v2" / "Track_22u" / "Base_Track_22u_oof.npy"
V2_MANIFEST = R / "research" / "rtx6k_skf42" / "block0" / "views_b5k6" / "V2_GARMixPlusF_Parzen_Aux_B5K6_manifest.json"
V2_FOLD0_VAL = R / "research" / "rtx6k_skf42" / "block1" / "tabpfn4" / "outputs" / "V2_GARMixPlusF_Parzen_Aux_B5K6" / "fold0_val_prob.npy"
N_TRAIN, N_TEST = 699_689, 299_867
V19_VIEW = "V19_Compact_PureABC_Raw27"
V24_VIEW = "V24_Pure50k_SML"
V25_VIEW = "V25_V19_Plus_50kLargeMed"
V26_VIEW = "V26_Compact50k_LargeMed_Raw27"
CANDIDATE_VIEWS = [V24_VIEW, V25_VIEW, V26_VIEW]
WIDTH_RANGES = {V25_VIEW: (175, 195), V26_VIEW: (130, 140)}
MAX_WIDTH = 250
RAW27 = [
    "age", "job_level", "monthly_income", "stock_option_level", "salary_hike_pct", "years_at_company",
    "total_working_years", "years_since_promotion", "num_prior_companies", "commute_minutes",
    "overtime_hours_per_week", "business_travel_days_per_year", "training_hours", "manager_support_score",
    "burnout_score", "engagement_score", "work_life_balance_score", "performance_rating", "last_review_score",
    "perceived_ai_job_risk", "gender", "marital_status", "education_level", "department", "job_role",
    "work_mode", "uses_ai_tools_at_work",
]
RAW27_SET = set(RAW27)
RAW27_CAT_IDX = list(range(20, 27))
SIZE_TO_SCALE = {"small": "Small", "medium": "Med", "large": "Large", "neo": "Neo"}
SCALE_ORDER = ["Large", "Med", "Small", "Neo"]
CANON_FIELD_PAIRS = [("Large", "Med"), ("Large", "Small"), ("Med", "Small")]
# V19's 12 selected surprisal columns collapse to 9 unique fields; fill to 12 unique fields using the next
# distinct fields in V19's label-free candidate ranking order.
V19_12_SURPRISAL_FIELDS = [
    "monthly_income", "job_level", "work_life_balance_score", "burnout_score", "training_hours", "job_role",
    "manager_support_score", "commute_minutes", "engagement_score", "uses_ai_tools_at_work",
    "years_at_company", "performance_rating",
]
FORBIDDEN_TOKENS = {"hinge", "oh", "te", "oof", "gentf", "em4", "attrition", "target", "fold", "folds"}
FORBIDDEN_PREFIXES = ("hinge_", "oh_", "raw_")
PROVENANCE = {
    "label_free": True, "uses_competition_labels": False, "uses_fold_info": False,
    "uses_oof_te_gentf_em4": False, "constant_zeros": False, "gar_ridge_bloat": False,
    "zero_tabpfn_api_calls": True,
    "note": "Role-1 label-free V19+50k view builder: RAW27 (from audited V19) + existing V19 cols + #410 label-free row_llr/nll_stats/field_llr/field_surprisal summaries only; no labels/folds/anchors/network/API",
}
ROLE1_FUNCS = {
    "_parse_scale_412", "discover_role1_outputs_412", "load_role1_outputs_412", "load_v19_assets_412",
    "_column_sha_412", "_bad_names_412", "role1_audit_and_save_412", "_assemble_cols_412", "construct_view_412",
    "build_views_412",
}
FULL_FORBIDDEN_IMPORTS = {
    "tabpfn", "tabpfn_client", "requests", "socket", "urllib", "http", "kaggle", "modal", "vastai",
    "wandb", "cupy", "openai", "anthropic", "torch", "torchvision", "transformers", "huggingface_hub",
}
PROXY_DIRECT_W_GRID = (0.01, 0.02, 0.03, 0.05)
PROXY_RIDGE_ALPHA = 10.0
PROXY_LGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, max_depth=3, num_leaves=7, min_child_samples=120,
                        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
                        n_jobs=4, random_state=42, verbose=-1, force_col_wise=True)


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_col(tr_col, te_col):
    a = np.ascontiguousarray(np.asarray(tr_col, dtype=np.float32))
    b = np.ascontiguousarray(np.asarray(te_col, dtype=np.float32))
    h = hashlib.sha256(); h.update(a.tobytes()); h.update(b.tobytes())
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


def atomic_npy(p, arr, dtype=np.float32):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}.npy")
    with open(tmp, "wb") as f:
        np.save(f, np.ascontiguousarray(np.asarray(arr, dtype=dtype)))
    os.replace(tmp, p)
    return sha_file(p)


def _src_record(p, role, extra=None):
    p = Path(p)
    d = {"path": str(p), "sha256": sha_file(p), "bytes": int(p.stat().st_size), "role": role}
    if extra:
        d.update(extra)
    return d


# ================================================================== Role-1 builder helpers (AST-enforced clean)
def _parse_scale_412(prefix, dirname):
    low = prefix.lower()
    toks = set(re.split(r"[^a-z0-9]+", low))
    found = [tag for tag in SIZE_TO_SCALE if tag in toks]
    if not found:
        found = [tag for tag in SIZE_TO_SCALE if tag in low]
    if not found:
        lowd = dirname.lower()
        toksd = set(re.split(r"[^a-z0-9]+", lowd))
        found = [tag for tag in SIZE_TO_SCALE if tag in toksd]
        if not found:
            found = [tag for tag in SIZE_TO_SCALE if tag in lowd]
    found = sorted(set(found))
    if len(found) != 1:
        raise ValueError(f"[412] cannot infer unique scale from prefix={prefix!r} dir={dirname!r} found={found}")
    return SIZE_TO_SCALE[found[0]]


_ROLE1_FILE_RE = re.compile(r"^(?P<prefix>.+)_(?P<split>train|test)_(?P<kind>row_llr|field_llr|field_surprisal|nll_stats)\.npy$")


def discover_role1_outputs_412(role1_dirs):
    dirs = [Path(str(d).strip()) for d in role1_dirs if str(d).strip()]
    if not dirs:
        raise ValueError("[412] --role1-dirs is empty")
    need = {(sp, k) for sp in ("train", "test") for k in ("row_llr", "field_llr", "field_surprisal", "nll_stats")}
    scales = {}; sources = {}
    for d in dirs:
        if not d.is_dir():
            raise FileNotFoundError(f"[412] role1 dir missing: {d}")
        groups = {}
        for p in sorted(d.glob("*.npy")):
            m = _ROLE1_FILE_RE.match(p.name)
            if not m:
                continue
            groups.setdefault(m.group("prefix"), {})[(m.group("split"), m.group("kind"))] = p
        complete = {pfx: mp for pfx, mp in groups.items() if set(mp.keys()) == need}
        if len(complete) != 1:
            raise ValueError(f"[412] expected exactly one complete #410 output set in {d}; found {sorted(complete)}")
        prefix, mp = next(iter(complete.items()))
        scale = _parse_scale_412(prefix, d.name)
        if scale in scales:
            raise ValueError(f"[412] duplicate scale {scale} in {d} and previous dir")
        files = {}
        for (sp, kind), p in sorted(mp.items()):
            files[f"{sp}_{kind}"] = {"path": str(p), "bytes": int(p.stat().st_size), "sha256": sha_file(p)}
        scales[scale] = {"dir": str(d), "prefix": prefix, "files": files}
        sources[f"role1_{scale}"] = {"dir": str(d), "prefix": prefix, "files": files}
    if not (2 <= len(scales) <= 4):
        raise ValueError(f"[412] require M=2..4 scales, found {len(scales)}: {sorted(scales)}")
    return scales, sources


def load_role1_outputs_412(role1_dirs, expected_counts=None):
    scales, sources = discover_role1_outputs_412(role1_dirs)
    out = {}
    for scale, meta in scales.items():
        d = Path(meta["dir"]); prefix = meta["prefix"]; arrs = {}
        for split in ("train", "test"):
            for kind in ("row_llr", "field_llr", "field_surprisal", "nll_stats"):
                p = d / f"{prefix}_{split}_{kind}.npy"
                arrs.setdefault(split, {})[kind] = np.load(str(p), allow_pickle=False)
        n_tr = arrs["train"]["row_llr"].shape[0]; n_te = arrs["test"]["row_llr"].shape[0]
        if expected_counts is not None:
            etr, ete = int(expected_counts[0]), int(expected_counts[1])
            if n_tr != etr or n_te != ete:
                raise ValueError(f"[412] {scale} row counts train={n_tr} test={n_te} expected {etr}/{ete}")
        checks = {
            "train": {"row_llr": (n_tr,), "field_llr": (n_tr, 27), "field_surprisal": (n_tr, 27), "nll_stats": (n_tr, 4)},
            "test": {"row_llr": (n_te,), "field_llr": (n_te, 27), "field_surprisal": (n_te, 27), "nll_stats": (n_te, 4)},
        }
        for split in ("train", "test"):
            for kind in ("row_llr", "field_llr", "field_surprisal", "nll_stats"):
                a = np.asarray(arrs[split][kind], dtype=np.float32)
                if tuple(a.shape) != checks[split][kind] or not np.isfinite(a).all():
                    raise ValueError(f"[412] {scale} {split} {kind} invalid shape/finite {a.shape}")
                arrs[split][kind] = np.ascontiguousarray(a, dtype=np.float32)
        out[scale] = arrs
    return out, sources


def load_v19_assets_412(v19_dir, expected_counts=None):
    d = Path(v19_dir)
    mp = d / f"{V19_VIEW}_manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(f"[412] V19 manifest missing: {mp}")
    man = json.loads(mp.read_text(encoding="utf-8"))
    if man.get("view") != V19_VIEW or int(man.get("width", -1)) != 134:
        raise ValueError(f"[412] V19 manifest view/width invalid: {man.get('view')}/{man.get('width')}")
    names = [str(x) for x in man.get("feature_names", [])]
    if len(names) != 134 or len(set(names)) != 134 or names[:27] != RAW27:
        raise ValueError("[412] V19 feature_names invalid or first27 != RAW27")
    if [int(x) for x in man.get("categorical_indices", [])] != RAW27_CAT_IDX:
        raise ValueError(f"[412] V19 categorical_indices != {RAW27_CAT_IDX}")
    tp = d / f"{V19_VIEW}_train.npy"; ep = d / f"{V19_VIEW}_test.npy"
    if not tp.is_file() or not ep.is_file():
        raise FileNotFoundError(f"[412] V19 arrays missing: {tp}/{ep}")
    s_tr = sha_file(tp); s_te = sha_file(ep)
    if man.get("sha256_train") != s_tr or man.get("sha256_test") != s_te:
        raise ValueError("[412] V19 train/test SHA mismatch vs manifest")
    tr = np.load(str(tp), mmap_mode="r", allow_pickle=False)
    te = np.load(str(ep), mmap_mode="r", allow_pickle=False)
    if tr.dtype != np.float32 or te.dtype != np.float32:
        raise ValueError("[412] V19 dtype != float32")
    if expected_counts is not None:
        if tuple(tr.shape) != (int(expected_counts[0]), 134) or tuple(te.shape) != (int(expected_counts[1]), 134):
            raise ValueError(f"[412] V19 shapes {tr.shape}/{te.shape} != expected")
    else:
        if tr.ndim != 2 or te.ndim != 2 or tr.shape[1] != 134 or te.shape[1] != 134:
            raise ValueError("[412] V19 shapes invalid")
    src = {"v19_manifest": _src_record(mp, "audited V19 manifest"),
           "v19_train": _src_record(tp, "audited V19 train array (mmap)"),
           "v19_test": _src_record(ep, "audited V19 test array (mmap)")}
    return {"train": tr, "test": te, "names": names, "cat_idx": RAW27_CAT_IDX, "manifest": man,
            "manifest_path": mp, "source": src, "n_train": int(tr.shape[0]), "n_test": int(te.shape[0])}


def _bad_names_412(names):
    out = []
    for n in names:
        low = str(n).lower()
        toks = set(re.split(r"[^a-z0-9]+", low))
        if toks & FORBIDDEN_TOKENS or any(low.startswith(p) for p in FORBIDDEN_PREFIXES):
            out.append(str(n))
    return out


def _column_sha_412(tr, te):
    return sha_col(tr, te)


def _assemble_cols_412(cols, names, n_rows):
    parts = []; total = 0
    for c in cols:
        a = np.asarray(c, dtype=np.float32)
        if a.ndim == 1:
            a = a[:, None]
        if a.ndim != 2 or a.shape[0] != int(n_rows):
            raise ValueError(f"[412] column shape invalid {a.shape} expected n={n_rows}")
        parts.append(a); total += int(a.shape[1])
    if total != len(names):
        raise ValueError(f"[412] column width mismatch {total} != {len(names)} names")
    X = np.empty((int(n_rows), int(total)), dtype=np.float32)
    pos = 0
    for a in parts:
        w = int(a.shape[1]); X[:, pos:pos + w] = a; pos += w
    return np.ascontiguousarray(X, dtype=np.float32)


def role1_audit_and_save_412(out_dir, view_name, tr, te, names, cat_idx, source_files, extra,
                             width_range=None, max_width=MAX_WIDTH):
    out_dir = Path(out_dir)
    names = [str(n) for n in names]; cat_idx = [int(i) for i in cat_idx]
    tr = np.ascontiguousarray(np.asarray(tr, dtype=np.float32))
    te = np.ascontiguousarray(np.asarray(te, dtype=np.float32))
    if tr.ndim != 2 or te.ndim != 2 or tr.shape[1] != len(names) or te.shape[1] != len(names):
        raise ValueError(f"[412] {view_name} shape/names mismatch {tr.shape}/{te.shape}/{len(names)}")
    if len(set(names)) != len(names):
        raise ValueError(f"[412] {view_name} duplicate names")
    if cat_idx != RAW27_CAT_IDX or names[:27] != RAW27:
        raise ValueError(f"[412] {view_name} RAW27/cat_idx violation")
    if tr.shape[1] > int(max_width):
        raise ValueError(f"[412] {view_name} width {tr.shape[1]} > {max_width}")
    if width_range is not None and not (int(width_range[0]) <= tr.shape[1] <= int(width_range[1])):
        raise ValueError(f"[412] {view_name} width {tr.shape[1]} outside {width_range}")
    finite = bool(np.isfinite(tr).all() and np.isfinite(te).all())
    std_tr = tr.std(axis=0); std_te = te.std(axis=0)
    const_cols = [int(i) for i in np.flatnonzero((std_tr == 0) | (std_te == 0))]
    dup_map = {}
    for j in range(tr.shape[1]):
        h = _column_sha_412(tr[:, j], te[:, j])
        dup_map.setdefault(h, []).append(j)
    dup_cols = [v for v in dup_map.values() if len(v) > 1]
    forb = _bad_names_412(names)
    prov = dict(PROVENANCE)
    prov_ok = bool(prov.get("label_free") is True and prov.get("uses_competition_labels") is False
                   and prov.get("uses_fold_info") is False and prov.get("uses_oof_te_gentf_em4") is False
                   and prov.get("constant_zeros") is False and prov.get("gar_ridge_bloat") is False)
    checks = {
        "finite_all": finite,
        "zero_constant_columns": len(const_cols) == 0,
        "zero_exact_duplicate_columns": len(dup_cols) == 0,
        "zero_forbidden_names": len(forb) == 0,
        "raw27_first27_exact": names[:27] == RAW27,
        "cat_idx_exact_20_26": cat_idx == RAW27_CAT_IDX,
        "dtype_float32": bool(tr.dtype == np.float32 and te.dtype == np.float32),
        "width_le_250": tr.shape[1] <= int(max_width),
        "width_in_target_range": True if width_range is None else bool(int(width_range[0]) <= tr.shape[1] <= int(width_range[1])),
        "label_free_true": True, "role1_provenance_flags": prov_ok,
    }
    if not all(checks.values()):
        raise AssertionError(f"[412] {view_name} Role-1 audit failed: {checks} const={const_cols[:8]} dup={dup_cols[:5]} forb={forb[:8]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    tp = out_dir / f"{view_name}_train.npy"; ep = out_dir / f"{view_name}_test.npy"
    s_tr = atomic_npy(tp, tr, np.float32); s_te = atomic_npy(ep, te, np.float32)
    mp = out_dir / f"{view_name}_manifest.json"
    man = {
        "view": view_name, "width": int(tr.shape[1]), "n_train": int(tr.shape[0]), "n_test": int(te.shape[0]),
        "dtype": "float32", "feature_names": list(names), "train_columns": list(names), "deploy_columns": list(names),
        "categorical_indices": cat_idx, "categorical_columns": [names[i] for i in cat_idx],
        "train": {"path": str(tp), "sha256": s_tr, "shape": list(tr.shape), "dtype": "float32"},
        "test": {"path": str(ep), "sha256": s_te, "shape": list(te.shape), "dtype": "float32"},
        "sha256_train": s_tr, "sha256_test": s_te, "label_free": True, "role1_audit": True,
        "source_files": source_files, "provenance": prov, "checks": checks,
        "width_target_range": list(width_range) if width_range else None, "generated_utc": now_utc(),
    }
    man.update(extra or {})
    atomic_json(mp, man)
    audit = {"task": "412 Role-1 audit", "view": view_name, "label_free": True, "role1_audit": True,
             "checks": checks, "all_checks_true": bool(all(checks.values())), "width": int(tr.shape[1]),
             "n_train": int(tr.shape[0]), "n_test": int(te.shape[0]), "dtype": "float32",
             "forbidden_names_found": forb, "constant_columns": const_cols, "duplicate_column_groups": dup_cols,
             "provenance": prov, "source_files": source_files, "manifest_sha256": sha_file(mp),
             "generated_utc": now_utc()}
    ap = out_dir / f"{view_name}_role1_audit.json"
    atomic_json(ap, audit)
    return man, audit


def _scan_scales_412(role1):
    scales = [s for s in SCALE_ORDER if s in role1]
    if not (2 <= len(scales) <= 4):
        raise ValueError(f"[412] require M=2..4 scales, got {scales}")
    return scales


def construct_view_412(view_name, role1, v19, n_tr=None, n_te=None):
    scales = _scan_scales_412(role1)
    if n_tr is None:
        n_tr = int(v19["n_train"])
    if n_te is None:
        n_te = int(v19["n_test"])
    tr_cols = []; te_cols = []; names = []
    def add1(name, tr, te):
        names.append(name); tr_cols.append(np.asarray(tr, np.float32)); te_cols.append(np.asarray(te, np.float32))
    def add2(base_names, tr, te):
        arr = np.asarray(tr, np.float32); arrt = np.asarray(te, np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]; arrt = arrt[:, None]
        if arr.shape[1] != len(base_names):
            raise ValueError(f"[412] block name/width mismatch {base_names[:2]} {arr.shape}")
        names.extend(base_names); tr_cols.append(arr); te_cols.append(arrt)
    def raw27(split):
        return np.asarray(v19[split][:, :27], np.float32)
    def scale_s(s, kind, split):
        return role1[s][split][kind]
    def row_stack(kind, split, idx=None):
        arrs = []
        for s in scales:
            a = scale_s(s, kind, split)
            if idx is not None:
                a = a[:, idx]
            arrs.append(np.asarray(a, np.float32))
        return np.stack(arrs, axis=0)
    primary = scales[0]
    origin = {}

    if view_name == V24_VIEW:
        add2(RAW27, raw27("train"), raw27("test")); origin["RAW27"] = 27
        for s in scales:
            add1(f"{s}_row_llr", scale_s(s, "row_llr", "train"), scale_s(s, "row_llr", "test"))
            nll_names = [f"{s}_nll_mean_y0", f"{s}_nll_mean_y1", f"{s}_nll_min", f"{s}_nll_order_llr_std"]
            add2(nll_names, scale_s(s, "nll_stats", "train"), scale_s(s, "nll_stats", "test"))
        origin["per_scale_row_llr_nll4"] = 5 * len(scales)
        rtr = row_stack("row_llr", "train"); rte = row_stack("row_llr", "test")
        add1("row_llr_mean_over_scales", rtr.mean(axis=0), rte.mean(axis=0))
        add1("row_llr_std_over_scales", rtr.std(axis=0, ddof=0), rte.std(axis=0, ddof=0))
        for i in range(len(scales)):
            for j in range(i + 1, len(scales)):
                a, b = scales[i], scales[j]
                add1(f"row_llr_diff__{a}_minus_{b}",
                     scale_s(a, "row_llr", "train") - scale_s(b, "row_llr", "train"),
                     scale_s(a, "row_llr", "test") - scale_s(b, "row_llr", "test"))
        origin["cross_scale_row_mean_std_pair_diffs"] = 2 + len(scales) * (len(scales) - 1) // 2
        add2([f"{primary}_field_llr__{c}" for c in RAW27], scale_s(primary, "field_llr", "train"), scale_s(primary, "field_llr", "test"))
        origin["primary_field_llr_27"] = 27
        ftr = row_stack("field_llr", "train"); fte = row_stack("field_llr", "test")
        add2([f"field_llr_mean_over_scales__{c}" for c in RAW27], ftr.mean(axis=0), fte.mean(axis=0))
        add2([f"field_llr_std_over_scales__{c}" for c in RAW27], ftr.std(axis=0, ddof=0), fte.std(axis=0, ddof=0))
        origin["cross_scale_field_mean_std_54"] = 54
        npair = 0
        for a, b in CANON_FIELD_PAIRS:
            if a in role1 and b in role1:
                add2([f"field_llr_diff__{a}_minus_{b}__{c}" for c in RAW27],
                     np.asarray(role1[a]["train"]["field_llr"], np.float32) - np.asarray(role1[b]["train"]["field_llr"], np.float32),
                     np.asarray(role1[a]["test"]["field_llr"], np.float32) - np.asarray(role1[b]["test"]["field_llr"], np.float32))
                npair += 1
        origin["canonical_pair_field_llr_diffs"] = 27 * npair
        sf = [RAW27.index(c) for c in V19_12_SURPRISAL_FIELDS]
        add2([f"{primary}_field_surprisal__{c}" for c in V19_12_SURPRISAL_FIELDS],
             scale_s(primary, "field_surprisal", "train")[:, sf], scale_s(primary, "field_surprisal", "test")[:, sf])
        origin["v19_order_field_surprisal_12"] = 12
    elif view_name == V25_VIEW:
        add2(v19["names"], v19["train"], v19["test"]); origin["existing_V19_134"] = 134
        for s in scales:
            add1(f"{s}_row_llr", scale_s(s, "row_llr", "train"), scale_s(s, "row_llr", "test"))
            add1(f"{s}_nll_min", scale_s(s, "nll_stats", "train")[:, 2], scale_s(s, "nll_stats", "test")[:, 2])
        origin["per_scale_row_llr_nll_min"] = 2 * len(scales)
        rtr = row_stack("row_llr", "train"); rte = row_stack("row_llr", "test")
        add1("row_llr_mean_over_scales", rtr.mean(axis=0), rte.mean(axis=0))
        add1("row_llr_std_over_scales", rtr.std(axis=0, ddof=0), rte.std(axis=0, ddof=0))
        for i in range(len(scales)):
            for j in range(i + 1, len(scales)):
                a, b = scales[i], scales[j]
                add1(f"row_llr_diff__{a}_minus_{b}",
                     scale_s(a, "row_llr", "train") - scale_s(b, "row_llr", "train"),
                     scale_s(a, "row_llr", "test") - scale_s(b, "row_llr", "test"))
        origin["cross_scale_row_mean_std_diffs"] = 2 + len(scales) * (len(scales) - 1) // 2
        if "Large" in role1 and "Med" in role1:
            fa, fb = "Large", "Med"
        elif any(a in role1 and b in role1 for a, b in CANON_FIELD_PAIRS):
            fa, fb = next((a, b) for a, b in CANON_FIELD_PAIRS if a in role1 and b in role1)
        else:
            fa, fb = scales[0], scales[1]
        add2([f"field_llr_diff__{fa}_minus_{fb}__{c}" for c in RAW27],
             np.asarray(role1[fa]["train"]["field_llr"], np.float32) - np.asarray(role1[fb]["train"]["field_llr"], np.float32),
             np.asarray(role1[fa]["test"]["field_llr"], np.float32) - np.asarray(role1[fb]["test"]["field_llr"], np.float32))
        origin["primary_pair_field_llr_diff_27"] = 27
        sf = [RAW27.index(c) for c in V19_12_SURPRISAL_FIELDS]
        add2([f"{primary}_field_surprisal__{c}" for c in V19_12_SURPRISAL_FIELDS],
             scale_s(primary, "field_surprisal", "train")[:, sf], scale_s(primary, "field_surprisal", "test")[:, sf])
        origin["v19_order_field_surprisal_12"] = 12
    elif view_name == V26_VIEW:
        add2(RAW27, raw27("train"), raw27("test")); origin["RAW27"] = 27
        if "Large" in role1 and "Med" in role1:
            p0, p1 = "Large", "Med"
        else:
            p0, p1 = scales[0], scales[1]
        add2([f"{p0}_field_llr__{c}" for c in RAW27], scale_s(p0, "field_llr", "train"), scale_s(p0, "field_llr", "test"))
        add2([f"{p1}_field_llr__{c}" for c in RAW27], scale_s(p1, "field_llr", "train"), scale_s(p1, "field_llr", "test"))
        add2([f"field_llr_diff__{p0}_minus_{p1}__{c}" for c in RAW27],
             np.asarray(role1[p0]["train"]["field_llr"], np.float32) - np.asarray(role1[p1]["train"]["field_llr"], np.float32),
             np.asarray(role1[p0]["test"]["field_llr"], np.float32) - np.asarray(role1[p1]["test"]["field_llr"], np.float32))
        origin["large_med_field_llr_and_diff_81"] = 81
        sf = [RAW27.index(c) for c in V19_12_SURPRISAL_FIELDS]
        add2([f"{p0}_field_surprisal__{c}" for c in V19_12_SURPRISAL_FIELDS],
             scale_s(p0, "field_surprisal", "train")[:, sf], scale_s(p0, "field_surprisal", "test")[:, sf])
        origin["v19_order_field_surprisal_12"] = 12
        for s in (p0, p1):
            add1(f"{s}_row_llr", scale_s(s, "row_llr", "train"), scale_s(s, "row_llr", "test"))
            nll_names = [f"{s}_nll_mean_y0", f"{s}_nll_mean_y1", f"{s}_nll_min", f"{s}_nll_order_llr_std"]
            add2(nll_names, scale_s(s, "nll_stats", "train"), scale_s(s, "nll_stats", "test"))
        r0tr = scale_s(p0, "row_llr", "train"); r1tr = scale_s(p1, "row_llr", "train")
        r0te = scale_s(p0, "row_llr", "test"); r1te = scale_s(p1, "row_llr", "test")
        add1(f"row_llr_mean__{p0}_{p1}", 0.5 * (r0tr + r1tr), 0.5 * (r0te + r1te))
        add1(f"row_llr_std__{p0}_{p1}", np.std(np.stack([r0tr, r1tr], 0), axis=0, ddof=0),
             np.std(np.stack([r0te, r1te], 0), axis=0, ddof=0))
        add1(f"row_llr_diff__{p0}_minus_{p1}", r0tr - r1tr, r0te - r1te)
        add1(f"nll_min_diff__{p0}_minus_{p1}",
             scale_s(p0, "nll_stats", "train")[:, 2] - scale_s(p1, "nll_stats", "train")[:, 2],
             scale_s(p0, "nll_stats", "test")[:, 2] - scale_s(p1, "nll_stats", "test")[:, 2])
        origin["row_summaries_14"] = 14
    else:
        raise ValueError(f"[412] unknown view {view_name}")
    Xtr = _assemble_cols_412(tr_cols, names, n_tr)
    Xte = _assemble_cols_412(te_cols, names, n_te)
    width_range = WIDTH_RANGES.get(view_name)
    if width_range is not None and not (width_range[0] <= Xtr.shape[1] <= width_range[1]):
        raise ValueError(f"[412] {view_name} width {Xtr.shape[1]} outside {width_range}")
    if Xtr.shape[1] > MAX_WIDTH:
        raise ValueError(f"[412] {view_name} width {Xtr.shape[1]} > {MAX_WIDTH}")
    origin["total"] = int(Xtr.shape[1])
    return Xtr, Xte, names, origin


def build_views_412(role1_dirs, v19_dir, out_dir, expected_counts=None, write=True):
    out_dir = Path(out_dir)
    role1, src_role1 = load_role1_outputs_412(role1_dirs, expected_counts=expected_counts)
    v19 = load_v19_assets_412(v19_dir, expected_counts=expected_counts)
    n_tr = int(v19["n_train"]); n_te = int(v19["n_test"])
    build = {"views": {}, "scales": [s for s in SCALE_ORDER if s in role1], "v19_dir": str(Path(v19_dir)),
             "role1_dirs": [str(Path(x)) for x in role1_dirs], "n_train": n_tr, "n_test": n_te}
    for view in CANDIDATE_VIEWS:
        Xtr, Xte, names, origin = construct_view_412(view, role1, v19, n_tr, n_te)
        extra = {
            "construction": {
                V24_VIEW: "RAW27(27) + per-scale row_llr+nll_stats4 + cross-scale row mean/std/pairwise diffs + primary-scale 27 field_llr + cross-scale field mean/std + canonical pairwise field_llr diffs + 12 V19-order field_surprisal cols",
                V25_VIEW: "existing V19(134) + compact per-scale row_llr/nll_min + cross-scale row mean/std/pairwise diffs + Large-Med field_llr diff(27) + 12 V19-order field_surprisal cols",
                V26_VIEW: "RAW27(27) + Large field_llr(27) + Med field_llr(27) + Large-Med field_llr diff(27) + 12 V19-order field_surprisal cols + 14 row summaries",
            }[view],
            "column_origin_counts": origin, "scales": build["scales"],
            "v19_surprisal_fields": list(V19_12_SURPRISAL_FIELDS),
            "zero_tabpfn_api_calls_in_build": True,
        }
        source_files = {**src_role1, **v19["source"]}
        if write:
            man, audit = role1_audit_and_save_412(out_dir, view, Xtr, Xte, names, RAW27_CAT_IDX, source_files, extra,
                                                   width_range=WIDTH_RANGES.get(view))
            build["views"][view] = {"width": int(Xtr.shape[1]), "manifest_path": str(out_dir / f"{view}_manifest.json"),
                                    "train_path": str(out_dir / f"{view}_train.npy"),
                                    "test_path": str(out_dir / f"{view}_test.npy"),
                                    "column_origin_counts": origin, "checks": man["checks"],
                                    "sha256_train": man["sha256_train"], "sha256_test": man["sha256_test"]}
        else:
            build["views"][view] = {"width": int(Xtr.shape[1]), "column_origin_counts": origin}
        del Xtr, Xte
        gc.collect()
    build["source_files"] = {**src_role1, **v19["source"]}
    return build


# ================================================================== Role-2 FREE CPU proxy gate (351c exact)
def _spearman_412(a, b):
    from scipy.stats import rankdata
    ra = rankdata(np.asarray(a, np.float64)); rb = rankdata(np.asarray(b, np.float64))
    sa = float(np.std(ra)); sb = float(np.std(rb))
    return float(np.corrcoef(ra, rb)[0, 1]) if sa > 0 and sb > 0 else 0.0


def _rank_logit_412(x):
    from scipy.stats import rankdata
    x = np.asarray(x, np.float64).ravel(); n = len(x)
    z = np.clip((rankdata(x) - 0.5) / float(n), 1e-12, 1.0 - 1e-12)
    return np.log(z / (1.0 - z))


def _fit_ridge_fold0_412(xo, ytr, xv, alpha=PROXY_RIDGE_ALPHA, chunk=65536):
    ntr, d = xo.shape
    mu = np.asarray(xo.mean(axis=0, dtype=np.float64), np.float64).ravel()
    sd = np.asarray(xo.std(axis=0, dtype=np.float64), np.float64).ravel()
    sd = np.where(sd < 1e-12, 1.0, sd)
    g = np.zeros((d, d), np.float64); rhs = np.zeros(d, np.float64); ybar = float(ytr.mean())
    for s in range(0, ntr, chunk):
        e = min(ntr, s + chunk)
        b = (xo[s:e].astype(np.float64) - mu) / sd
        g += b.T @ b; rhs += b.T @ (ytr[s:e] - ybar)
    w = np.linalg.solve(g + float(alpha) * np.eye(d), rhs)
    p = np.empty(xv.shape[0], np.float64)
    for s in range(0, xv.shape[0], chunk):
        e = min(xv.shape[0], s + chunk)
        p[s:e] = ((xv[s:e].astype(np.float64) - mu) / sd) @ w + ybar
    return p, {"alpha": float(alpha), "solver": "closed-form normal equations", "standardization": "outer-train fold-0 only"}


def _fit_lgb_fold0_412(xo, ytr, xv):
    import lightgbm as lgb
    params = dict(PROXY_LGB_PARAMS)
    clf = lgb.LGBMClassifier(**params)
    clf.fit(xo, ytr.astype(np.int64))
    p = clf.predict_proba(xv)[:, 1].astype(np.float64)
    del clf
    return p, params


def direct_w_delta_412(yv, anchor_val, cand_val, w_grid=PROXY_DIRECT_W_GRID):
    from sklearn.metrics import roc_auc_score
    yv = np.asarray(yv, np.float64).ravel()
    arl = _rank_logit_412(anchor_val); crl = _rank_logit_412(cand_val)
    base_auc = float(roc_auc_score(yv, np.asarray(anchor_val, np.float64).ravel()))
    by_w = {}
    for w in w_grid:
        auc = float(roc_auc_score(yv, arl + float(w) * crl))
        by_w[f"{float(w):.2f}"] = {"w": float(w), "auc": auc, "delta_u": (auc - base_auc) * 1e5}
    best = max(by_w.values(), key=lambda r: (r["delta_u"], -abs(r["w"])))
    return {"formula": "S_w = RL(anchor) + w * RL(candidate_blend); delta_u = (AUC_w - AUC_anchor) * 1e5 on Fold-0 val (canonical 1e-5 AUC units)",
            "anchor_val_auc": base_auc, "w_grid": [float(w) for w in w_grid], "by_w": by_w,
            "best_w": float(best["w"]), "best_delta_u": float(best["delta_u"]), "best_auc": float(best["auc"])}


def _overlap_412(names, v2_names):
    s = set(v2_names); ov = [n for n in names if n in s]; nonraw = [n for n in ov if n not in RAW27_SET]
    return {"overlap_v2_count": len(ov), "overlap_v2_fraction": round(len(ov) / max(1, len(names)), 6),
            "overlap_v2_names": ov, "overlap_v2_non_raw_count": len(nonraw), "overlap_v2_non_raw_names": nonraw}


def load_proxy_references_412(v19_dir=V19_DIR_DEFAULT):
    v19_dir = Path(v19_dir)
    for p in (Y_PATH, FOLDS_PATH, A1_OOF, A2_OOF, TRACK16_OOF, TRACK22_OOF, V2_MANIFEST, V2_FOLD0_VAL):
        if not Path(p).is_file():
            raise FileNotFoundError(f"[412] proxy reference missing: {p}")
    y = np.load(str(Y_PATH), allow_pickle=False).astype(np.int64).ravel()
    folds = np.load(str(FOLDS_PATH), allow_pickle=False).astype(np.int64).ravel()
    if y.shape != (N_TRAIN,) or folds.shape != (N_TRAIN,) or sorted(np.unique(folds).tolist()) != [0, 1, 2, 3, 4]:
        raise ValueError("[412] proxy y/folds invalid")
    va = np.flatnonzero(folds == 0)
    a1 = np.load(str(A1_OOF), allow_pickle=False).astype(np.float64).ravel()
    a2 = np.load(str(A2_OOF), allow_pickle=False).astype(np.float64).ravel()
    t16 = np.load(str(TRACK16_OOF), allow_pickle=False).astype(np.float64).ravel()
    t22 = np.load(str(TRACK22_OOF), allow_pickle=False).astype(np.float64).ravel()
    for nm, arr in (("A1", a1), ("A2", a2), ("Track16", t16), ("Track22", t22)):
        if arr.shape != (N_TRAIN,) or not np.isfinite(arr[va]).all():
            raise ValueError(f"[412] anchor {nm} invalid shape/finite")
    v2man = json.loads(Path(V2_MANIFEST).read_text(encoding="utf-8"))
    v2_names = list(v2man["feature_names"])
    v2f0 = np.load(str(V2_FOLD0_VAL), allow_pickle=False).astype(np.float64).ravel()
    if v2f0.shape != (len(va),) or not np.isfinite(v2f0).all():
        raise ValueError("[412] V2 fold0 val invalid")
    v2_oof = np.full(N_TRAIN, np.nan, np.float64); v2_oof[va] = v2f0
    meta = {
        "y_path": str(Y_PATH), "y_sha256": sha_file(Y_PATH), "folds_path": str(FOLDS_PATH), "folds_sha256": sha_file(FOLDS_PATH),
        "a1_oof_sha256": sha_file(A1_OOF), "a2_oof_sha256": sha_file(A2_OOF),
        "track16_oof_path": str(TRACK16_OOF), "track16_oof_sha256": sha_file(TRACK16_OOF),
        "track22_oof_path": str(TRACK22_OOF), "track22_oof_sha256": sha_file(TRACK22_OOF),
        "v2_manifest_path": str(V2_MANIFEST), "v2_manifest_sha256": sha_file(V2_MANIFEST),
        "v2_fold0_val_path": str(V2_FOLD0_VAL), "v2_fold0_val_sha256": sha_file(V2_FOLD0_VAL),
        "v2_names_count": len(v2_names), "v19_dir": str(v19_dir),
    }
    return {"y": y, "folds": folds, "a1_oof": a1, "a2_oof": a2, "track16_oof": t16,
            "track22_oof": t22, "v2_oof": v2_oof, "v2_names": v2_names, "meta": meta}


def proxy_evaluate_view_412(view, manifest_path, train_path, audit_path, refs, y, folds):
    from sklearn.metrics import roc_auc_score
    from scipy.stats import rankdata
    t0 = time.time()
    mp = Path(manifest_path); ap = Path(audit_path); tp = Path(train_path)
    if not mp.is_file() or not tp.is_file():
        raise FileNotFoundError(f"[412] proxy view files missing for {view}: {mp}/{tp}")
    man = json.loads(mp.read_text(encoding="utf-8"))
    aud = json.loads(ap.read_text(encoding="utf-8")) if ap.is_file() else {}
    width = int(man["width"]); names = list(man["feature_names"])
    if width != len(names):
        raise ValueError(f"[412] proxy {view} width/names mismatch")
    tr_idx = np.flatnonzero(folds != 0); va_idx = np.flatnonzero(folds == 0)
    yv = y[va_idx].astype(np.float64)
    Xmm = np.load(str(tp), mmap_mode="r", allow_pickle=False)
    if tuple(Xmm.shape) != (len(y), width):
        raise ValueError(f"[412] proxy {view} shape {Xmm.shape} != {(len(y), width)}")
    xo = np.ascontiguousarray(Xmm[tr_idx], dtype=np.float32)
    xv = np.ascontiguousarray(Xmm[va_idx], dtype=np.float32)
    del Xmm
    t1 = time.time()
    ridge_val, ridge_cfg = _fit_ridge_fold0_412(xo, y[tr_idx], xv)
    t2 = time.time()
    lgb_val, lgb_cfg = _fit_lgb_fold0_412(xo, y[tr_idx], xv)
    t3 = time.time()
    del xo, xv
    gc.collect()
    n = len(yv)
    blend_val = 0.5 * (rankdata(ridge_val) - 0.5) / n + 0.5 * (rankdata(lgb_val) - 0.5) / n
    aucs = {"ridge": float(roc_auc_score(yv, ridge_val)), "lgb": float(roc_auc_score(yv, lgb_val)),
            "blend": float(roc_auc_score(yv, blend_val))}
    preds = {"ridge": ridge_val, "lgb": lgb_val, "blend": blend_val}
    ref_vecs = {"A1": refs["a1_oof"][va_idx], "A2": refs["a2_oof"][va_idx],
                "V2": refs["v2_oof"][va_idx],
                "Track_16u": refs["track16_oof"][va_idx], "Track_22u": refs["track22_oof"][va_idx]}
    for k, v in ref_vecs.items():
        if np.asarray(v).shape != (len(va_idx),) or not np.isfinite(v).all():
            raise ValueError(f"[412] reference {k} fold0 invalid")
    sp = {rk: {rf: _spearman_412(pv, rv) for rf, rv in ref_vecs.items() if rf in ("V2", "A1", "A2")}
          for rk, pv in preds.items()}
    blend = blend_val
    direct = {
        "A1": direct_w_delta_412(yv, ref_vecs["A1"], blend),
        "A2": direct_w_delta_412(yv, ref_vecs["A2"], blend),
        "Track_16u": direct_w_delta_412(yv, ref_vecs["Track_16u"], blend),
        "Track_22u": direct_w_delta_412(yv, ref_vecs["Track_22u"], blend),
    }
    ov = _overlap_412(names, refs["v2_names"])
    res = {
        "view": view, "width": width, "cat_idx": man.get("categorical_indices", []),
        "role1_audit_all_checks_true": bool(aud.get("all_checks_true", man.get("role1_audit", False))),
        **ov,
        "proxy_fold0": {
            "n_outer_train": int(len(tr_idx)), "n_val": int(len(va_idx)),
            "auc_ridge": aucs["ridge"], "auc_lgb": aucs["lgb"], "auc_blend": aucs["blend"],
            "ridge_cfg": ridge_cfg, "lgb_cfg": lgb_cfg,
            "seconds": {"load": round(t1 - t0, 2), "ridge": round(t2 - t1, 2), "lgb": round(t3 - t2, 2)},
            "spearman_vs": sp,
            "direct_best_vs_A1": direct["A1"], "direct_best_vs_A2": direct["A2"],
            "direct_best_vs_Track_16u": direct["Track_16u"], "direct_best_vs_Track_22u": direct["Track_22u"],
        },
        "source_manifest_sha256": sha_file(mp), "source_audit_sha256": sha_file(ap) if ap.is_file() else None,
    }
    return res, preds


def _render_report_412_md(payload):
    L = ["# #412 Role-1 V19-family 50k TabPFN views + #351c FREE CPU Fold-0 proxy gate", "",
         f"- generated `{payload['generated_utc']}`; script sha `{payload['script_sha256']}`",
         f"- Role-1 views built label-free; ZERO TabPFN API calls; CPU proxy gate only on Fold-0; no submissions.",
         f"- proxy: Ridge alpha={PROXY_RIDGE_ALPHA}; LGBM {PROXY_LGB_PARAMS}; rank-average blend; direct d_u in 1e-5 AUC units", "",
         "| view | width | Ridge AUC | LGBM AUC | Blend AUC | Sp V2 | Sp V19 | Sp A1 | Sp A2 | best d_u A1 | best d_u A2 | best d_u Track16 | best d_u Track22 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for view in list(payload["views"].keys()):
        r = payload["views"][view]; p = r["proxy_fold0"]; sp = p["spearman_primary_blend"]
        L.append(f"| {view} | {r['width']} | {p['auc_ridge']:.6f} | {p['auc_lgb']:.6f} | {p['auc_blend']:.6f} | "
                 f"{sp['V2']:.5f} | {sp['V19']:.5f} | {sp['A1']:.5f} | {sp['A2']:.5f} | "
                 f"{p['direct_best_vs_A1']['best_delta_u']:+.3f} | {p['direct_best_vs_A2']['best_delta_u']:+.3f} | "
                 f"{p['direct_best_vs_Track_16u']['best_delta_u']:+.3f} | {p['direct_best_vs_Track_22u']['best_delta_u']:+.3f} |")
    L += ["", "## Build notes", "",
          "- V24_Pure50k_SML: RAW27 + per-scale row_llr/nll_stats(4) + cross-scale row mean/std/pairwise diffs + primary-scale 27 field_llr + cross-scale field mean/std + canonical pairwise field_llr diffs (Large-Med, Large-Small, Med-Small where present) + 12 V19-order field_surprisal cols.",
          "- V25_V19_Plus_50kLargeMed: existing V19(134) + compact row/nll_min + cross-scale row mean/std/pairwise diffs + Large-Med field_llr diff(27) + 12 V19-order field_surprisal cols.",
          "- V26_Compact50k_LargeMed_Raw27: RAW27 + Large field_llr(27) + Med field_llr(27) + Large-Med field_llr diff(27) + 12 field_surprisal + 14 row summaries (V19 width 134).",
          "- All views: RAW27 first 27 columns, exact cat_idx=[20..26], float32, Role-1 audit finite/nonconstant/zero-duplicate/no-forbidden-names; baseline V19 evaluated on identical Fold-0 split.", ""]
    return "\n".join(L) + "\n"


def run_proxy_gate_412(view_specs, refs, out_dir, build_meta=None, write=True):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    y = np.asarray(refs["y"], np.int64).ravel(); folds = np.asarray(refs["folds"], np.int64).ravel()
    if len(view_specs) < 2 or V19_VIEW not in view_specs:
        raise ValueError("[412] proxy gate requires V19 baseline plus candidate views")
    rows = {}; preds = {}
    for view, spec in view_specs.items():
        row, pr = proxy_evaluate_view_412(view, spec["manifest"], spec["train"], spec["audit"], refs, y, folds)
        rows[view] = row; preds[view] = pr
        p = row["proxy_fold0"]
        print(f"[412][proxy] DONE {view} w={row['width']} ridge={p['auc_ridge']:.6f} lgb={p['auc_lgb']:.6f} "
              f"blend={p['auc_blend']:.6f} sec={p['seconds']}", flush=True)
    v19_blend = preds[V19_VIEW]["blend"]
    for view in view_specs:
        sp19 = _spearman_412(preds[view]["blend"], v19_blend)
        rows[view]["proxy_fold0"]["spearman_vs"]["blend"]["V19"] = sp19
        rows[view]["proxy_fold0"]["spearman_primary_blend"] = {
            "V2": rows[view]["proxy_fold0"]["spearman_vs"]["blend"]["V2"],
            "V19": sp19,
            "A1": rows[view]["proxy_fold0"]["spearman_vs"]["blend"]["A1"],
            "A2": rows[view]["proxy_fold0"]["spearman_vs"]["blend"]["A2"],
        }
        p = rows[view]["proxy_fold0"]
        p["primary"] = {
            "proxy_fold0_auc": p["auc_blend"], "auc_ridge": p["auc_ridge"], "auc_lgb": p["auc_lgb"],
            "spearman_vs_V2": p["spearman_primary_blend"]["V2"],
            "spearman_vs_V19": p["spearman_primary_blend"]["V19"],
            "spearman_vs_A1": p["spearman_primary_blend"]["A1"],
            "spearman_vs_A2": p["spearman_primary_blend"]["A2"],
            "best_direct_delta_u_vs_A1": p["direct_best_vs_A1"]["best_delta_u"],
            "best_direct_w_vs_A1": p["direct_best_vs_A1"]["best_w"],
            "best_direct_delta_u_vs_A2": p["direct_best_vs_A2"]["best_delta_u"],
            "best_direct_w_vs_A2": p["direct_best_vs_A2"]["best_w"],
            "best_direct_delta_u_vs_Track_16u": p["direct_best_vs_Track_16u"]["best_delta_u"],
            "best_direct_w_vs_Track_16u": p["direct_best_vs_Track_16u"]["best_w"],
            "best_direct_delta_u_vs_Track_22u": p["direct_best_vs_Track_22u"]["best_delta_u"],
            "best_direct_w_vs_Track_22u": p["direct_best_vs_Track_22u"]["best_w"],
        }
    ast_res = ast_audit_builder_412(__file__)
    payload = {
        "task": "412 Role-1 V19-family 50k TabPFN views + exact #351c FREE CPU Fold-0 proxy gate",
        "generated_utc": now_utc(), "script_sha256": sha_file(__file__), "out_dir": str(out_dir),
        "mode": "build_and_free_cpu_proxy_no_api", "zero_tabpfn_api_calls": True,
        "no_training_on_local_gpu": True, "no_submissions": True,
        "ast_builder_audit": ast_res,
        "build": build_meta or {},
        "proxy_model": {
            "ridge": {"alpha": PROXY_RIDGE_ALPHA, "solver": "closed-form normal equations", "standardization": "fold-0 outer-train only"},
            "lgbm": PROXY_LGB_PARAMS,
            "blend": "mean of within-fold normalized ranks of Ridge and LGBM Fold-0 val predictions",
            "direct_best_delta_u": "max over w in [0.01,0.02,0.03,0.05] of (AUC(RL(anchor)+w*RL(blend))-AUC(anchor))*1e5 on Fold-0 val",
        },
        "reference_meta": refs.get("meta", {}),
        "views": rows,
        "ranking_by_blend_auc": sorted(rows.keys(), key=lambda v: -rows[v]["proxy_fold0"]["auc_blend"]),
    }
    if write:
        atomic_json(out_dir / "report_412.json", payload)
        atomic_text(out_dir / "report_412.md", _render_report_412_md(payload))
    return payload


def write_manifest_412(out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"task": "412 manifest", "script_sha256": sha_file(__file__), "n_files": 0, "files": {}}
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(out_dir)
        if rel.as_posix() == "manifest_412.json" or rel.parts[0] == "logs":
            continue
        if p.name.endswith(".tmp") or ".tmp." in p.name:
            continue
        rec = {"bytes": int(p.stat().st_size), "sha256": sha_file(p)}
        if p.suffix == ".npy":
            a = np.load(p, mmap_mode="r", allow_pickle=False)
            rec["shape"] = list(a.shape); rec["dtype"] = str(a.dtype)
        manifest["files"][rel.as_posix()] = rec
    manifest["n_files"] = len(manifest["files"])
    atomic_json(out_dir / "manifest_412.json", manifest)
    return manifest


# ================================================================== AST builder audit
def ast_audit_builder_412(path):
    src = Path(path).read_text(encoding="utf-8"); tree = ast.parse(src)
    bad_imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0].lower() in FULL_FORBIDDEN_IMPORTS:
                    bad_imports.append(a.name)
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0].lower() in FULL_FORBIDDEN_IMPORTS:
            bad_imports.append(node.module)
    forbidden_args = {"y", "labels", "label", "folds", "fold_id", "target", "attrition", "anchor", "a1", "a2",
                      "v2", "v2_oof", "y_path", "folds_path", "y_train"}
    forbidden_name_consts = {"Y_PATH", "FOLDS_PATH", "A1_OOF", "A2_OOF", "TRACK16_OOF", "TRACK22_OOF",
                             "V2_FOLD0_VAL", "V2_MANIFEST", "Y_SHA", "FOLDS_SHA"}
    bad_args = []; bad_names = []; bad_calls = []; bad_strings = []
    found_funcs = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name not in ROLE1_FUNCS:
            continue
        found_funcs.add(node.name)
        argnames = {a.arg for a in node.args.args} | {a.arg for a in node.args.kwonlyargs}
        if argnames & forbidden_args:
            bad_args.append((node.name, sorted(argnames & forbidden_args)))
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name):
                if sub.id in forbidden_name_consts or sub.id in forbidden_args:
                    bad_names.append((node.name, sub.id))
            elif isinstance(sub, ast.Attribute):
                if sub.attr in forbidden_name_consts:
                    bad_names.append((node.name, sub.attr))
            elif isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Attribute) and sub.func.attr in ("read_csv", "read_table", "read_parquet"):
                    bad_calls.append((node.name, sub.func.attr))
    missing = sorted(ROLE1_FUNCS - found_funcs)
    ok = not bad_imports and not bad_args and not bad_names and not bad_calls and not bad_strings and not missing
    return {"ok": bool(ok), "bad_imports": bad_imports, "bad_args": bad_args, "bad_names": bad_names,
            "bad_calls": bad_calls, "bad_strings": bad_strings, "missing_role1_funcs": missing,
            "role1_funcs_checked": sorted(found_funcs),
            "policy": "builder functions have zero tabpfn/network/submission/target-label reads; no CSV/labels/folds/anchors"}


# ================================================================== production
def run_production_412(args):
    t0 = time.time()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else OUT_DEFAULT
    out_dir.mkdir(parents=True, exist_ok=True)
    logp = out_dir / "logs" / "412.log"; logp.parent.mkdir(parents=True, exist_ok=True)
    def lg(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(logp, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    role1_dirs = [x.strip() for x in str(args.role1_dirs or "").split(",") if x.strip()]
    if len(role1_dirs) < 2:
        raise SystemExit("[412] --role1-dirs requires comma-separated M=2..4 #410 output directories")
    aud = ast_audit_builder_412(__file__)
    if not aud["ok"]:
        raise RuntimeError(f"[412] AST builder audit failed: {aud}")
    lg(f"[412] START role1_dirs={role1_dirs} v19_dir={args.v19_dir} out_dir={out_dir} AST_OK")
    build = build_views_412(role1_dirs, args.v19_dir, out_dir, expected_counts=(N_TRAIN, N_TEST), write=True)
    for v, rec in build["views"].items():
        lg(f"[412] BUILT {v} width={rec['width']} train={rec['train_path']} manifest={rec['manifest_path']}")
    refs = load_proxy_references_412(args.v19_dir)
    v19_dir = Path(args.v19_dir)
    view_specs = {v: {"manifest": str(out_dir / f"{v}_manifest.json"), "train": str(out_dir / f"{v}_train.npy"),
                      "audit": str(out_dir / f"{v}_role1_audit.json")} for v in CANDIDATE_VIEWS}
    view_specs[V19_VIEW] = {"manifest": str(v19_dir / f"{V19_VIEW}_manifest.json"),
                            "train": str(v19_dir / f"{V19_VIEW}_train.npy"),
                            "audit": str(v19_dir / f"{V19_VIEW}_role1_audit.json")}
    lg(f"[412] proxy gate START views={list(view_specs.keys())} fold0 val={(refs['folds'] == 0).sum()}")
    payload = run_proxy_gate_412(view_specs, refs, out_dir, build_meta=build, write=True)
    man = write_manifest_412(out_dir)
    for v in CANDIDATE_VIEWS + [V19_VIEW]:
        p = payload["views"][v]["proxy_fold0"]["primary"]
        lg(f"[412] PROXY {v} w={payload['views'][v]['width']} blend={p['proxy_fold0_auc']:.6f} "
           f"SpV2={p['spearman_vs_V2']:.4f} SpV19={p['spearman_vs_V19']:.4f} SpA1={p['spearman_vs_A1']:.4f} "
           f"SpA2={p['spearman_vs_A2']:.4f} dA1={p['best_direct_delta_u_vs_A1']:+.3f} dA2={p['best_direct_delta_u_vs_A2']:+.3f} "
           f"dT16={p['best_direct_delta_u_vs_Track_16u']:+.3f} dT22={p['best_direct_delta_u_vs_Track_22u']:+.3f}")
    lg(f"[412] COMPLETE elapsed={time.time() - t0:.1f}s manifest_files={man['n_files']} report={out_dir / 'report_412.md'}")


# ================================================================== CPU-only selftest
def _synth_v19_and_role1_412(work):
    rng = np.random.default_rng(412)
    n_tr, n_te = 600, 150
    # synthetic y and canonical 5-fold split
    from sklearn.model_selection import StratifiedKFold
    y = rng.integers(0, 2, size=n_tr).astype(np.int64)
    folds = np.zeros(n_tr, np.int64)
    for k, (_a, ib) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n_tr, dtype=np.int8), y)):
        folds[ib] = k
    # V19 synthetic: RAW27 first 27 with signal in age (col0), other columns random float32
    v19_names = list(RAW27) + [f"v19_col_{i:03d}" for i in range(134 - 27)]
    Vtr = rng.normal(size=(n_tr + n_te, 134)).astype(np.float32)
    # latent y for test half to make age signal; only train y known to gate; test age signal irrelevant
    y_all = y.copy()
    Vtr[:n_tr, 0] = (y * 1.5 + rng.normal(scale=0.4, size=n_tr)).astype(np.float32)
    Vtr[n_tr:, 0] = rng.normal(size=n_te).astype(np.float32)
    # ensure unique/nonconstant columns
    Vtr += (rng.random(Vtr.shape).astype(np.float32) - 0.5) * 0.05
    train = np.ascontiguousarray(Vtr[:n_tr], np.float32); test = np.ascontiguousarray(Vtr[n_tr:], np.float32)
    vdir = work / "v19"; vdir.mkdir(parents=True, exist_ok=True)
    tp = vdir / f"{V19_VIEW}_train.npy"; ep = vdir / f"{V19_VIEW}_test.npy"
    s_tr = atomic_npy(tp, train, np.float32); s_te = atomic_npy(ep, test, np.float32)
    man = {"view": V19_VIEW, "width": 134, "n_train": n_tr, "n_test": n_te, "dtype": "float32",
           "feature_names": v19_names, "train_columns": v19_names, "deploy_columns": v19_names,
           "categorical_indices": RAW27_CAT_IDX, "categorical_columns": [v19_names[i] for i in RAW27_CAT_IDX],
           "sha256_train": s_tr, "sha256_test": s_te, "label_free": True, "role1_audit": True}
    atomic_json(vdir / f"{V19_VIEW}_manifest.json", man)
    # synthetic #410 role1 dirs for four scales (tiny); values random with nonzero variance
    role1 = {}
    scales = [("small", "Small"), ("medium", "Med"), ("large", "Large"), ("neo", "Neo")]
    dirs = []
    for tag, disp in scales:
        d = work / f"role1_{tag}"; d.mkdir(parents=True, exist_ok=True); dirs.append(str(d))
        prefix = f"410_{tag}_stage1_orig5k_k2_role1"
        arrs = {}
        for split, n in (("train", n_tr), ("test", n_te)):
            arrs[split] = {
                "row_llr": (rng.normal(size=n) * 0.3).astype(np.float64),
                "field_llr": rng.normal(size=(n, 27)).astype(np.float32),
                "field_surprisal": rng.normal(loc=3.0, scale=0.5, size=(n, 27)).astype(np.float32),
                "nll_stats": np.abs(rng.normal(loc=1.0, scale=0.5, size=(n, 4))).astype(np.float32),
            }
            # make row_llr weakly correlated with signal
            if split == "train":
                arrs[split]["row_llr"] += 0.15 * y
            for kind, arr in arrs[split].items():
                atomic_npy(d / f"{prefix}_{split}_{kind}.npy", arr, dtype=arr.dtype)
        role1[disp] = arrs
    return y, folds, vdir, role1, dirs, n_tr, n_te, v19_names


def selftest():
    t0 = time.perf_counter(); checks = []
    def chk(name, ok, info=""):
        checks.append({"name": name, "passed": bool(ok), "info": str(info)})
        print(f"[412 selftest] {'PASS' if ok else 'FAIL'} {name} {info}", flush=True)
        if not ok:
            raise AssertionError(f"[412] selftest FAILED {name}: {info}")
    SELFTEST_DIR.mkdir(parents=True, exist_ok=True)
    work = SELFTEST_DIR / "work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    out_before = ({p.name: (int(p.stat().st_size), int(p.stat().st_mtime_ns)) for p in OUT_DEFAULT.iterdir() if p.is_file()}
                  if OUT_DEFAULT.is_dir() else {})
    # 0 AST builder audit + defaults
    aud = ast_audit_builder_412(__file__)
    assert aud["ok"], aud
    assert len(V19_12_SURPRISAL_FIELDS) == 12 and len(set(V19_12_SURPRISAL_FIELDS)) == 12
    assert all(c in RAW27 for c in V19_12_SURPRISAL_FIELDS)
    assert PROXY_RIDGE_ALPHA == 10.0
    assert PROXY_LGB_PARAMS["n_estimators"] == 300 and PROXY_LGB_PARAMS["max_depth"] == 3
    assert PROXY_LGB_PARAMS["num_leaves"] == 7 and PROXY_LGB_PARAMS["learning_rate"] == 0.05
    assert PROXY_LGB_PARAMS["min_child_samples"] == 120 and PROXY_LGB_PARAMS["colsample_bytree"] == 0.7
    assert PROXY_LGB_PARAMS["reg_lambda"] == 5.0 and PROXY_LGB_PARAMS["random_state"] == 42
    chk("0_ast_builder_clean_zero_tabpfn_network_submission_target_label_reads_and_proxy_defaults", True,
        {"ast_builder_ok": True, "role1_funcs_checked": len(aud["role1_funcs_checked"]),
         "ridge_alpha": PROXY_RIDGE_ALPHA, "lgbm": {k: PROXY_LGB_PARAMS[k] for k in
         ("n_estimators", "learning_rate", "max_depth", "num_leaves", "min_child_samples", "colsample_bytree", "reg_lambda")},
         "v19_surprisal_fields": V19_12_SURPRISAL_FIELDS})

    y, folds, vdir, role1_all, dirs, n_tr, n_te, v19_names = _synth_v19_and_role1_412(work)
    # check M=2 and M=4 construction widths + cat/raw27 invariants (in-memory subsets)
    v19 = load_v19_assets_412(vdir, expected_counts=(n_tr, n_te))
    for subset, exp in ((["Large", "Med"], {V24_VIEW: 160, V25_VIEW: 180, V26_VIEW: 134}),
                        (["Large", "Med", "Small", "Neo"], {V24_VIEW: 229, V25_VIEW: 189, V26_VIEW: 134})):
        rsub = {s: role1_all[s] for s in subset}
        for view, w in exp.items():
            Xtr, Xte, names, origin = construct_view_412(view, rsub, v19, n_tr, n_te)
            assert Xtr.shape == (n_tr, w) and Xte.shape == (n_te, w) and len(names) == w, (subset, view, Xtr.shape, w)
            assert names[:27] == RAW27 and names == list(dict.fromkeys(names))
    # build all 3 views for M=3 S/M/L (main path via dirs)
    outv = work / "views"
    build = build_views_412(dirs[:3], vdir, outv, expected_counts=(n_tr, n_te), write=True)
    expected_w = {V24_VIEW: 221, V25_VIEW: 184, V26_VIEW: 134}
    for view, w in expected_w.items():
        tp = outv / f"{view}_train.npy"; ep = outv / f"{view}_test.npy"; mp = outv / f"{view}_manifest.json"
        ap = outv / f"{view}_role1_audit.json"
        assert tp.is_file() and ep.is_file() and mp.is_file() and ap.is_file()
        tr = np.load(str(tp), allow_pickle=False); te = np.load(str(ep), allow_pickle=False)
        assert tr.dtype == np.float32 and te.dtype == np.float32 and tr.shape == (n_tr, w) and te.shape == (n_te, w)
        assert np.isfinite(tr).all() and np.isfinite(te).all()
        man = json.loads(mp.read_text(encoding="utf-8")); audit = json.loads(ap.read_text(encoding="utf-8"))
        assert man["width"] == w and man["categorical_indices"] == RAW27_CAT_IDX and man["feature_names"][:27] == RAW27
        assert man["feature_names"] == list(man["train_columns"]) == list(man["deploy_columns"])
        assert man["sha256_train"] == sha_file(tp) and man["sha256_test"] == sha_file(ep)
        assert man["label_free"] is True and man["role1_audit"] is True and audit["all_checks_true"] is True
        assert len(set(man["feature_names"])) == w
        if view == V25_VIEW:
            v19tr = np.load(str(vdir / f"{V19_VIEW}_train.npy"), allow_pickle=False)
            v19te = np.load(str(vdir / f"{V19_VIEW}_test.npy"), allow_pickle=False)
            assert np.array_equal(tr[:, :134], v19tr) and np.array_equal(te[:, :134], v19te)
        else:
            v19tr = np.load(str(vdir / f"{V19_VIEW}_train.npy"), allow_pickle=False)
            v19te = np.load(str(vdir / f"{V19_VIEW}_test.npy"), allow_pickle=False)
            assert np.array_equal(tr[:, :27], v19tr[:, :27]) and np.array_equal(te[:, :27], v19te[:, :27])
    chk("1_v19_plus_50k_role1_builder_M2_M3_M4_support_WIDTHS_RAW27_catidx_audits_manifests", True,
        {"M3_widths": expected_w, "M2_widths": {V24_VIEW: 160, V25_VIEW: 180, V26_VIEW: 134},
         "M4_widths": {V24_VIEW: 229, V25_VIEW: 189, V26_VIEW: 134},
         "V25_row_range_175_195": True, "V26_row_range_130_140": True,
         "cat_idx": RAW27_CAT_IDX, "v19_surprisal_fields": V19_12_SURPRISAL_FIELDS})

    # synthetic references for proxy gate (tiny, exact 351c gate code path)
    rng = np.random.default_rng(4122)
    def _ref_y(signal_y, noise): return (signal_y * 1.0 + rng.normal(scale=noise, size=n_tr)).astype(np.float64)
    refs = {
        "y": y, "folds": folds,
        "a1_oof": _ref_y(y, 0.8), "a2_oof": _ref_y(y, 0.85),
        "track16_oof": _ref_y(y, 0.9), "track22_oof": _ref_y(y, 0.95),
        "v2_oof": _ref_y(y, 0.7), "v2_names": list(RAW27) + [f"v2_extra_{i}" for i in range(15)],
        "meta": {"synthetic_selftest": True, "n_train": n_tr, "n_test": n_te},
    }
    view_specs = {v: {"manifest": str(outv / f"{v}_manifest.json"), "train": str(outv / f"{v}_train.npy"),
                      "audit": str(outv / f"{v}_role1_audit.json")} for v in CANDIDATE_VIEWS}
    view_specs[V19_VIEW] = {"manifest": str(vdir / f"{V19_VIEW}_manifest.json"),
                            "train": str(vdir / f"{V19_VIEW}_train.npy"),
                            "audit": str(vdir / f"{V19_VIEW}_role1_audit.json")}
    (outv / "logs").mkdir(parents=True, exist_ok=True)
    (outv / "logs" / "412.log").write_text("[412] selftest log\n", encoding="utf-8")
    payload = run_proxy_gate_412(view_specs, refs, outv, build_meta=build, write=True)
    for v in CANDIDATE_VIEWS + [V19_VIEW]:
        assert v in payload["views"]
        p = payload["views"][v]["proxy_fold0"]
        for k in ("auc_ridge", "auc_lgb", "auc_blend"):
            assert np.isfinite(p[k])
        for rname in ("V2", "V19", "A1", "A2"):
            assert rname in p["spearman_primary_blend"] and np.isfinite(p["spearman_primary_blend"][rname])
        for aname in ("A1", "A2", "Track_16u", "Track_22u"):
            assert ("direct_best_vs_" + aname) in p
            assert np.isfinite(p["direct_best_vs_" + aname]["best_delta_u"])
    assert abs(payload["views"][V19_VIEW]["proxy_fold0"]["spearman_primary_blend"]["V19"] - 1.0) < 1e-12
    assert (outv / "report_412.json").is_file() and (outv / "report_412.md").is_file()
    rj = json.loads((outv / "report_412.json").read_text(encoding="utf-8"))
    assert rj["zero_tabpfn_api_calls"] is True and rj["no_training_on_local_gpu"] is True and rj["ast_builder_audit"]["ok"] is True
    assert set(rj["views"].keys()) == set(CANDIDATE_VIEWS + [V19_VIEW])
    man412 = write_manifest_412(outv)
    mj = json.loads((outv / "manifest_412.json").read_text(encoding="utf-8"))
    assert mj["script_sha256"] == sha_file(__file__) == rj["script_sha256"]
    assert "report_412.json" in mj["files"] and "report_412.md" in mj["files"]
    assert "manifest_412.json" not in mj["files"]
    assert not any(k.startswith("logs/") for k in mj["files"])
    for view in CANDIDATE_VIEWS:
        assert f"{view}_train.npy" in mj["files"] and f"{view}_test.npy" in mj["files"]
    for rel, rec in mj["files"].items():
        p = outv / rel
        assert p.is_file() and sha_file(p) == rec["sha256"], (rel, rec["sha256"])
    chk("2_proxy_gate_exact_351c_cpu_fold0_and_report_manifest_SHA", True,
        {"views": list(rj["views"].keys()), "V19_blend_auc": round(rj["views"][V19_VIEW]["proxy_fold0"]["auc_blend"], 6),
         "n_manifest_files": int(mj["n_files"]), "report_sha": rj["script_sha256"][:12],
         "synthetic_n_train": n_tr, "synthetic_n_test": n_te})

    try:
        del v19
    except Exception:
        pass
    gc.collect()
    shutil.rmtree(work, ignore_errors=True)
    out_after = ({p.name: (int(p.stat().st_size), int(p.stat().st_mtime_ns)) for p in OUT_DEFAULT.iterdir() if p.is_file()}
                 if OUT_DEFAULT.is_dir() else {})
    assert out_before == out_after
    report = {"task": "412 selftest", "checks": checks, "n_checks": len(checks),
              "n_pass": len(checks), "n_fail": 0, "selftest": "PASS", "script_sha256": sha_file(__file__),
              "elapsed_seconds": round(time.perf_counter() - t0, 3),
              "selftest_cfg_note": "CPU-only synthetic tiny V19(134)+#410(4 scales) builder M=2/3/4 width/AST/audit + exact #351c Ridge/LGBM Fold-0 proxy gate on synthetic 600/150 rows; production uses 699,689/299,867 and exact #410/V19 dirs.",
              "results": {"ast_builder_ok": True, "M3_widths": expected_w, "n_manifest_files": int(mj["n_files"])}}
    atomic_json(SELFTEST_JSON, report)
    print(f"[412 selftest] ALL {report['n_pass']}/{report['n_checks']} PASS elapsed={report['elapsed_seconds']}s report={SELFTEST_JSON}", flush=True)
    return report


# ================================================================== CLI
def build_parser():
    ap = argparse.ArgumentParser(description="#412 Role-1 V19-family 50k TabPFN views + exact #351c FREE CPU Fold-0 proxy gate")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--role1-dirs", default=None, help="comma-separated dirs containing #410 outputs (M=2..4 scales)")
    ap.add_argument("--v19-dir", default=str(V19_DIR_DEFAULT))
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT))
    return ap


def main():
    args = build_parser().parse_args()
    if args.selftest:
        selftest(); return
    if not args.role1_dirs:
        raise SystemExit("[412] --role1-dirs required for production build/proxy")
    run_production_412(args)


if __name__ == "__main__":
    main()
