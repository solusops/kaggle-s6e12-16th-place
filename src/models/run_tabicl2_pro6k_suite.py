#!/usr/bin/env python3
"""Exact Deotte S6E10 full-559k-context zero-shot TFM suite for S6E12 on 96GB RTX PRO 6000.

Supports:
  --model tabicl2  (jingang/TabICL tabicl-classifier-v2-20260212.ckpt, 8 members, COL_CONFIG use_amp=False)
  --model limix2   (stable-ai/LimiX-2 LimiX-2.ckpt, limix_cache.py, 8 light pipelines [0,4,8,13,20,24,27,31])
  --model mitra2   (autogluon/mitra-classifier-2 Tab2D, mitra_cache.py, 8 members, fp16 + fp32 logits)
  --folds 0,1,2,3,4
  --tag raw27 (or custom tag when --extra-npz is supplied)
  --extra-npz PATH (optional Role-1 .npz with X_train (699689, D) and X_test (299867, D) float32)
  --kaggle-dataset anshumansingh001/s6e12-pro6k-tabicl2-raw27 (auto-upload after assembly & per-fold checkpoint)
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit as sp_logit
from sklearn.metrics import roc_auc_score

RAW27 = [
    "age", "job_level", "monthly_income", "stock_option_level", "salary_hike_pct", "years_at_company",
    "total_working_years", "years_since_promotion", "num_prior_companies", "commute_minutes",
    "overtime_hours_per_week", "business_travel_days_per_year", "training_hours", "manager_support_score",
    "burnout_score", "engagement_score", "work_life_balance_score", "performance_rating", "last_review_score",
    "perceived_ai_job_risk", "gender", "marital_status", "education_level", "department", "job_role",
    "work_mode", "uses_ai_tools_at_work",
]
CAT_COLS = ("gender", "marital_status", "education_level", "department", "job_role", "work_mode", "uses_ai_tools_at_work")
N_TRAIN, N_TEST = 699_689, 299_867
EPS = 1e-7


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def safe_logit(p: np.ndarray) -> np.ndarray:
    return sp_logit(np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS))


def load_s6e12_raw27(data_dir: Path, folds_path: Path, extra_npz: Path | None = None):
    tr = pd.read_csv(data_dir / "train.csv")
    te = pd.read_csv(data_dir / "test.csv")
    assert len(tr) == N_TRAIN and len(te) == N_TEST, f"Bad shapes {len(tr)}/{len(te)}"
    y_raw = tr["attrition"].astype(str).str.strip().str.lower()
    y = y_raw.map({"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0})
    assert y.notna().all(), "Unknown target values"
    y = y.astype(np.int64).to_numpy()
    folds = np.load(folds_path).astype(np.int64)
    assert folds.shape == (N_TRAIN,) and set(np.unique(folds).tolist()) == {0, 1, 2, 3, 4}

    tr_x = tr[RAW27].copy()
    te_x = te[RAW27].copy()
    for c in CAT_COLS:
        s_tr = tr_x[c].astype(str)
        s_te = te_x[c].astype(str)
        levels = sorted(set(s_tr.unique()) | set(s_te.unique()))
        mp = {v: i for i, v in enumerate(levels)}
        tr_x[c] = s_tr.map(mp).astype(np.float32)
        te_x[c] = s_te.map(mp).astype(np.float32)
    X = tr_x.to_numpy(dtype=np.float32)
    Xt = te_x.to_numpy(dtype=np.float32)
    if extra_npz is not None:
        z = np.load(extra_npz)
        ex_tr = np.asarray(z["X_train"], dtype=np.float32)
        ex_te = np.asarray(z["X_test"], dtype=np.float32)
        assert ex_tr.shape[0] == N_TRAIN and ex_te.shape[0] == N_TEST and ex_tr.shape[1] == ex_te.shape[1]
        assert np.isfinite(ex_tr).all() and np.isfinite(ex_te).all()
        X = np.concatenate([X, ex_tr], axis=1)
        Xt = np.concatenate([Xt, ex_te], axis=1)
        log(f"Appended extra Role-1 features {ex_tr.shape[1]} -> total D={X.shape[1]}")
    log(f"Loaded X={X.shape} Xt={Xt.shape} pos_rate={y.mean():.6f}")
    return X, Xt, y, folds


def run_tabicl2(Xc, yc, Xq, fold: int, ckpt: str, n_estimators: int = 8):
    import torch
    from tabicl import TabICLClassifier
    torch.cuda.reset_peak_memory_stats()
    clf = TabICLClassifier(
        n_estimators=n_estimators,
        batch_size=1,
        kv_cache=False,
        model_path=ckpt,
        allow_auto_download=False,
        device="cuda",
        random_state=42 + fold,
        inference_config={"COL_CONFIG": {"use_amp": False}},
    )
    clf.fit(Xc, yc)
    p = np.asarray(clf.predict_proba(Xq))[:, 1].astype(np.float64)
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    del clf
    gc.collect()
    torch.cuda.empty_cache()
    return p, peak_gb


def run_limix2(Xc, yc, Xq, fold: int, model_path: str, cfg: dict, limix_repo: str):
    import torch
    from inference.predictor import LimiXPredictor
    torch.cuda.reset_peak_memory_stats()
    pred = LimiXPredictor(
        device=torch.device("cuda"),
        model_path=model_path,
        inference_config=cfg,
        seed=42 + fold,
        test_batch_size=16384,
        preprocess_num_jobs=8,
        mix_precision=True,
    )
    p = np.asarray(pred.predict(Xc, yc, Xq, task_type="Classification"))[:, 1].astype(np.float64)
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    del pred
    gc.collect()
    torch.cuda.empty_cache()
    return p, peak_gb


def run_mitra2(model, Xc, yc, Xq, fold: int, n_members: int = 8, chunk: int = 32768):
    import torch
    from autogluon.tabular.models.mitra._internal.config.enums import Task
    from autogluon.tabular.models.mitra._internal.data.preprocessor import Preprocessor
    from mitra_cache import forward

    torch.cuda.reset_peak_memory_stats()
    probs = []
    for m in range(n_members):
        t0 = time.time()
        pre = Preprocessor(
            dim_embedding=None, n_classes=10, dim_output=10,
            use_quantile_transformer=False, use_feature_count_scaling=False,
            use_random_transforms=False, shuffle_classes=False, shuffle_features=False,
            random_mirror_x=True, random_mirror_regression=True, task=Task.CLASSIFICATION,
        )
        np.random.seed(10007 * (42 + fold) + m)
        pre.fit(Xc.copy(), yc)
        xs = pre.transform_X(Xc.copy())
        ys = pre.transform_y(yc.copy())
        xq = pre.transform_X(Xq.copy())
        s = torch.as_tensor(xs, device="cuda")[None]
        yt = torch.as_tensor(ys, device="cuda")[None]
        q = torch.as_tensor(xq, device="cuda")[None]
        logits = forward(model, s, yt, q, chunk=chunk, dtype=torch.float16, final_fp32=True)
        logits = logits[:, :2].double().cpu().numpy()
        p = np.exp(logits - logits.max(1, keepdims=True))
        probs.append((p / p.sum(1, keepdims=True))[:, 1])
        del s, yt, q, logits
        torch.cuda.empty_cache()
        log(f"  [mitra2 fold={fold}] member {m+1}/{n_members} done in {time.time()-t0:.1f}s")
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    return np.mean(probs, axis=0).astype(np.float64), peak_gb


def upload_kaggle(out_dir: Path, ds_id: str, msg: str):
    if not ds_id:
        return
    meta = {
        "title": ds_id.split("/")[-1],
        "id": ds_id,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (out_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    kbin = subprocess.run(["which", "kaggle"], capture_output=True, text=True).stdout.strip() or "/venv/main/bin/kaggle"
    r = subprocess.run([kbin, "datasets", "create", "-p", str(out_dir), "--dir-mode", "zip", "-q"], capture_output=True, text=True)
    if r.returncode != 0:
        r2 = subprocess.run([kbin, "datasets", "version", "-p", str(out_dir), "--dir-mode", "zip", "-m", msg, "-q"], capture_output=True, text=True)
        log(f"Kaggle version rc={r2.returncode} {r2.stdout.strip()} {r2.stderr.strip()}")
    else:
        log(f"Kaggle create rc=0 {r.stdout.strip()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["tabicl2", "limix2", "mitra2"])
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--data-dir", default="/workspace/tfm/data")
    ap.add_argument("--folds-path", default="/workspace/tfm/folds_skf5_seed42.npy")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="raw27")
    ap.add_argument("--extra-npz", default="")
    ap.add_argument("--limix-repo", default="/workspace/tfm/LimiX")
    ap.add_argument("--cache-dir", default="/workspace/tfm/cache_mods")
    ap.add_argument("--n-estimators", type=int, default=8)
    ap.add_argument("--kaggle-dataset", default="")
    args = ap.parse_args()

    import torch
    log(f"GPU: {torch.cuda.get_device_name(0)} VRAM={torch.cuda.get_device_properties(0).total_memory/1024**3:.1f}GB")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    extra_npz = Path(args.extra_npz) if args.extra_npz else None
    X, Xt, y, folds = load_s6e12_raw27(Path(args.data_dir), Path(args.folds_path), extra_npz=extra_npz)
    fold_ids = [int(x) for x in args.folds.split(",") if x.strip()]

    # Model-specific setup
    ckpt = None
    limix_cfg = None
    mitra_model = None
    if args.model == "tabicl2":
        from huggingface_hub import hf_hub_download
        ckpt = hf_hub_download("jingang/TabICL", "tabicl-classifier-v2-20260212.ckpt")
        log(f"TabICLv2 ckpt={ckpt}")
    elif args.model == "limix2":
        for k, v in (("RANK", "0"), ("WORLD_SIZE", "1"), ("MASTER_ADDR", "127.0.0.1"), ("MASTER_PORT", "29500")):
            os.environ.setdefault(k, v)
        sys.path.insert(0, args.limix_repo)
        sys.path.insert(0, args.cache_dir)
        import limix_cache
        from huggingface_hub import hf_hub_download
        limix_cache.install(65536)
        ckpt = hf_hub_download(repo_id="stable-ai/LimiX-2", filename="LimiX-2.ckpt")
        limix_cfg = json.load(open(f"{args.limix_repo}/config/cls_default_noretrieval_v2.json"))
        limix_cfg["pipelines"] = [limix_cfg["pipelines"][i] for i in [0, 4, 8, 13, 20, 24, 27, 31]]
        log(f"LimiX-2 ckpt={ckpt} pipelines=8")
    elif args.model == "mitra2":
        sys.path.insert(0, args.cache_dir)
        from autogluon.tabular.models.mitra._internal.models.tab2d import Tab2D
        from huggingface_hub import snapshot_download
        mitra_model = Tab2D.from_pretrained(snapshot_download("autogluon/mitra-classifier-2"), device="cuda").to("cuda").eval()
        log("Mitra-v2 Tab2D loaded")

    fold_reports = {}
    for k in fold_ids:
        vp = out_dir / f"fold{k}_val_prob.npy"
        tp = out_dir / f"fold{k}_test_prob.npy"
        if vp.exists() and tp.exists():
            val_p = np.load(vp)
            auc_k = float(roc_auc_score(y[folds == k], val_p))
            log(f"[{args.model}] fold={k} RESUMED AUC={auc_k:.7f}")
            fold_reports[str(k)] = {"auc": auc_k, "resumed": True}
            continue
        tr_m = folds != k
        va_m = folds == k
        nv = int(va_m.sum())
        Xq = np.concatenate([X[va_m], Xt], axis=0)
        t0 = time.time()
        log(f"[{args.model}] START fold={k} context={int(tr_m.sum())} query={len(Xq)} D={X.shape[1]}")
        if args.model == "tabicl2":
            p_all, peak_gb = run_tabicl2(X[tr_m], y[tr_m], Xq, k, ckpt, n_estimators=args.n_estimators)
        elif args.model == "limix2":
            p_all, peak_gb = run_limix2(X[tr_m], y[tr_m], Xq, k, ckpt, limix_cfg, args.limix_repo)
        else:
            p_all, peak_gb = run_mitra2(mitra_model, X[tr_m], y[tr_m], Xq, k, n_members=args.n_estimators)
        dt = time.time() - t0
        val_p = p_all[:nv]
        test_p = p_all[nv:]
        assert np.isfinite(val_p).all() and np.isfinite(test_p).all(), f"Non-finite output fold={k}"
        auc_k = float(roc_auc_score(y[va_m], val_p))
        val_l = safe_logit(val_p)
        test_l = safe_logit(test_p)
        std_r = float(test_l.std() / max(val_l.std(), 1e-12))
        np.save(vp, val_p.astype(np.float64))
        np.save(tp, test_p.astype(np.float64))
        np.save(out_dir / f"fold{k}_val_logit.npy", val_l.astype(np.float64))
        np.save(out_dir / f"fold{k}_test_logit.npy", test_l.astype(np.float64))
        fold_reports[str(k)] = {
            "auc": auc_k, "elapsed_s": round(dt, 1), "peak_vram_gb": round(peak_gb, 2),
            "std_ratio_logit": round(std_r, 5), "val_min": float(val_p.min()), "val_max": float(val_p.max()),
        }
        log(f"[{args.model}] DONE fold={k} AUC={auc_k:.7f} stdR={std_r:.5f} peak_vram={peak_gb:.2f}GB time={dt:.1f}s")
        (out_dir / "progress.json").write_text(json.dumps(fold_reports, indent=2), encoding="utf-8")

    # Assemble if all 5 folds exist
    if all((out_dir / f"fold{k}_val_prob.npy").exists() and (out_dir / f"fold{k}_test_prob.npy").exists() for k in range(5)):
        oof_p = np.zeros(N_TRAIN, dtype=np.float64)
        oof_l = np.zeros(N_TRAIN, dtype=np.float64)
        test_folds_p = np.zeros((5, N_TEST), dtype=np.float64)
        test_folds_l = np.zeros((5, N_TEST), dtype=np.float64)
        f_aucs = []
        for k in range(5):
            va_m = folds == k
            vp = np.load(out_dir / f"fold{k}_val_prob.npy")
            tp = np.load(out_dir / f"fold{k}_test_prob.npy")
            vl = safe_logit(vp)
            tl = safe_logit(tp)
            oof_p[va_m] = vp
            oof_l[va_m] = vl
            test_folds_p[k] = tp
            test_folds_l[k] = tl
            f_aucs.append(float(roc_auc_score(y[va_m], vp)))
        test_p = test_folds_p.mean(axis=0)
        test_l = test_folds_l.mean(axis=0)
        full_auc_p = float(roc_auc_score(y, oof_p))
        full_auc_l = float(roc_auc_score(y, oof_l))
        std_r = float(test_l.std() / max(oof_l.std(), 1e-12))
        pfx = f"pro6k_{args.model}_{args.tag}"
        np.save(out_dir / f"{pfx}_oof_prob.npy", oof_p)
        np.save(out_dir / f"{pfx}_oof_logit.npy", oof_l)
        np.save(out_dir / f"{pfx}_test_folds_prob.npy", test_folds_p)
        np.save(out_dir / f"{pfx}_test_prob.npy", test_p)
        np.save(out_dir / f"{pfx}_test_logit.npy", test_l)
        report = {
            "model": args.model, "tag": args.tag, "n_features": int(X.shape[1]),
            "context_rows": "full_outer_train_559751",
            "full_oof_auc_prob": full_auc_p, "full_oof_auc_logit": full_auc_l,
            "fold_aucs": f_aucs, "mean_fold_auc": float(np.mean(f_aucs)),
            "std_ratio_logit": std_r, "folds": fold_reports,
            "sha256": {f.name: sha_file(f) for f in sorted(out_dir.glob(f"{pfx}_*.npy"))},
        }
        (out_dir / f"report_{pfx}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        log(f"[{args.model}] ASSEMBLED FULL 5-FOLD OOF_AUC(prob)={full_auc_p:.7f} OOF_AUC(logit)={full_auc_l:.7f} mean_fold={np.mean(f_aucs):.7f} stdR={std_r:.5f}")
        if args.kaggle_dataset:
            upload_kaggle(out_dir, args.kaggle_dataset, f"{pfx} full 5fold auc={full_auc_p:.6f}")


if __name__ == "__main__":
    main()
