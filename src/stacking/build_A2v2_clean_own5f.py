import sys, json, hashlib, pathlib, time, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from scipy.stats import spearmanr, norm

t0 = time.time()
root = pathlib.Path(r"I:\competitions\employee_attrition")
out_dir = root / "submissions_final_20261231"
sys.path.insert(0, str(root / "_tmp/codex_pfn_error_1230"))
from weight import tools, report, N, M, y, f, fold, residual, gauss

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()

sub_sample = pd.read_csv(root / "data_raw/sample_submission.csv")
ids_test = sub_sample["id"].to_numpy()
assert len(ids_test) == M

segs = fold + [np.arange(N, N + M)]
f7 = np.zeros(N, dtype=int); f2026 = np.zeros(N, dtype=int)
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=7).split(np.zeros(N), y)): f7[va] = k
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=2026).split(np.zeros(N), y)): f2026[va] = k

def wins3(vo, bo):
    w42 = sum(roc_auc_score(y[f==k], vo[f==k]) > roc_auc_score(y[f==k], bo[f==k]) for k in range(5))
    w7  = sum(roc_auc_score(y[f7==k], vo[f7==k]) > roc_auc_score(y[f7==k], bo[f7==k]) for k in range(5))
    w26 = sum(roc_auc_score(y[f2026==k], vo[f2026==k]) > roc_auc_score(y[f2026==k], bo[f2026==k]) for k in range(5))
    return f"{w42}/5·{w7}/5·{w26}/5"

def norm_s(v, sc): return sc * v / max(v[:N].std(), 1e-12)
def orth_z3(v, z0):
    out = np.empty_like(v)
    for j in segs:
        X = np.column_stack([np.ones(len(j)), z0[j], z0[j]**2, z0[j]**3])
        out[j] = v[j] - X @ np.linalg.lstsq(X, v[j], rcond=None)[0]
    return out
def res_term(m, z0, tag):
    out = np.empty(N + M)
    for j in segs: out[j] = residual((m[j] - z0[j]) * tag[j], m[j] - z0[j])
    return out

H, C = tools()
n24 = root / "agy_memory/night_20261224"
of_dir = root / "banks/darius_super/other_folds"
def load_g(op, tp=None):
    if tp is None: tp = op.with_name(op.name.replace("_oof", "_test"))
    return gauss(np.concatenate([np.load(op).ravel(), np.load(tp).ravel()]))
def load10(nm): return load_g(of_dir/"oof"/f"{nm}.npy", of_dir/"test"/f"{nm}.npy")

# Load exact base anchors
p_live = out_dir / "A1_26u_antiQ_absPFN_g3.npz"
p_c2   = out_dir / "A1_27u_C2_ZeroL2_10f_Super.npz"
p_a2   = out_dir / "A2_rebuilt_clean_absPFN_g3.npz"
b_live = np.load(p_live); c2_npz = np.load(p_c2); a2_npz = np.load(p_a2)
z_live = np.concatenate([b_live["oof"], b_live["test"]]).astype(np.float64)
z_c2   = np.concatenate([c2_npz["oof"], c2_npz["test"]]).astype(np.float64)
z_a2   = np.concatenate([a2_npz["oof"], a2_npz["test"]]).astype(np.float64)

# Ingredients
top9_names = [
    "superduperspacezebra_our10_k9_lgb_hpvte_et_d5", "superduperspacezebra_our10_k9_lgb_hpvte_std_d4",
    "superduperspacezebra_our10_k9_lgb_hpvte_gam_d3", "superduperspacezebra_our10_k34_lgb_hpvte_nll_et_d5",
    "superduperspacezebra_our10_k9_lgb_hpvte_gam_d4", "superduperspacezebra_our10_k34_xgb_hpvte_nll_d3",
    "superduperspacezebra_our10_k52_lgb_parzen_knn_et_d4", "superduperspacezebra_our10_k42_lgb_hpvte_nll_l4",
    "superduperspacezebra_our10_k52_xgb_parzen_knn_d4",
]
lo10_names = [
    "superduperspacezebra_our10_k1_ga2m_all351",
    "superduperspacezebra_our10_k1_gam_1d_huber",
    "superduperspacezebra_our10_k10_bpe_gam_1d",
    "superduperspacezebra_our10_k10_bpe_screened_ga2m",
    "superduperspacezebra_our10_k6_glm_elasticnet_2d",
    "superduperspacezebra_our10_k6_glm_sparse_2d_spline",
]
own_lo_paths = [
    n24/"clean_ebm_token_rnn_338/338_ebm_ga2m_60pairs_oof.npy",
    n24/"clean_cpu_exact_token_nb_sparse_pair_397/397_clean_sparse_exact_token_and_pair_l2lr_oof.npy",
    n24/"clean_esfree_gbdt_suite_320/320_clean_glm_tok_te_oof.npy",
    n24/"clean_esfree_gbdt_suite_320/320_clean_lgb_glmboost_l4_oof.npy",
    n24/"clean_deotte_combo_v2_332/332_nested_glm_v2_oof.npy",
    n24/"clean_cpu_semisup_soft_pl_999k_398/398_clean_semisup_soft_pl_999k_softbce_spline_gam_oof.npy",
    n24/"clean_cpu_ultrashallow_d2_l4_masaya764069_380/380_clean_ultrashallow_d2_glmstart_xgb_3s_oof.npy",
    n24/"clean_cpu_ultrashallow_d2_l4_masaya764069_380/380_clean_ultrashallow_l4_glmstart_lgb_3s_oof.npy",
    next((n24/"clean_cross_backbone_fieldllr_tabm_394").glob("*_oof.npy")),
]
hpv9     = np.mean([load10(nm) for nm in top9_names], axis=0)
lo_our10 = np.mean([load10(nm) for nm in lo10_names], axis=0)
own_lo   = np.mean([load_g(p) for p in own_lo_paths], axis=0)
lo_hyb   = 0.5 * lo_our10 + 0.5 * own_lo
g394     = load_g(next((n24/"clean_cross_backbone_fieldllr_tabm_394").glob("*_oof.npy")))

# New zero-peeking terms on C2
s_ho_hyb = norm_s(hpv9 - lo_hyb, 0.012)
s_ho_394 = norm_s(hpv9 - g394, 0.008)
s_g394z  = norm_s(-res_term(g394, z_c2, z_c2), 0.004)
s_tokhp  = norm_s(orth_z3(np.abs(H["token"] - hpv9), z_c2), 0.005)

def stage_candidate(name, z_base, base_ref, base_lb, base_name, components, flags, ingredients, sub5_or_sub2_oof):
    step = sum(v for _, v in components)
    z_fin = z_base + step
    # Convert z_fin[N:] to clean monotonic probability via norm.cdf (rank-invariant for ROC-AUC!)
    prob_test = norm.cdf(z_fin[N:])
    assert np.all(np.isfinite(z_fin)) and np.all(np.isfinite(prob_test))
    assert prob_test.min() > 0.0 and prob_test.max() < 1.0

    r = report(z_base, step)
    id7 = [(roc_auc_score(y[j], z_fin[:N][j]) - roc_auc_score(y[j], z_base[:N][j])) * 1e5 for j in np.array_split(np.arange(N), 7)]
    sp_test = float(spearmanr(z_fin[N:], z_base[N:]).statistic)
    r1 = np.argsort(np.argsort(z_base[N:]))
    r2 = np.argsort(np.argsort(z_fin[N:]))
    disp = np.abs(r2 - r1)
    med95 = [float(np.median(disp)), float(np.percentile(disp, 95))]

    csv_path = out_dir / f"{name}.csv"
    npz_path = out_dir / f"{name}.npz"
    js_path  = out_dir / f"{name}_verified.json"

    pd.DataFrame({"id": ids_test, "Attrition": prob_test}).to_csv(csv_path, index=False)
    save_dict = {"fold": f, "oof": z_fin[:N], "test": z_fin[N:], "step_oof": step[:N], "step_test": step[N:]}
    for k, v in components:
        save_dict[f"{k}_oof"] = v[:N]; save_dict[f"{k}_test"] = v[N:]
    np.savez_compressed(npz_path, **save_dict)

    cols = [base_name] + [k for k, _ in components]
    meta = {
        "name": name,
        "builder_script": str(out_dir / "build_C3_and_A2v2.py"),
        "base_ref": base_ref,
        "base_live_lb": base_lb,
        "provenance_flags": flags,
        "ingredients": ingredients,
        "train_columns": cols,
        "deploy_columns": cols,
        "base_oof": float(roc_auc_score(y, z_base[:N])),
        "final_oof": float(roc_auc_score(y, z_fin[:N])),
        "delta_vs_base_u": float(r["delta"]),
        "delta_vs_anchor_u": float((roc_auc_score(y, z_fin[:N]) - sub5_or_sub2_oof) * 1e5),
        "paired_se_u": float(r["paired_se"]),
        "z_score": float(r["delta"] / max(r["paired_se"], 1e-12)),
        "wins_3split_skf42_rs7_rs2026": wins3(z_fin[:N], z_base[:N]),
        "fold_u": [float(x) for x in r["fold"]],
        "id7_u": [float(x) for x in id7],
        "id7_wins": f"{sum(x>0 for x in id7)}/7",
        "reverse_u": float(r["reverse"]),
        "step_sdR": float(r["sdR"]),
        "rankR": float(r["rankR"]),
        "sp_test_vs_base": sp_test,
        "med95_rank_move": med95,
        "csv_sha256": sha256_file(csv_path),
        "npz_sha256": sha256_file(npz_path),
    }
    js_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"STAGED {name}: OOF={meta['final_oof']:.7f} | vs_base={meta['delta_vs_base_u']:+.3f}u +- {meta['paired_se_u']:.2f}u (z={meta['z_score']:+.2f}) | {meta['wins_3split_skf42_rs7_rs2026']} | {meta['id7_wins']} ID | rev={meta['reverse_u']:+.2f} | sdR={meta['step_sdR']:.3f} rkR={meta['rankR']:.3f} | sp_test={sp_test:.6f} | sha={meta['csv_sha256'][:16]}", flush=True)
    return meta

# 1) C3_ZeroDavut_Super (OOF ~0.8381366, +7.75u vs LIVE 0.83927, ZERO Davut, ZERO L2-fitted 10f, ZERO public 5f cherry-picking!)
c2_comps = [(k, np.concatenate([c2_npz[f"{k}_oof"], c2_npz[f"{k}_test"]]))
            for k in ["hpv12", "abstv", "sw408s", "pfn3", "aq3", "r_hpv_pf", "r_gpt_az", "r_tok_az", "r_tok_pf"]]

stage_candidate(
    name="A1_27u_C3_ZeroDavut_Super",
    z_base=z_live, base_ref=60784531, base_lb=0.83927, base_name="A1_26u_antiQ_absPFN_g3",
    components=c2_comps + [("ho_hpv9_minus_lo_hyb_012", s_ho_hyb), ("r_neg_g394_z_004", s_g394z), ("abs_tok_hpv9_005", s_tokhp)],
    flags={
        "contains_davut_l2": False,
        "contains_l2_fitted_10fold": False,
        "contains_zero_fit_hpvte9_10f": True,
        "contains_zero_fit_lo_our10_10f": True,
        "contains_public_5f_cherrypick": False,
        "contains_raw_feature_routing": False,
    },
    ingredients={
        "base_npz": str(p_live), "base_npz_sha256": sha256_file(p_live),
        "c2_npz": str(p_c2), "c2_npz_sha256": sha256_file(p_c2),
        "hpvte9_10f_zero_fit": top9_names,
        "lo_our10_10f_zero_fit": lo10_names,
        "own_lo_9_exact_skf5_42": [str(p.relative_to(n24)) for p in own_lo_paths],
        "extra_terms": ["+(hpv9 - 0.5*(lo_our10+own_lo)) @ 0.012 SD", "-(g394-z_c2)*z_c2 @ 0.004 SD", "+orth(|token - hpv9|) @ 0.005 SD"],
    },
    sub5_or_sub2_oof=0.8380010,
)

# 2) C3_ZeroDavut_HighParity (C2 + hpv9 - g394 [0.008, step sdR=0.965/0.957!] + -(g394-z)*z + |tok-hpv9|)
stage_candidate(
    name="A1_27u_C3_ZeroDavut_HighParity",
    z_base=z_live, base_ref=60784531, base_lb=0.83927, base_name="A1_26u_antiQ_absPFN_g3",
    components=c2_comps + [("ho_hpv9_minus_g394_008", s_ho_394), ("r_neg_g394_z_004", s_g394z), ("abs_tok_hpv9_005", s_tokhp)],
    flags={
        "contains_davut_l2": False,
        "contains_l2_fitted_10fold": False,
        "contains_zero_fit_hpvte9_10f": True,
        "contains_zero_fit_lo_our10_10f": False,
        "contains_public_5f_cherrypick": False,
        "contains_raw_feature_routing": False,
    },
    ingredients={
        "base_npz": str(p_live), "base_npz_sha256": sha256_file(p_live),
        "c2_npz": str(p_c2), "c2_npz_sha256": sha256_file(p_c2),
        "hpvte9_10f_zero_fit": top9_names,
        "own_g394_tabm": "clean_cross_backbone_fieldllr_tabm_394",
        "extra_terms": ["+(hpv9 - g394_tabm) @ 0.008 SD", "-(g394-z_c2)*z_c2 @ 0.004 SD", "+orth(|token - hpv9|) @ 0.005 SD"],
    },
    sub5_or_sub2_oof=0.8380010,
)

# 3) Track 1 Clean A2_rebuilt_clean_own5f_v2 (100% OWN exact SKF5-42, ZERO public, ZERO 10f, ZERO Davut, ZERO antiQ!)
g_icl  = load_g(n24/"pro6k_tabicl2_raw27/pro6k_tabicl2_raw27_oof_logit.npy")
g_408s = load_g(n24/"pulled_408_small_raw/408_clean_exact_deotte_small_orig5k_random_k8_raw_oof.npy")
g_393s = load_g(next((n24/"assembled_393/393_clean_gpt2small_targetany_k8").glob("*_oof.npy")))
own_hp2 = 0.5 * (load_g(n24/"clean_own_hpvte_parzen_410/clean_hpvte_410_xgb_oof_logit.npy") +
                 load_g(n24/"clean_own_hpvte_parzen_410/clean_hpvte_410_cb_oof_logit.npy"))
s_abstv_a2 = norm_s(orth_z3(np.abs(g_icl - H["V19"]), z_a2), 0.005)
s_sw408_a2 = norm_s(g_408s - g_393s, 0.005)
M_own = np.vstack([H["V19"], H["V2"], g_icl, H["GPT"], g_408s, H["ft"], H["tab"], own_hp2])
D_own = M_own - z_a2[None, :]
s_ssq_a2 = norm_s(orth_z3(np.mean(np.sign(D_own)*np.sqrt(np.abs(D_own)), axis=0) - np.mean(D_own, axis=0), z_a2), 0.005)

stage_candidate(
    name="A2_rebuilt_clean_own5f_v2",
    z_base=z_a2, base_ref=60728106, base_lb=0.83921, base_name="A2_rebuilt_clean_absPFN_g3",
    components=[("abstv_005", s_abstv_a2), ("sw408s_005", s_sw408_a2), ("signed_sqrt_own_005", s_ssq_a2)],
    flags={
        "strictly_100pct_own_skf5_42": True,
        "contains_public_models": False,
        "contains_10fold_models": False,
        "contains_davut_l2": False,
        "contains_antiQ": False,
    },
    ingredients={
        "base_npz": str(p_a2), "base_npz_sha256": sha256_file(p_a2),
        "abstv": "orth(|pro6k_tabicl2_raw27 - V19|) @ 0.005 SD",
        "sw408s": "(408_clean_exact_deotte_small_raw - 393_clean_gpt2small_targetany) @ 0.005 SD",
        "signed_sqrt_own": "orth(mean(sign(D)*sqrt(|D|)) - mean(D)) across 8 own 5f families @ 0.005 SD",
    },
    sub5_or_sub2_oof=0.8379824,
)
print(f"All 3 candidates built & verified in {time.time()-t0:.1f}s", flush=True)
