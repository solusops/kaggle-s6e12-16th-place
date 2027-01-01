import sys, json, hashlib, pathlib, time, re, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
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

p_live = out_dir / "A1_26u_antiQ_absPFN_g3.npz"
p_c2   = out_dir / "A1_27u_C2_ZeroL2_10f_Super.npz"
b_live = np.load(p_live); c2_npz = np.load(p_c2)
z_live = np.concatenate([b_live["oof"], b_live["test"]]).astype(np.float64)
z_c2   = np.concatenate([c2_npz["oof"], c2_npz["test"]]).astype(np.float64)
segs   = fold + [np.arange(N, N + M)]
H, C   = tools()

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
def nl_agree(a, b, z0):
    ea = a - z0; eb = b - z0
    ag = np.where((ea * eb) > 0, np.sign(ea) * np.minimum(np.abs(ea), np.abs(eb)), 0.0)
    out = np.empty_like(ag)
    for jj in segs:
        X = np.column_stack([np.ones(len(jj)), ea[jj], eb[jj]])
        out[jj] = ag[jj] - X @ np.linalg.lstsq(X, ag[jj], rcond=None)[0]
    return out

n24 = root / "agy_memory/night_20261224"
ds_oof = root / "banks/darius_super/oof"; ds_test = root / "banks/darius_super/test"
of_oof = root / "banks/darius_super/other_folds/oof"; of_test = root / "banks/darius_super/other_folds/test"
sadam_dir = root / "_tmp/239_public_audit/datasets_scout/dl/sadamtorres__s6e12-attrition-v2-artifacts"
bad_pat = re.compile(r"(our10|10f|10fold|stack|blend|ens_|davut|meta|l2_|l3_|super_|causal|ex_mi|ex_card|ex_hr)", re.I)

def load_g(op, tp=None):
    if tp is None: tp = op.with_name(op.name.replace("oof", "test"))
    return gauss(np.concatenate([np.load(op).ravel().astype(np.float64), np.load(tp).ravel().astype(np.float64)]))
def load10(nm): return load_g(of_oof/f"{nm}.npy", of_test/f"{nm}.npy")

# === 1) BUILD C4_Clean_ZeroL2 (100% ZERO L2 FIT! NO lo_our10 self-cancellation! Pure explicit zero-fit dipoles!) ===
top9_names = [
    "superduperspacezebra_our10_k9_lgb_hpvte_et_d5", "superduperspacezebra_our10_k9_lgb_hpvte_std_d4",
    "superduperspacezebra_our10_k9_lgb_hpvte_gam_d3", "superduperspacezebra_our10_k34_lgb_hpvte_nll_et_d5",
    "superduperspacezebra_our10_k9_lgb_hpvte_gam_d4", "superduperspacezebra_our10_k34_xgb_hpvte_nll_d3",
    "superduperspacezebra_our10_k52_lgb_parzen_knn_et_d4", "superduperspacezebra_our10_k42_lgb_hpvte_nll_l4",
    "superduperspacezebra_our10_k52_xgb_parzen_knn_d4",
]
hpv9 = np.mean([load10(nm) for nm in top9_names], axis=0)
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
own_lo = np.mean([load_g(p) for p in own_lo_paths], axis=0)
o10_pos = np.mean([load10(nm) for nm in [
    "superduperspacezebra_our10_k34_lgb_hpvte_nll_et_d5", "superduperspacezebra_our10_k34_xgb_hpvte_nll_d3",
    "superduperspacezebra_our10_k9_lgb_hpvte_et_d5", "superduperspacezebra_our10_k8_lgb_pvte_d4",
    "superduperspacezebra_our10_k9_lgb_hpvte_gam_d3", "superduperspacezebra_our10_k10_bpe_gam_1d",
]], axis=0)
o10_neg = np.mean([load10(nm) for nm in [
    "superduperspacezebra_our10_k4_xgb_gam_boost_d3", "superduperspacezebra_our10_k3_lgb_gam_boost_et_d5",
    "superduperspacezebra_our10_k5_nn_dcnv2_gpu", "superduperspacezebra_our10_k5_nn_plr_realmlp",
]], axis=0)
# Pure zero-fit depth-1/2 vs depth-3/4/5 bandpass dipole on matched our10!
o10_d1d2 = np.mean([load10(nm) for nm in [
    "superduperspacezebra_our10_k1_gam_1d_huber", "superduperspacezebra_our10_k10_bpe_gam_1d",
    "superduperspacezebra_our10_k4_xgb_gam_boost_d2", "superduperspacezebra_our10_k1_ga2m_all351",
]], axis=0)
o10_d345 = np.mean([load10(nm) for nm in [
    "superduperspacezebra_our10_k4_xgb_gam_boost_d3", "superduperspacezebra_our10_k3_lgb_gam_boost_et_d5",
    "superduperspacezebra_our10_k2_cb_gam_boost_d4_gpu", "superduperspacezebra_our10_k3_lgb_gam_boost_vt_d3",
]], axis=0)
sh_hi = np.mean([load10("shahriarahmedseam_own10_hier_glm_lgb_l4"), load10("shahriarahmedseam_own10_hier_glm_cat_d4"),
                 load10("shahriarahmedseam_own10_hier_glm_xgb_d3"), load10("shahriarahmedseam_own10_gen_ar_v2")], axis=0)
sh_lo = load10("shahriarahmedseam_own10_hier_glm")

g_icl  = load_g(n24/"pro6k_tabicl2_raw27/pro6k_tabicl2_raw27_oof_logit.npy")
g_408s = load_g(n24/"pulled_408_small_raw/408_clean_exact_deotte_small_orig5k_random_k8_raw_oof.npy")
g_408n = load_g(n24/"pulled_408_neo_raw/408_clean_exact_deotte_neo_orig5k_random_k8_raw_oof.npy")
g_393s = load_g(next((n24/"assembled_393/393_clean_gpt2small_targetany_k8").glob("*_oof.npy")))
g_393m = load_g(next((n24/"assembled_393/393_clean_gpt2medium_targetfirst_k8").glob("*_oof.npy")))
g_391c = load_g(next((n24/"pulled_391C_gpt2medium").glob("*rng9_oof.npy")))
g_391d = load_g(n24/"pulled_391D_gpt2medium_ord2040/391D_clean_gpt2medium_24l_pruned1474_trans999k_ord2040_oof.npy")
g_394  = load_g(next((n24/"clean_cross_backbone_fieldllr_tabm_394").glob("*_oof.npy")))
g_411  = load_g(n24/"clean_deotte_m23_bce_411/411_clean_deotte_m23_bce_oof.npy")
g_388  = load_g(n24/"clean_gam_offset_modernnca_388/388_clean_gam_offset_modernnca_3s_oof.npy")
g_397  = load_g(n24/"clean_cpu_exact_token_nb_sparse_pair_397/397_clean_sparse_exact_token_and_pair_l2lr_oof.npy")
g_398  = load_g(n24/"clean_cpu_semisup_soft_pl_999k_398/398_clean_semisup_soft_pl_999k_softbce_spline_gam_oof.npy")
g_403  = load_g(n24/"clean_cpu_deotte_copula_403/403_clean_deotte_copula_density_bayes_linear_oof.npy")
g_338  = load_g(n24/"clean_ebm_token_rnn_338/338_ebm_ga2m_60pairs_oof.npy")
g_hpx  = load_g(n24/"clean_own_hpvte_parzen_410/clean_hpvte_410_xgb_oof_logit.npy")
g_hpcb = load_g(n24/"clean_own_hpvte_parzen_410/clean_hpvte_410_cb_oof_logit.npy")

# Clean zero-fit components on C2 (ZERO lo_our10 self-cancellation!)
c4_comps = [
    ("ho_hpv9_minus_own_lo_012", norm_s(hpv9 - own_lo, 0.012)),
    ("r_neg_g394_z_004",         norm_s(-res_term(g_394, z_c2, z_c2), 0.004)),
    ("abs_tok_hpv9_005",         norm_s(orth_z3(np.abs(H["token"] - hpv9), z_c2), 0.005)),
    ("o10_pos_minus_neg_016",    norm_s(o10_pos - o10_neg, 0.016)),
    ("shahriar_hi_minus_lo_006", norm_s(sh_hi - sh_lo, 0.006)),
    ("ag_tab_g411_005",          norm_s(nl_agree(H["tab"], g_411, z_c2), 0.005)),
    ("abs_v19_408s_005",         norm_s(orth_z3(-np.abs(H["V19"] - g_408s), z_c2), 0.005)),
]
z_c4_base = z_c2 + sum(v for _, v in c4_comps)
r_b = report(z_live, z_c4_base - z_live)
print(f"C4_BASE (NO lo_our10 cancel, ZERO L2): OOF={roc_auc_score(y, z_c4_base[:N]):.7f} | vsLIVE={r_b['delta']:+.3f}u +- {r_b['paired_se']:.2f}u (z={r_b['delta']/r_b['paired_se']:+.2f}) | {wins3(z_c4_base[:N], z_live[:N])} | TOT sdR={r_b['sdR']:.3f} rkR={r_b['rankR']:.3f}", flush=True)

# Check adding pure zero-fit bandpass (o10_d1d2 - o10_d345) on top of C4_BASE!
for sc in [0.006, 0.010, 0.014, 0.018]:
    st_bp = norm_s(o10_d1d2 - o10_d345, sc)
    r_inc = report(z_c4_base, st_bp)
    r_lv  = report(z_live, (z_c4_base - z_live) + st_bp)
    print(f"  + ZeroFit bandpass (d1d2 - d345) sc={sc:.3f} | inc={r_inc['delta']:+6.3f}u ({sum(x>0 for x in r_inc['fold'])}/5, sdR={r_inc['sdR']:.3f}) | vsLIVE={r_lv['delta']:+6.3f}u (z={r_lv['delta']/r_lv['paired_se']:+.2f}) OOF={roc_auc_score(y, z_c4_base[:N]+st_bp[:N]):.7f} | TOT sdR={r_lv['sdR']:.3f} rkR={r_lv['rankR']:.3f}", flush=True)

s_bp012 = norm_s(o10_d1d2 - o10_d345, 0.012)
z_c4_zl2 = z_c4_base + s_bp012

# === 2) LOAD UNCLUSTERED SEPARATED POOLS (X10=41, X5=345) ===
p10_vecs = []
for op in sorted(of_oof.glob("*.npy")):
    tp = of_test / op.name
    if not tp.exists(): continue
    o = np.load(op).ravel().astype(np.float64); t = np.load(tp).ravel().astype(np.float64)
    if len(o)==N and len(t)==M:
        g = gauss(np.concatenate([o, t])); d = g - z_c4_base
        if d[N:].std() / max(d[:N].std(), 1e-12) >= 0.85:
            p10_vecs.append((d / d[:N].std()).astype(np.float32))
X10 = np.column_stack(p10_vecs)

p5_vecs = []; seen_fp = set()
def add5(g):
    fp = (round(float(g[0]), 5), round(float(g[12345]), 5), round(float(g[N+100]), 5))
    if fp in seen_fp: return
    d = g - z_c4_base
    if d[:N].std() < 1e-8 or d[N:].std() / d[:N].std() < 0.85: return
    seen_fp.add(fp); p5_vecs.append((d / d[:N].std()).astype(np.float32))

for k in ["V19", "V2", "V1", "GPT", "ft", "seq", "tab", "token", "GLM380", "383"]: add5(H[k])
for gg in [g_icl,g_408s,g_408n,g_393s,g_393m,g_391c,g_391d,g_394,g_411,g_388,g_397,g_398,g_403,g_338,g_hpx,g_hpcb]: add5(gg)
def scan_dir(d):
    if not d.exists(): return
    for op in sorted(d.rglob("*.npy")):
        if bad_pat.search(op.stem): continue
        if "oof" in op.stem.lower(): tp = op.with_name(op.name.replace("oof", "test").replace("OOF", "TEST"))
        elif op.parent.name == "oof": tp = op.parent.parent / "test" / op.name
        else: continue
        if not tp.exists(): continue
        try:
            o = np.load(op).ravel().astype(np.float64); t = np.load(tp).ravel().astype(np.float64)
        except Exception: continue
        if len(o)==N and len(t)==M and np.all(np.isfinite(o)) and np.all(np.isfinite(t)) and o.std()>1e-8 and t.std()>1e-8:
            if 0.96 <= t.std()/o.std() <= 1.04:
                add5(gauss(np.concatenate([o, t])))
scan_dir(ds_oof); scan_dir(sadam_dir)
for nm_d in ["narwhal_out", "mikhail_v2", "samet", "public_refresh_raw", "public_dec31_raw", "public_dec31_new_gems/subodhdahal", "public_dec31_new_gems/darius_new"]:
    scan_dir(root/"banks"/nm_d)
X5 = np.column_stack(p5_vecs)
del p5_vecs, p10_vecs

def noise_cov_psd(X_f32):
    Xo = X_f32[:N].astype(np.float64); Xo -= Xo.mean(axis=0)
    Xt = X_f32[N:].astype(np.float64); Xt -= Xt.mean(axis=0)
    diff = (Xo.T @ Xo) / N - (Xt.T @ Xt) / M
    diff = 0.5 * (diff + diff.T)
    ev, evec = np.linalg.eigh(diff)
    return (evec * np.maximum(ev, 0.0)) @ evec.T

P10_raw = noise_cov_psd(X10); P5_raw = noise_cov_psd(X5)

def par_auc_step(X_f32, P_raw, z_cur, lam, mu, sc):
    p = X_f32.shape[1]
    Gs, bs = [], []
    for k in range(5):
        I = fold[k]; i = I[np.argsort(z_cur[:N][I])]
        g = np.arange(len(i)) // 64; n = np.bincount(g)
        r_k = y[i] - (np.bincount(g, weights=y[i]) / n)[g]
        w_k = np.exp(-0.5 * z_cur[:N][i] ** 2)
        Xk = X_f32[:N][i].astype(np.float64) * w_k[:, None]
        bsum = np.zeros((len(n), p), dtype=np.float64); np.add.at(bsum, g, Xk)
        Xk -= (bsum / n[:, None])[g]
        Gs.append(Xk.T @ Xk); bs.append(Xk.T @ r_k)
    G_tot = sum(Gs); b_tot = sum(bs)
    P_sc = P_raw * (np.trace(G_tot) / max(np.trace(P_raw), 1e-12))
    reg = lam * np.eye(p) + mu * P_sc
    oof_p = np.empty(N); te_ps = []
    for k in range(5):
        w = np.linalg.solve((G_tot - Gs[k]) + reg, b_tot - bs[k])
        oof_p[fold[k]] = X_f32[:N][fold[k]] @ w
        te_ps.append(X_f32[N:] @ w)
    return norm_s(np.concatenate([oof_p, np.mean(te_ps, axis=0)]), sc)

# === 3) BUILD HIGH-PARITY C5 & MAX-GAIN 22u+ C5 (SEQUENTIAL SEPARATED 10f -> 5f ON C4_BASE!) ===
print("\n=== STEP A: ParAUC_10f_ONLY ON C4_BASE ===", flush=True)
st10_hp  = par_auc_step(X10, P10_raw, z_c4_base, 10000, 1.5, 0.016)
st10_bal = par_auc_step(X10, P10_raw, z_c4_base,  5000, 0.5, 0.018)
st10_max = par_auc_step(X10, P10_raw, z_c4_base,  3000, 0.0, 0.018)
for nm, st in [("10f_hp(10k,1.5)", st10_hp), ("10f_bal(5k,0.5)", st10_bal), ("10f_max(3k,0.0)", st10_max)]:
    ri = report(z_c4_base, st); rl = report(z_live, (z_c4_base - z_live) + st)
    print(f"  {nm:18s} | inc={ri['delta']:+6.3f}u ({sum(x>0 for x in ri['fold'])}/5, sdR={ri['sdR']:.3f} rkR={ri['rankR']:.3f}) | vsLIVE={rl['delta']:+6.3f}u (z={rl['delta']/rl['paired_se']:+.2f}) OOF={roc_auc_score(y, z_c4_base[:N]+st[:N]):.7f} | TOT sdR={rl['sdR']:.3f} rkR={rl['rankR']:.3f}", flush=True)

print("\n=== STEP B: SEQUENTIAL UNCLUSTERED ParAUC_5f_ONLY ON TOP OF STEP A (ZERO MIXED-FOLD L2!) ===", flush=True)
z_hp_10  = z_c4_base + st10_hp
z_bal_10 = z_c4_base + st10_bal
z_max_10 = z_c4_base + st10_max

st5_hp  = par_auc_step(X5, P5_raw, z_hp_10,  20000, 0.8, 0.010)
st5_bal = par_auc_step(X5, P5_raw, z_bal_10, 10000, 0.2, 0.014)
st5_max = par_auc_step(X5, P5_raw, z_max_10,  3000, 0.0, 0.016)
# Also check 1 more damped 10f residual pass on z_max_10 + st5_max!
st10_p2 = par_auc_step(X10, P10_raw, z_max_10 + st5_max, 5000, 0.3, 0.008)

cands = [
    ("A1_27u_C4_Clean_ZeroL2_Super",      z_c4_zl2,                 "100% ZERO L2 fit, ZERO Davut; C2 + own_lo + o10 + shahriar + bandpass_d1d2_d345 + ag_tab_g411 + abs_v19_408s"),
    ("A1_27u_C5_HighParity_SepParAUC",    z_hp_10 + st5_hp,         "ZERO Davut, ZERO mixed-fold L2; C4_base + ParAUC_10f(10k,mu=1.5,step_sdR~0.91) + seq ParAUC_5f(20k,mu=0.8)"),
    ("A1_27u_C5_Balanced_SepParAUC",      z_bal_10 + st5_bal,       "ZERO Davut, ZERO mixed-fold L2; C4_base + ParAUC_10f(5k,mu=0.5) + seq ParAUC_5f(10k,mu=0.2)"),
    ("A1_27u_C5_MaxGain22u_SepAUC",       z_max_10 + st5_max,       "ZERO Davut, ZERO mixed-fold L2; C4_base + DirectAUC_10f(3k) + seq DirectAUC_5f(3k)"),
    ("A1_27u_C5_MaxGain22u_P2_SepAUC",    z_max_10 + st5_max + st10_p2, "ZERO Davut, ZERO mixed-fold L2; C5_MaxGain22u + damped 2nd-pass 10f(5k,mu=0.3)"),
]

sup = C["support"][:N]; q20, q80 = np.quantile(sup, [0.20, 0.80])
print("\n=== FULL AUDIT & STAGING OF FINAL ZERO-DAVUT CANDIDATES ===", flush=True)
for name, z_fin, desc in cands:
    step = z_fin - z_live
    r = report(z_live, step)
    id7 = [(roc_auc_score(y[j], z_fin[:N][j]) - roc_auc_score(y[j], z_live[:N][j])) * 1e5 for j in np.array_split(np.arange(N), 7)]
    dr = (roc_auc_score(y[sup<=q20], z_fin[:N][sup<=q20]) - roc_auc_score(y[sup<=q20], z_live[:N][sup<=q20]))*1e5
    dm = (roc_auc_score(y[(sup>q20)&(sup<q80)], z_fin[:N][(sup>q20)&(sup<q80)]) - roc_auc_score(y[(sup>q20)&(sup<q80)], z_live[:N][(sup>q20)&(sup<q80)]))*1e5
    dc = (roc_auc_score(y[sup>=q80], z_fin[:N][sup>=q80]) - roc_auc_score(y[sup>=q80], z_live[:N][sup>=q80]))*1e5
    sp_test = float(spearmanr(z_fin[N:], z_live[N:]).statistic)
    r1 = np.argsort(np.argsort(z_live[N:])); r2 = np.argsort(np.argsort(z_fin[N:]))
    disp = np.abs(r2 - r1); med95 = [float(np.median(disp)), float(np.percentile(disp, 95))]
    prob_test = norm.cdf(z_fin[N:])
    assert np.all(np.isfinite(z_fin)) and np.all(np.isfinite(prob_test)) and prob_test.min() > 0 and prob_test.max() < 1

    csv_path = out_dir / f"{name}.csv"
    npz_path = out_dir / f"{name}.npz"
    js_path  = out_dir / f"{name}_verified.json"
    pd.DataFrame({"id": ids_test, "Attrition": prob_test}).to_csv(csv_path, index=False)
    np.savez_compressed(npz_path, fold=f, oof=z_fin[:N], test=z_fin[N:], step_oof=step[:N], step_test=step[N:])

    meta = {
        "name": name,
        "description": desc,
        "builder_script": str(out_dir / "build_C5_final_candidates.py"),
        "base_ref": 60784531, "base_live_lb": 0.83927,
        "provenance_flags": {
            "contains_davut_l2": False,
            "contains_mixed_fold_l2": False,
            "contains_zero_fit_10f_dipoles": True,
            "contains_separated_10f_direct_auc": ("ZeroL2" not in name),
            "contains_separated_5f_direct_auc": ("ZeroL2" not in name),
        },
        "base_oof": float(roc_auc_score(y, z_live[:N])),
        "final_oof": float(roc_auc_score(y, z_fin[:N])),
        "delta_vs_live_u": float(r["delta"]),
        "delta_vs_sub5_u": float((roc_auc_score(y, z_fin[:N]) - 0.8380010) * 1e5),
        "paired_se_u": float(r["paired_se"]),
        "z_score": float(r["delta"] / max(r["paired_se"], 1e-12)),
        "wins_3split_skf42_rs7_rs2026": wins3(z_fin[:N], z_live[:N]),
        "fold_u": [float(x) for x in r["fold"]],
        "id7_u": [float(x) for x in id7],
        "id7_wins": f"{sum(x>0 for x in id7)}/7",
        "rare_mid_common_u": [round(float(dr), 2), round(float(dm), 2), round(float(dc), 2)],
        "reverse_u": float(r["reverse"]),
        "step_sdR": float(r["sdR"]),
        "rankR": float(r["rankR"]),
        "sp_test_vs_60784531": sp_test,
        "med95_rank_move": med95,
        "csv_sha256": sha256_file(csv_path),
        "npz_sha256": sha256_file(npz_path),
    }
    js_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("  %-32s | OOF=%.7f | vsLIVE=%+6.3fu +- %.2fu (z=%+.2f) | vsSub5=%+6.2fu | %s | %s ID | TOT sdR=%.3f rkR=%.3f | rare=%.1f/mid=%.1f/com=%.1f | sha=%s" %
          (name, meta["final_oof"], meta["delta_vs_live_u"], meta["paired_se_u"], meta["z_score"], meta["delta_vs_sub5_u"],
           meta["wins_3split_skf42_rs7_rs2026"], meta["id7_wins"], meta["step_sdR"], meta["rankR"], dr, dm, dc, meta["csv_sha256"][:12]), flush=True)

print(f"\nALL STAGED & VERIFIED in {time.time()-t0:.1f}s", flush=True)
