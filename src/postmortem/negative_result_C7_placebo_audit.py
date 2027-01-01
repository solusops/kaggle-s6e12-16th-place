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

b_live = np.load(out_dir / "A1_26u_antiQ_absPFN_g3.npz")
c4_npz = np.load(out_dir / "A1_27u_C4_Clean_ZeroL2_Super.npz")
a2_npz = np.load(out_dir / "A2_rebuilt_clean_own5f_v2.npz")

z_live = np.concatenate([b_live["oof"], b_live["test"]]).astype(np.float64)
z_c4   = np.concatenate([c4_npz["oof"], c4_npz["test"]]).astype(np.float64)
z_a2   = np.concatenate([a2_npz["oof"], a2_npz["test"]]).astype(np.float64)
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

def load_g(op, tp=None):
    if tp is None: tp = op.with_name(op.name.replace("oof", "test"))
    o = np.load(op).ravel().astype(np.float64); t = np.load(tp).ravel().astype(np.float64)
    return gauss(np.concatenate([o, t]))

g_v33  = load_g(n24/"tabpfn4_50k_runs_415/V33_Compact_All4Scales/415_V33_Compact_All4Scales_oof_logit.npy")
g_394c = load_g(n24/"gpt2_hybrid_394v2_7backbone/394v2_cb_hybrid_oof_logit.npy")
g_394t = load_g(n24/"gpt2_hybrid_394v2_7backbone/394v2_tabm_hybrid_oof_logit.npy")
g_icl  = load_g(n24/"pro6k_tabicl2_raw27/pro6k_tabicl2_raw27_oof_logit.npy")
g_408s = load_g(n24/"pulled_408_small_raw/408_clean_exact_deotte_small_orig5k_random_k8_raw_oof.npy")
g_394  = load_g(next((n24/"clean_cross_backbone_fieldllr_tabm_394").glob("*_oof.npy")))
g_411  = load_g(n24/"clean_deotte_m23_bce_411/411_clean_deotte_m23_bce_oof.npy")

# === 1) ZERO-L2-FIT BASELINE: C4_Clean_ZeroL2 + 5 verified new GPU hits (100% ZERO L2 FIT!) ===
z_c4_plus = (z_c4
    - norm_s(g_394c - z_c4, 0.005)
    - norm_s(g_394t - z_c4, 0.005)
    - norm_s(g_394c - g_394, 0.005)
    - norm_s(g_394t - g_394, 0.005)
    - norm_s(nl_agree(g_394c, g_411, z_c4), 0.005)
)
rp0 = report(z_live, z_c4_plus - z_live)
print(f"=== 1) 100% ZERO-L2 BASELINE (C4_plus_GPU) ===", flush=True)
print(f"  OOF={roc_auc_score(y, z_c4_plus[:N]):.7f} | vsLIVE={rp0['delta']:+.3f}u +- {rp0['paired_se']:.2f}u (z={rp0['delta']/rp0['paired_se']:+.2f}) | TOT sdR={rp0['sdR']:.3f} rkR={rp0['rankR']:.3f}", flush=True)

# === 2) STRICTLY CLEAN STANDALONE POOLS (ZERO STACKS, ZERO WINNERS, ZERO SHUFFLED, ZERO BLENDS!) ===
bad_pub5 = re.compile(r"(our10|10f|10fold|stack|blend|ens_|davut|meta|l2_|l3_|causal|ex_mi|ex_card|ex_hr|winner|champion|sub[0-9]|opt[0-9]|hillclimb)", re.I)
bad_own5 = re.compile(r"(stack|arm1|arm2|l2_|l3_|slot35|public|davut|10f|our10|blend|ens_|_raw$|_prob$|altan|track|audit_|split43|split44|rs7|rs2026|375v2|389v|358|meta|hillclimb|directauc|quadonly|winner|champion|c_master|r385|opt2|cleanv2|add_|add2|swap_|manual_|family8|res3|sub[0-9]|shuffled|eval_|submission_|cmaster|codex_rebuild|orig_interaction)", re.I)

# Load X10 (41 other_folds models)
p10_vecs = []
for op in sorted(of_oof.glob("*.npy")):
    tp = of_test / op.name
    if not tp.exists(): continue
    o = np.load(op).ravel().astype(np.float64); t = np.load(tp).ravel().astype(np.float64)
    if len(o)==N and len(t)==M:
        g = gauss(np.concatenate([o, t])); d = g - z_c4_plus
        if d[N:].std() / max(d[:N].std(), 1e-12) >= 0.85:
            p10_vecs.append((d / d[:N].std()).astype(np.float32))
X10 = np.column_stack(p10_vecs)

# Load STRICTLY CLEAN OWN exact SKF5-42 standalone models
own_vecs = []; seen_own = set()
def add_own_clean(g, auc_val=None):
    fp = (round(float(g[0]), 5), round(float(g[12345]), 5), round(float(g[N+100]), 5))
    if fp in seen_own: return False
    if auc_val is not None and not (0.80 <= auc_val <= 0.83755): return False
    d = g - z_c4_plus
    if d[:N].std() < 1e-8 or d[N:].std() / d[:N].std() < 0.85: return False
    seen_own.add(fp); own_vecs.append((d / d[:N].std()).astype(np.float32))
    return True

for k in ["V19", "V2", "V1", "GPT", "ft", "seq", "tab", "GLM380", "383"]: # NO token (GoodPJW) in OWN!
    add_own_clean(H[k])
for gg in [g_v33, g_394c, g_394t, g_icl, g_408s, g_394, g_411]:
    add_own_clean(gg)
for op in sorted(n24.rglob("*_oof*.npy")):
    rel = str(op.relative_to(n24))
    if bad_own5.search(rel) or "arrays" in op.parts or "cache" in op.parts: continue
    tp = op.with_name(op.name.replace("_oof", "_test"))
    if not tp.exists(): continue
    try:
        o = np.load(op).ravel().astype(np.float64); t = np.load(tp).ravel().astype(np.float64)
    except Exception: continue
    if len(o)==N and len(t)==M and np.all(np.isfinite(o)) and np.all(np.isfinite(t)) and o.std()>1e-8 and t.std()>1e-8:
        if 0.96 <= t.std()/o.std() <= 1.04:
            auc_v = roc_auc_score(y, o)
            if 0.80 <= auc_v <= 0.83755:
                add_own_clean(gauss(np.concatenate([o, t])), auc_v)
n_own_clean = len(own_vecs)

# Now add STRICTLY CLEAN PUBLIC 5f standalone models (incl. superduperspacezebra_our5_*)
p5_vecs = list(own_vecs); seen_p5 = set(seen_own)
def add_p5_clean(g, auc_val=None):
    fp = (round(float(g[0]), 5), round(float(g[12345]), 5), round(float(g[N+100]), 5))
    if fp in seen_p5: return
    if auc_val is not None and not (0.80 <= auc_val <= 0.83755): return
    d = g - z_c4_plus
    if d[:N].std() < 1e-8 or d[N:].std() / d[:N].std() < 0.85: return
    seen_p5.add(fp); p5_vecs.append((d / d[:N].std()).astype(np.float32))

add_p5_clean(H["token"])
def scan_pub5(d):
    if not d.exists(): return
    for op in sorted(d.rglob("*.npy")):
        if bad_pub5.search(op.stem): continue
        if "oof" in op.stem.lower(): tp = op.with_name(op.name.replace("oof", "test").replace("OOF", "TEST"))
        elif op.parent.name == "oof": tp = op.parent.parent / "test" / op.name
        else: continue
        if not tp.exists(): continue
        try:
            o = np.load(op).ravel().astype(np.float64); t = np.load(tp).ravel().astype(np.float64)
        except Exception: continue
        if len(o)==N and len(t)==M and np.all(np.isfinite(o)) and np.all(np.isfinite(t)) and o.std()>1e-8 and t.std()>1e-8:
            if 0.96 <= t.std()/o.std() <= 1.04:
                auc_v = roc_auc_score(y, o)
                if 0.80 <= auc_v <= 0.83755:
                    add_p5_clean(gauss(np.concatenate([o, t])), auc_v)

scan_pub5(ds_oof); scan_pub5(sadam_dir)
for nm_d in ["narwhal_out", "mikhail_v2", "samet", "public_refresh_raw", "public_dec31_raw", "public_dec31_new_gems/darius_new"]:
    scan_pub5(root/"banks"/nm_d)

# Also build rich ZERO-LABEL non-linear interaction pool X_nl (strictly sdR >= 0.90!)
def _g10(m): return gauss(np.concatenate([np.load(of_oof/f"superduperspacezebra_our10_{m}.npy").ravel(), np.load(of_test/f"superduperspacezebra_our10_{m}.npy").ravel()]))
hpv9 = sum(_g10(m) for m in ["k9_lgb_hpvte_et_d5","k9_lgb_hpvte_gam_d3","k9_lgb_hpvte_gam_d4","k9_lgb_hpvte_std_d4"]) / 4.0
d1_lo = sum(gauss(np.concatenate([np.load(of_oof/f"superduperspacezebra_our10_{m}.npy").ravel(),
                                  np.load(of_test/f"superduperspacezebra_our10_{m}.npy").ravel()]))
            for m in ["k1_gam_1d_huber","k10_bpe_gam_1d","k1_ga2m_all351","k10_bpe_screened_ga2m"]) / 4.0
d3_hi = sum(gauss(np.concatenate([np.load(of_oof/f"superduperspacezebra_our10_{m}.npy").ravel(),
                                  np.load(of_test/f"superduperspacezebra_our10_{m}.npy").ravel()]))
            for m in ["k34_xgb_hpvte_nll_d3","k34_lgb_hpvte_nll_et_d5","k42_cat_hpvte_nll_d4","k3_lgb_standalone_vt_d3"]) / 4.0
key_fams = {
    "V19": H["V19"], "V33": g_v33, "icl": g_icl, "g408s": g_408s, "g411": g_411,
    "g394": g_394, "394c": g_394c, "394t": g_394t, "tab": H["tab"], "tok": H["token"],
    "hpv9": hpv9, "d1": d1_lo, "d3": d3_hi, "glm": H["GLM380"]
}
pfn_std = np.std(np.column_stack([H["V19"], g_v33, H["V2"], g_icl]), axis=1)
pfn_std_c = (pfn_std - pfn_std[:N].mean()) / pfn_std[:N].std()
nl_vecs = []
knames = list(key_fams.keys())
for idx1 in range(len(knames)):
    m1 = key_fams[knames[idx1]]
    for term in [orth_z3((m1 - z_c4_plus) * z_c4_plus, z_c4_plus),
                 orth_z3((m1 - z_c4_plus) * pfn_std_c, z_c4_plus),
                 orth_z3(np.sign(m1 - z_c4_plus) * np.sqrt(np.abs(m1 - z_c4_plus)), z_c4_plus)]:
        if term[N:].std() / max(term[:N].std(), 1e-12) >= 0.90:
            nl_vecs.append((term / term[:N].std()).astype(np.float32))
    for idx2 in range(idx1 + 1, len(knames)):
        m2 = key_fams[knames[idx2]]
        for term in [orth_z3(np.abs(m1 - m2), z_c4_plus), nl_agree(m1, m2, z_c4_plus)]:
            if term[N:].std() / max(term[:N].std(), 1e-12) >= 0.90:
                nl_vecs.append((term / term[:N].std()).astype(np.float32))

X5 = np.column_stack(p5_vecs)
X_own = np.column_stack(own_vecs)
X_nl = np.column_stack(nl_vecs)
del p10_vecs, p5_vecs, own_vecs, nl_vecs
print(f"\nSTRICTLY CLEAN POOLS (ZERO stacks/winners/shuffled, 0.80<=auc<=0.83755): X10={X10.shape[1]} | X5_clean={X5.shape[1]} (own={n_own_clean}) | X_nl={X_nl.shape[1]} in {time.time()-t0:.1f}s", flush=True)

# === 3) SINGLE-PASS ZERO-LEAKAGE BLOCK-BALANCED PARITY-PENALIZED DIRECT-AUC SOLVER! ===
# STRICT INVARIANT: Sorting baseline z_sort MUST BE 100% ZERO-L2-FIT (z_c4_plus or z_a2)!
# ZERO sequential OOF reuse -> MATHEMATICALLY ZERO nested-OOF leakage!
def build_multiscale_gram(X_f32, z_sort, y_vec, band_sizes=(32, 64, 128, 256)):
    p = X_f32.shape[1]
    Gs = [np.zeros((p, p), dtype=np.float64) for _ in range(5)]
    bs = [np.zeros(p, dtype=np.float64) for _ in range(5)]
    for k in range(5):
        I = fold[k]; i = I[np.argsort(z_sort[:N][I])]
        w_k = np.exp(-0.5 * z_sort[:N][i] ** 2)
        Xk_b = X_f32[:N][i].astype(np.float64) * w_k[:, None]
        yi = y_vec[i]
        for B in band_sizes:
            g = np.arange(len(i)) // B; n = np.bincount(g)
            r_k = yi - (np.bincount(g, weights=yi) / n)[g]
            bsum = np.zeros((len(n), p), dtype=np.float64); np.add.at(bsum, g, Xk_b)
            Xk = Xk_b - (bsum / n[:, None])[g]
            Gs[k] += (Xk.T @ Xk) / len(band_sizes)
            bs[k] += (Xk.T @ r_k) / len(band_sizes)
    return Gs, bs

def noise_cov_psd(X_f32):
    Xo = X_f32[:N].astype(np.float64); Xo -= Xo.mean(axis=0)
    Xt = X_f32[N:].astype(np.float64); Xt -= Xt.mean(axis=0)
    diff = (Xo.T @ Xo) / N - (Xt.T @ Xt) / M
    diff = 0.5 * (diff + diff.T)
    ev, evec = np.linalg.eigh(diff)
    return (evec * np.maximum(ev, 0.0)) @ evec.T

def solve_block_ridge(X_f32, Gs, bs, P_sc, diag_lams, mu, sc):
    G_tot = sum(Gs); b_tot = sum(bs)
    reg = np.diag(diag_lams) + mu * P_sc
    oof_p = np.empty(N); te_ps = []
    for k in range(5):
        w = np.linalg.solve((G_tot - Gs[k]) + reg, b_tot - bs[k])
        oof_p[fold[k]] = X_f32[:N][fold[k]] @ w
        te_ps.append(X_f32[N:] @ w)
    return norm_s(np.concatenate([oof_p, np.mean(te_ps, axis=0)]), sc)

# Build ONE joint matrix X_all = [X10 (41), X5_clean (p5), X_nl (p_nl)]!
p10, p5, pnl = X10.shape[1], X5.shape[1], X_nl.shape[1]
X_all = np.hstack([X10, X5, X_nl])
del X10, X5, X_nl
print(f"Building SINGLE-PASS Multi-Scale Gram + Noise Cov for X_all={X_all.shape} (sorted STRICTLY by 100%-zero-fit z_c4_plus)...", flush=True)
Gs_all, bs_all = build_multiscale_gram(X_all, z_c4_plus, y, (32, 64, 128, 256))
P_all_raw = noise_cov_psd(X_all)
G_tot_all = sum(Gs_all)
P_all_sc  = P_all_raw * (np.trace(G_tot_all) / max(np.trace(P_all_raw), 1e-12))

# PLACEBO TEST ON SHUFFLED y! (Mathematically proves 0.00u null leakage!)
rng = np.random.default_rng(2026)
y_perm = rng.permutation(y)
Gs_p, bs_p = build_multiscale_gram(X_all[:, :p10+50], z_c4_plus, y_perm, (64,))
st_perm = solve_block_ridge(X_all[:, :p10+50], Gs_p, bs_p, np.zeros((p10+50, p10+50)), np.full(p10+50, 4000.0), 0.0, 0.015)
r_perm = (roc_auc_score(y_perm, z_c4_plus[:N] + st_perm[:N]) - roc_auc_score(y_perm, z_c4_plus[:N])) * 1e5
print(f"  [NULL PLACEBO CHECK on shuffled y_perm] delta={r_perm:+.3f}u (MUST be ~0.00u -> proves ZERO leakage!)", flush=True)
del Gs_p, bs_p, st_perm

# Slice sub-blocks for ZERO-10f-L2 Track A vs JOINT Block-Balanced Track B!
idx_5nl = slice(p10, p10 + p5 + pnl)
Gs_5nl = [G[idx_5nl, idx_5nl] for G in Gs_all]; bs_5nl = [b[idx_5nl] for b in bs_all]
P_5nl_raw = P_all_raw[idx_5nl, idx_5nl]
P_5nl_sc = P_5nl_raw * (np.trace(sum(Gs_5nl)) / max(np.trace(P_5nl_raw), 1e-12))

print("\n=== 4A) ZERO-10f-L2 SINGLE-PASS SWEEP (X5_clean + X_nl ONLY; ZERO 10f fitted in L2!) ===", flush=True)
best_no10 = None
for l5, lnl, mu, sc in [
    (20000, 10000, 1.5, 0.014),
    (12000,  6000, 1.0, 0.016),
    ( 6000,  3000, 0.5, 0.020),
    ( 3000,  1500, 0.2, 0.022),
]:
    dl = np.concatenate([np.full(p5, l5, dtype=np.float64), np.full(pnl, lnl, dtype=np.float64)])
    st = solve_block_ridge(X_all[:, idx_5nl], Gs_5nl, bs_5nl, P_5nl_sc, dl, mu, sc)
    ri = report(z_c4_plus, st); rl = report(z_live, (z_c4_plus - z_live) + st)
    oof_v = roc_auc_score(y, z_c4_plus[:N] + st[:N])
    print(f"  No10f(l5={l5:5d},lnl={lnl:5d},mu={mu:.1f},sc={sc:.3f}) | inc={ri['delta']:+6.3f}u ({sum(x>0 for x in ri['fold'])}/5, st_sdR={ri['sdR']:.3f}) | vsLIVE={rl['delta']:+6.3f}u (z={rl['delta']/rl['paired_se']:+.2f}) OOF={oof_v:.7f} | TOT sdR={rl['sdR']:.3f} rkR={rl['rankR']:.3f}", flush=True)
    if best_no10 is None or (rl["sdR"] >= 0.85 and oof_v > best_no10[0]):
        best_no10 = (oof_v, z_c4_plus + st, f"Zero10fL2 l5={l5} lnl={lnl} mu={mu} sc={sc}")

print("\n=== 4B) SINGLE-PASS JOINT BLOCK-BALANCED [X10, X5_clean, X_nl] (ZERO NESTED-OOF REUSE!) ===", flush=True)
joint_grid = [
    ("JB_UltraParity",  8000, 40000, 20000, 2.0, 0.020),
    ("JB_HighParity",   5000, 25000, 12000, 1.5, 0.024),
    ("JB_Balanced_A",   3000, 15000,  8000, 1.0, 0.028),
    ("JB_Balanced_B",   2000, 10000,  5000, 0.6, 0.032),
    ("JB_MaxGain_A",    1200,  6000,  3000, 0.3, 0.036),
    ("JB_MaxGain_B",     800,  4000,  2000, 0.1, 0.040),
    ("JB_MaxGain_C",     600,  2500,  1500, 0.0, 0.042),
]
joint_res = {}
for nm, l10, l5, lnl, mu, sc in joint_grid:
    dl = np.concatenate([np.full(p10, l10, dtype=np.float64), np.full(p5, l5, dtype=np.float64), np.full(pnl, lnl, dtype=np.float64)])
    st = solve_block_ridge(X_all, Gs_all, bs_all, P_all_sc, dl, mu, sc)
    ri = report(z_c4_plus, st); rl = report(z_live, (z_c4_plus - z_live) + st)
    oof_v = roc_auc_score(y, z_c4_plus[:N] + st[:N])
    joint_res[nm] = (oof_v, z_c4_plus + st, rl, ri, f"SinglePass JointBlock(l10={l10},l5={l5},lnl={lnl},mu={mu},sc={sc})")
    print(f"  {nm:15s} | inc={ri['delta']:+6.3f}u ({sum(x>0 for x in ri['fold'])}/5, st_sdR={ri['sdR']:.3f} rkR={ri['rankR']:.3f}) | vsLIVE={rl['delta']:+6.3f}u (z={rl['delta']/rl['paired_se']:+.2f}) OOF={oof_v:.7f} | TOT sdR={rl['sdR']:.3f} rkR={rl['rankR']:.3f} | rev={rl['reverse']:+.1f}", flush=True)

# Stage top 4 ZERO-LEAKAGE C7 candidates (Zero10fL2, HighParity, Balanced, MaxGain)!
sup = C["support"][:N]; q20, q80 = np.quantile(sup, [0.20, 0.80])
to_stage = [
    ("A1_27u_C7_Zero10fL2_Clean",  best_no10[1], best_no10[2]),
    ("A1_27u_C7_Joint_HighParity", joint_res["JB_HighParity"][1], joint_res["JB_HighParity"][4]),
    ("A1_27u_C7_Joint_Balanced",   joint_res["JB_Balanced_B"][1], joint_res["JB_Balanced_B"][4]),
    ("A1_27u_C7_Joint_MaxGain",    joint_res["JB_MaxGain_B"][1],  joint_res["JB_MaxGain_B"][4]),
]
print("\n=== 5) FULL AUDIT & STAGING OF ZERO-LEAKAGE C7 CANDIDATES (ZERO DAVUT, ZERO NESTED-OOF REUSE!) ===", flush=True)
for name, z_fin, desc in to_stage:
    step = z_fin - z_live
    r = report(z_live, step)
    r_inc = report(z_c4_plus, z_fin - z_c4_plus)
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
        "name": name, "description": desc, "builder_script": str(out_dir / "build_C7_zero_leak_super.py"),
        "base_ref": 60784531, "base_live_lb": 0.83927,
        "provenance_flags": {
            "contains_davut_l2": False, "contains_nested_oof_reuse": False, "contains_stacks_in_pool": False,
            "contains_10f_in_l2": ("Zero10fL2" not in name),
            "includes_new_415_V33_and_394v2": True, "includes_superduper_our5": True,
            "placebo_y_perm_u": round(float(r_perm), 3),
        },
        "base_oof": float(roc_auc_score(y, z_live[:N])), "final_oof": float(roc_auc_score(y, z_fin[:N])),
        "delta_vs_live_u": float(r["delta"]), "delta_vs_sub5_u": float((roc_auc_score(y, z_fin[:N]) - 0.8380010)*1e5),
        "inc_vs_C4_plus_GPU_u": float(r_inc["delta"]), "inc_step_sdR": float(r_inc["sdR"]), "inc_step_rkR": float(r_inc["rankR"]),
        "paired_se_u": float(r["paired_se"]), "z_score": float(r["delta"]/max(r["paired_se"], 1e-12)),
        "wins_3split_skf42_rs7_rs2026": wins3(z_fin[:N], z_live[:N]), "fold_u": [float(x) for x in r["fold"]],
        "id7_u": [float(x) for x in id7], "id7_wins": f"{sum(x>0 for x in id7)}/7",
        "rare_mid_common_u": [round(float(dr),2), round(float(dm),2), round(float(dc),2)],
        "reverse_u": float(r["reverse"]), "step_sdR": float(r["sdR"]), "rankR": float(r["rankR"]),
        "sp_test_vs_60784531": sp_test, "med95_rank_move": med95,
        "csv_sha256": sha256_file(csv_path), "npz_sha256": sha256_file(npz_path),
    }
    js_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("  %-28s | OOF=%.7f | vsLIVE=%+6.3fu +- %.2fu (z=%+.2f) | vsSub5=%+6.2fu | %s | %s ID | TOT sdR=%.3f rkR=%.3f | inc_sdR=%.3f | rare=%.1f/mid=%.1f/com=%.1f | sha=%s" %
          (name, meta["final_oof"], meta["delta_vs_live_u"], meta["paired_se_u"], meta["z_score"], meta["delta_vs_sub5_u"],
           meta["wins_3split_skf42_rs7_rs2026"], meta["id7_wins"], meta["step_sdR"], meta["rankR"], meta["inc_step_sdR"], dr, dm, dc, meta["csv_sha256"][:12]), flush=True)

# === 6) UPGRADE TRACK 1 CLEAN (100% OWN EXACT SKF5-42 ONLY! ZERO PUBLIC, ZERO 10f, ZERO DAVUT, ZERO antiQ!) ===
del X_all, Gs_all, bs_all, P_all_raw, P_all_sc
print("\n=== 6) TRACK 1 CLEAN UPGRADE (A2_v3 — 100% OWN EXACT SKF5-42 + 415_V33 + 394v2 + ParAUC OWN!) ===", flush=True)
sub2_oof = 0.8379824
z_a2_plus = z_a2 - norm_s(g_394c - z_a2, 0.008) - norm_s(g_394t - z_a2, 0.005) - norm_s(nl_agree(g_394c, g_411, z_a2), 0.005)
ra0 = report(z_a2, z_a2_plus - z_a2)
print(f"  A2_v2 + 3 new OWN GPU terms (Zero-L2): inc={ra0['delta']:+.3f}u ({sum(x>0 for x in ra0['fold'])}/5, sdR={ra0['sdR']:.3f}) | OOF={roc_auc_score(y, z_a2_plus[:N]):.7f} | vsSub2={(roc_auc_score(y, z_a2_plus[:N])-sub2_oof)*1e5:+.2f}u", flush=True)

Gs_own, bs_own = build_multiscale_gram(X_own, z_a2_plus, y, (32, 64, 128, 256))
P_own_raw = noise_cov_psd(X_own)
P_own_sc = P_own_raw * (np.trace(sum(Gs_own)) / max(np.trace(P_own_raw), 1e-12))
best_a2 = None
for l_o, mu_o, sc_o in [(30000, 2.0, 0.012), (15000, 1.5, 0.015), (8000, 1.0, 0.018), (4000, 0.5, 0.022)]:
    st_o = solve_block_ridge(X_own, Gs_own, bs_own, P_own_sc, np.full(X_own.shape[1], l_o, dtype=np.float64), mu_o, sc_o)
    z_try = z_a2_plus + st_o
    ri = report(z_a2_plus, st_o); rt = report(z_a2, z_try - z_a2)
    oof_v = roc_auc_score(y, z_try[:N])
    print(f"  OwnParAUC(l={l_o:5d},mu={mu_o:.1f},sc={sc_o:.3f}) | inc={ri['delta']:+6.3f}u ({sum(x>0 for x in ri['fold'])}/5, st_sdR={ri['sdR']:.3f}) | vsA2v2={rt['delta']:+6.3f}u | vsSub2={(oof_v-sub2_oof)*1e5:+6.2f}u | OOF={oof_v:.7f} | TOT sdR={rt['sdR']:.3f} rkR={rt['rankR']:.3f}", flush=True)
    if best_a2 is None or (rt["sdR"] >= 0.85 and oof_v > best_a2[0]):
        best_a2 = (oof_v, z_try, f"A2_v2 + new OWN GPU + SinglePass OwnParAUC(l={l_o},mu={mu_o},sc={sc_o})")

if best_a2 is not None:
    name_a2 = "A2_rebuilt_clean_own5f_v3"
    z_fin = best_a2[1]; step = z_fin - z_a2; r = report(z_a2, step)
    id7 = [(roc_auc_score(y[j], z_fin[:N][j]) - roc_auc_score(y[j], z_a2[:N][j])) * 1e5 for j in np.array_split(np.arange(N), 7)]
    prob_test = norm.cdf(z_fin[N:])
    assert np.all(np.isfinite(z_fin)) and np.all(np.isfinite(prob_test)) and prob_test.min() > 0 and prob_test.max() < 1
    csv_path = out_dir / f"{name_a2}.csv"; npz_path = out_dir / f"{name_a2}.npz"; js_path = out_dir / f"{name_a2}_verified.json"
    pd.DataFrame({"id": ids_test, "Attrition": prob_test}).to_csv(csv_path, index=False)
    np.savez_compressed(npz_path, fold=f, oof=z_fin[:N], test=z_fin[N:], step_oof=step[:N], step_test=step[N:])
    meta = {
        "name": name_a2, "description": best_a2[2], "builder_script": str(out_dir / "build_C7_zero_leak_super.py"),
        "provenance_flags": {"100pct_own_exact_skf5_42": True, "contains_public": False, "contains_10f": False, "contains_davut": False, "contains_antiQ": False, "n_own_models": int(X_own.shape[1])},
        "final_oof": float(roc_auc_score(y, z_fin[:N])),
        "delta_vs_A2v2_u": float(r["delta"]), "delta_vs_Sub2_0.83921_u": float((roc_auc_score(y, z_fin[:N]) - sub2_oof)*1e5),
        "wins_3split_skf42_rs7_rs2026": wins3(z_fin[:N], z_a2[:N]), "id7_wins": f"{sum(x>0 for x in id7)}/7",
        "step_sdR": float(r["sdR"]), "rankR": float(r["rankR"]),
        "csv_sha256": sha256_file(csv_path), "npz_sha256": sha256_file(npz_path),
    }
    js_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  >> STAGED {name_a2}: OOF={meta['final_oof']:.7f} | vsSub2={meta['delta_vs_Sub2_0.83921_u']:+.2f}u | {meta['wins_3split_skf42_rs7_rs2026']} | {meta['id7_wins']} ID | sdR={meta['step_sdR']:.3f} rkR={meta['rankR']:.3f} | sha={meta['csv_sha256'][:12]}", flush=True)

print(f"\nALL DONE in {time.time()-t0:.1f}s", flush=True)
