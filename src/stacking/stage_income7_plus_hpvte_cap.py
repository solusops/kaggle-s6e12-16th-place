import sys, pathlib, numpy as np
from sklearn.metrics import roc_auc_score
root = pathlib.Path(r"I:\competitions\employee_attrition")
sys.path.insert(0, str(root / "_tmp/codex_pfn_error_1230"))
from weight import report, N, M, y, f, fold, gauss, tools
b = np.load(root / "_tmp/codex_rescue_1231/A1_27u_CB008_V33_income7.npz")
z = np.r_[b["oof"], b["test"]].astype(float)
of_oof = root / "banks/darius_super/other_folds/oof"; of_test = root / "banks/darius_super/other_folds/test"
def g10(m):
    n = f"superduperspacezebra_our10_{m}.npy"
    return gauss(np.r_[np.load(of_oof/n).ravel(), np.load(of_test/n).ravel()].astype(float))
def mean(ms): return sum(g10(m) for m in ms) / len(ms)
d1 = mean(["k1_gam_1d_huber", "k10_bpe_gam_1d", "k1_ga2m_all351", "k10_bpe_screened_ga2m"])
d3 = mean(["k34_xgb_hpvte_nll_d3", "k34_lgb_hpvte_nll_et_d5", "k42_cat_hpvte_nll_d4", "k3_lgb_standalone_vt_d3"])
hp = mean(["k9_lgb_hpvte_et_d5", "k9_lgb_hpvte_gam_d3", "k9_lgb_hpvte_gam_d4", "k9_lgb_hpvte_std_d4"])
H, C = tools()
segs = fold + [np.arange(N, N + M)]
def orth(v):
    out = np.empty_like(v)
    for j in segs:
        X = np.column_stack([np.ones(len(j)), z[j], z[j]**2, z[j]**3])
        out[j] = v[j] - X @ np.linalg.lstsq(X, v[j], rcond=None)[0]
    return out
def unit(v, s): return s * v / v[:N].std()
import json, hashlib, pandas as pd
from scipy.stats import norm
h2 = unit(orth(hp - H["V19"]), 1.0); h3 = unit(orth(hp - d1), 1.0)
combos = {"H2.002+H3.002": 0.002*h2 + 0.002*h3, "H3.004": 0.004*h3, "H2.004": 0.004*h2, "H2.003+H3.003": 0.003*h2 + 0.003*h3}
best = None
for k, st in combos.items():
    r = report(z, st)
    print(f"{k:16s} gain={r['delta']:+.3f}u z={r['delta']/r['paired_se']:+.2f} folds={np.round(r['fold'],2)} sdR={r['sdR']:.3f} rkR={r['rankR']:.3f} rev={r['reverse']:+.1f}", flush=True)
    if k == "H2.002+H3.002": best = st
zf = z + best
r = report(z, best)
ids = pd.read_csv(root / "data_raw/sample_submission.csv")["id"].to_numpy()
prob = norm.cdf(zf[N:]); assert np.isfinite(prob).all() and prob.min() > 0 and prob.max() < 1
p = root / "submissions_final_20261231/A1_27u_income7_plus_HPVTEcap.csv"
pd.DataFrame({"id": ids, "Attrition": prob}).to_csv(p, index=False)
np.savez_compressed(p.with_suffix(".npz"), fold=f, oof=zf[:N], test=zf[N:])
print("saved", p, hashlib.sha256(open(p,'rb').read()).hexdigest()[:12], "OOF", roc_auc_score(y, zf[:N]))
