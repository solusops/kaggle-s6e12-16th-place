import csv, json, pathlib, collections
from datetime import datetime
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans", "sans-serif"],
    "font.size": 12.5,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 1.8,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "svg.fonttype": "none",
})

root = pathlib.Path(r"I:\competitions\employee_attrition")
pm   = root / "postmortem_20270101"
pub  = root / "publish_ready/oof_test_models"
fdir = root / "github_repo/figures"

# === FIG 4: 20-Day Competition Trajectory (Dec 12 -> Jan 1, Public vs Private Running Best) ===
subs = list(csv.DictReader(open(pm / "kaggle_all_submissions.csv", encoding="utf-8-sig")))
comp = [r for r in subs if r["date"] < "2027-01-01"]
comp.sort(key=lambda r: r["date"])

dates, pubs, privs = [], [], []
best_pub, best_priv = [], []
bp, bpr = 0.0, 0.0
for r in comp:
    try:
        p = float(r["publicScore"]); pr = float(r["privateScore"])
    except Exception:
        continue
    if pr < 0.8385: continue
    dt = datetime.strptime(r["date"][:19], "%Y-%m-%d %H:%M:%S")
    bp = max(bp, p); bpr = max(bpr, pr)
    dates.append(dt); pubs.append(p); privs.append(pr)
    best_pub.append(bp); best_priv.append(bpr)

fig, ax = plt.subplots(figsize=(11.5, 5.6))
# Act background shading
acts = [
    (datetime(2026,12,12), datetime(2026,12,17,18), "#F7F7F7", "Act I\nClean Spine\n(+25u Priv)"),
    (datetime(2026,12,17,18), datetime(2026,12,23,23), "#EEF5FC", "Act II\nRole-1 & TabPFN-4"),
    (datetime(2026,12,23,23), datetime(2026,12,27,18), "#EDF7EE", "Act III\nMulti-Order\nGPT-2 & SSL"),
    (datetime(2026,12,27,18), datetime(2026,12,31,12), "#FDF6EC", "Act IV\nWave 3 &\nTwo-Track"),
    (datetime(2026,12,31,12), datetime(2027,1,1,12),  "#FBEFEF", "Act V\nFinals"),
]
for d0, d1, col, lbl in acts:
    ax.axvspan(d0, d1, color=col, alpha=0.8, zorder=0)
    mid = d0 + (d1 - d0) / 2
    ax.text(mid, 0.838665, lbl, ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#4D4D4D")

ax.scatter(dates, pubs, c="#E9A6A1", s=26, alpha=0.65, zorder=2)
ax.scatter(dates, privs, c="#3775BA", s=26, alpha=0.65, zorder=2)
ax.step(dates, best_pub, where="post", color="#B64342", lw=2.3, ls="--", label="Running Best Public LB (65 official subs)", zorder=3)
ax.step(dates, best_priv, where="post", color="#0F4D92", lw=2.8, label="Running Best Private LB (65 official subs)", zorder=4)

# Plot unselected Jan 1 clean-track winner (0.83912)
t_end = datetime(2027, 1, 1, 4, 0)
ax.scatter([t_end], [0.83912], c="#0F4D92", marker="*", s=260, edgecolors="black", linewidths=1.0, zorder=6, label="Unselected Clean A2 (0.83912 = 12th equiv.)")

# Milestone callouts
annots = [
    ("Dec 14 public blend\n0.83906 Pub / 0.83876 Priv", datetime(2026,12,14,21), 0.83906, datetime(2026,12,13,6), 0.839135, "#B64342"),
    ("Dec 17 clean SKF5-42\n0.83897 Priv (+21u!)", datetime(2026,12,17,11), 0.83897, datetime(2026,12,18,10), 0.83889, "#0F4D92"),
    ("Dec 27 GPT-2 + SSL\n0.83907 Priv", datetime(2026,12,27,5), 0.83907, datetime(2026,12,24,10), 0.839095, "#0F4D92"),
    ("Dec 31 Finals: 0.83910 (16th)\nUnselected A2: 0.83912 (12th)", t_end, 0.83912, datetime(2026,12,26,18), 0.839245, "#0F4D92"),
]
for txt, x0, y0, tx, ty, col in annots:
    ax.annotate(txt, xy=(x0, y0), xytext=(tx, ty), fontsize=9.8, fontweight="bold", color=col,
                arrowprops=dict(arrowstyle="->", color=col, lw=1.2),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.92, lw=0.8))

ax.set_xlim(datetime(2026,12,12), datetime(2027,1,1,12))
ax.set_ylim(0.83865, 0.839315)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
ax.set_ylabel("ROC-AUC", fontweight="bold", fontsize=13)
ax.set_title("20-Day Trajectory: Public vs Private LB Across 65 Official Submissions\nClean SKF5-42 Spine Drove +40u Private Climb (0.83872 → 0.83912)", fontweight="bold", fontsize=14, pad=12)
ax.legend(loc="upper left", fontsize=10)
fig.tight_layout(pad=1.4)
fig.savefig(fdir / "fig4_20day_trajectory.png")
plt.close(fig)

# === FIG 5: Real Cross-Family Spearman Diversity Matrix + 414 Own Models by Family ===
fam_models = [
    ("GPT-2 Core",      "flagship_H_GPT_oof.npy"),
    ("GPT-2 Lrg #393",  "393_clean_gpt2large_targetfirst_k4_oof.npy"),
    ("Deotte Sm #408",  "408_clean_exact_deotte_small_orig5k_random_k8_raw_oof.npy"),
    ("M23 BCE #411",    "411_clean_deotte_m23_bce_oof.npy"),
    ("TabM GAM #383",   "flagship_383_tabm_k16_3s_oof.npy"),
    ("GLM-Tree #380",   "flagship_H_GLM380_oof.npy"),
    ("7-BB CB #394v2",  "394v2_cb_hybrid_oof.npy"),
    ("TabPFN V19",      "flagship_H_V19_oof.npy"),
    ("TabPFN V33",      "415_V33_Compact_All4Scales_oof.npy"),
    ("TabICL-v2",       "flagship_pro6k_tabicl2_raw27_oof.npy"),
]
# Subsample every 5th row (140k rows) for fast exact Spearman
vecs = [np.load(pub / fn).ravel()[::5] for _, fn in fam_models]
mnames = [m[0] for m in fam_models]
K = len(vecs)
mat = np.ones((K, K))
for i in range(K):
    for j in range(i + 1, K):
        r = spearmanr(vecs[i], vecs[j]).statistic
        mat[i, j] = mat[j, i] = r

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 6.0), gridspec_kw={"width_ratios": [1.35, 1.0]})
im = ax1.imshow(mat, cmap="YlGnBu", vmin=0.984, vmax=1.000)
ax1.set_xticks(range(K)); ax1.set_yticks(range(K))
ax1.set_xticklabels(mnames, rotation=38, ha="right", fontsize=10)
ax1.set_yticklabels(mnames, fontsize=10)
ax1.spines["top"].set_visible(True); ax1.spines["right"].set_visible(True)
for i in range(K):
    for j in range(K):
        v = mat[i, j]
        txt = "1.000" if i == j else f"{v:.3f}"
        ax1.text(j, i, txt, ha="center", va="center", fontsize=8.5,
                 color="white" if v > 0.995 else "#1a1a1a", fontweight="bold" if i == j or v < 0.993 else "normal")
cbar = fig.colorbar(im, ax=ax1, fraction=0.044, pad=0.03)
cbar.set_label("OOF Spearman Correlation", fontsize=10.5)
ax1.set_title("True Cross-Family Diversity (Exact SKF5-42 OOF)\nLower = Stronger Orthogonal Signal (TabPFN/TabICL/M23)", fontweight="bold", fontsize=12.5, pad=10)

# Right panel: 414 own models breakdown
fam_counts = [
    ("Specialized / Forensic & BPE", 163, "#767676"),
    ("GBDTs (XGB/LGB/CB/GLM-Start)",  80, "#42949E"),
    ("Generative Transformers (GPT)", 53, "#0F4D92"),
    ("Deep Tabular NNs (TabM/ResMLP)",45, "#8BCF8B"),
    ("Masked / RTD / M23 / SSL",      25, "#3775BA"),
    ("Linear / GAM / QDA / Splines",  25, "#AADCA9"),
    ("TabPFN-4 & TabICL-v2 Views",    23, "#9A4D8E"),
][::-1]
ax2.barh(range(len(fam_counts)), [c[1] for c in fam_counts], color=[c[2] for c in fam_counts], edgecolor="black", lw=1.1, height=0.64)
ax2.set_yticks(range(len(fam_counts)))
ax2.set_yticklabels([c[0] for c in fam_counts], fontsize=10.5)
ax2.set_xlim(0, 192)
ax2.set_xlabel("Unique Clean SKF5-42 OOF+Test Models", fontweight="bold", fontsize=11.5)
ax2.set_title("414 Own SKF5-42 Models Trained\nAcross 264 Experiment Runs", fontweight="bold", fontsize=12.5, pad=10)
for i, (_, cnt, _) in enumerate(fam_counts):
    ax2.text(cnt + 3, i, str(cnt), va="center", fontsize=11, fontweight="bold", color="#272727")

fig.tight_layout(pad=1.6)
fig.savefig(fdir / "fig5_diversity_and_model_inventory.png")
plt.close(fig)

# === FIG 6: Why Net Weight Lied (Gross 10f Exposure) & Shuffle Noise-Cost Diagnostic ===
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))

stages = ["income7 +\nHPVTEcap\n(0.83910)", "C2\nZero-L2\n(0.83904)", "C4\nZero-L2\n(0.83899)", "C5 Fitted\nCumulative\n(0.83895)"]
net_w   = [0.4,  12.0,  28.7,  28.8]
gross_w = [0.4,  12.0, 107.7, 349.6]
x = np.arange(len(stages)); w = 0.36
b1 = ax1.bar(x - w/2, net_w, w, label="Net 10f Weight (%)", color="#3775BA", edgecolor="black", lw=1.2)
b2 = ax1.bar(x + w/2, gross_w, w, label="Gross 10f Exposure Σ|w| (%)", color="#B64342", edgecolor="black", lw=1.2)
ax1.set_xticks(x); ax1.set_xticklabels(stages, fontsize=10.5)
ax1.set_ylim(0, 405)
ax1.set_ylabel("Effective Weight in Standardized Space (%)", fontweight="bold", fontsize=11)
ax1.set_title("Net Weight Hid 349.6% Gross 10-Fold Exposure\n(Why Even Zero-L2 C4 Crashed −11u Private)", fontweight="bold", fontsize=12.5)
for rect, v in zip(b1, net_w):
    ax1.text(rect.get_x() + rect.get_width()/2, v + 6, f"{v:.1f}%", ha="center", fontsize=9.8, fontweight="bold", color="#0F4D92")
for rect, v in zip(b2, gross_w):
    ax1.text(rect.get_x() + rect.get_width()/2, v + 6, f"{v:.1f}%", ha="center", fontsize=9.8, fontweight="bold", color="#B64342")
ax1.legend(loc="upper left", fontsize=10.5)

# Right panel: Shuffle pure-noise downside vs actual Private LB delta (vs 27u 0.83909)
cands_n = ["income7\n(Safe)", "A2_v3\n(Own Ridge)", "C4 Zero-L2\n(10f Dipole)", "C5+GPU\n(Fitted 10f)"]
oof_g   = [+3.0,  +7.9, +16.4, +21.9]
nz_cost = [-3.3, -18.5, -15.7, -23.5]
priv_d  = [+1.0,  -3.0, -10.0, -14.0]
x2 = np.arange(len(cands_n)); w2 = 0.26
ax2.axhline(0, color="#272727", lw=1.2)
ax2.bar(x2 - w2, oof_g,   w2, label="OOF Gain (u)",            color="#8BCF8B", edgecolor="black", lw=1.1)
ax2.bar(x2,      nz_cost, w2, label="Shuffle Pure-Noise Cost", color="#E9A6A1", edgecolor="black", lw=1.1)
ax2.bar(x2 + w2, priv_d,  w2, label="Actual Private LB Delta", color="#0F4D92", edgecolor="black", lw=1.1)
ax2.set_xticks(x2); ax2.set_xticklabels(cands_n, fontsize=10.5)
ax2.set_ylim(-28, 27)
ax2.set_ylabel("ROC-AUC Delta (1u = 1e−5)", fontweight="bold", fontsize=11)
ax2.set_title("Shuffle Pure-Noise Cost Predicted Every Crash\n(High-Leverage Steps Fail When Signal < 70% Real)", fontweight="bold", fontsize=12.5)
for idx, (o, n, p) in enumerate(zip(oof_g, nz_cost, priv_d)):
    ax2.text(idx - w2, o + 0.8, f"{o:+.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#2d6a2e")
    ax2.text(idx,      n - 0.9, f"{n:+.0f}", ha="center", va="top",    fontsize=9, fontweight="bold", color="#B64342")
    ax2.text(idx + w2, p + (0.8 if p >= 0 else -0.9), f"{p:+.0f}", ha="center", va="bottom" if p >= 0 else "top", fontsize=9, fontweight="bold", color="#0F4D92")
ax2.legend(loc="upper left", fontsize=9.8)

fig.tight_layout(pad=1.6)
fig.savefig(fdir / "fig6_exposure_and_noise_cost.png")
plt.close(fig)
print("Generated fig4, fig5, fig6 successfully!")
