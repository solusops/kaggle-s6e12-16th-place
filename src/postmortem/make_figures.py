import csv, json, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 13,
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
fig_dir = root / "github_repo" / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)

subs = list(csv.DictReader(open(pm / "kaggle_all_submissions.csv", encoding="utf-8-sig")))

# Categorize submissions
def classify(name):
    n = name.lower()
    if any(k in n for k in ["_c2_", "_c3_", "_c4", "_c5", "_c6_", "_c7_"]):
        return "C2–C7 (10f Dipoles / ParAUC)"
    if n.startswith("a2_") or "track16u" in n or "track_16u" in n or "clean17u" in n or "16u" in n:
        return "Track 2 Clean (100% Own SKF5-42)"
    if n.startswith("a1_") or "22u" in n or "23u" in n:
        return "Track 1 MaxGain (Incremental)"
    return "Earlier Dec 13–29 Trajectory"

COLORS = {
    "Track 2 Clean (100% Own SKF5-42)": "#0F4D92",
    "Track 1 MaxGain (Incremental)":    "#42949E",
    "C2–C7 (10f Dipoles / ParAUC)":     "#B64342",
    "Earlier Dec 13–29 Trajectory":     "#BFBFBF",
}
MARKERS = {
    "Track 2 Clean (100% Own SKF5-42)": "o",
    "Track 1 MaxGain (Incremental)":    "s",
    "C2–C7 (10f Dipoles / ParAUC)":     "X",
    "Earlier Dec 13–29 Trajectory":     ".",
}

# === FIGURE 1: Public vs Private LB Shakeup across all 159 submissions ===
fig, ax = plt.subplots(figsize=(10.5, 6.8))
pts = {k: ([], []) for k in COLORS}
for r in subs:
    try:
        pub = float(r["publicScore"]); priv = float(r["privateScore"])
    except Exception:
        continue
    if pub < 0.83895 or priv < 0.83880:
        continue
    cat = classify(r["fileName"])
    pts[cat][0].append(pub)
    pts[cat][1].append(priv)

# Diagonal shift reference lines (-10u and -20u)
xs = np.linspace(0.83900, 0.83930, 100)
ax.plot(xs, xs - 0.00010, "--", color="#8BCF8B", lw=1.4, alpha=0.85, label="−10u Pub→Priv drop")
ax.plot(xs, xs - 0.00020, ":",  color="#767676", lw=1.4, alpha=0.85, label="−20u Pub→Priv drop")

for cat in ["Earlier Dec 13–29 Trajectory", "C2–C7 (10f Dipoles / ParAUC)", "Track 1 MaxGain (Incremental)", "Track 2 Clean (100% Own SKF5-42)"]:
    x, y = pts[cat]
    sz = 35 if cat.startswith("Earlier") else 80
    al = 0.45 if cat.startswith("Earlier") else 0.90
    ax.scatter(x, y, c=COLORS[cat], marker=MARKERS[cat], s=sz, alpha=al,
               edgecolors="black" if not cat.startswith("Earlier") else "none", linewidths=0.7, label=cat, zorder=4 if "Clean" in cat else 3)

# Key callout annotations
callouts = [
    ("A2_clean_absPFN_g3\n0.83912 Priv (would be 12th)", 0.83921, 0.83912, (0.839095, 0.839122), "#0F4D92"),
    ("Submitted Finals (16th)\nincome7 & A2_v2 (0.83910)", 0.83926, 0.83910, (0.839235, 0.839122), "#42949E"),
    ("A1_26u_antiQ (Best Pub 0.83928,\n0.83908 Priv)", 0.83928, 0.83908, (0.839218, 0.839030), "#4D4D4D"),
    ("C4_Clean_ZeroL2\n(0.83899 Priv, −11u)", 0.83909, 0.83899, (0.839012, 0.839005), "#B64342"),
    ("C6_MaxGain (+32u OOF!)\n0.83889 Priv (−21u)", 0.83908, 0.83889, (0.839115, 0.838892), "#B64342"),
]
for txt, x0, y0, (tx, ty), col in callouts:
    ax.annotate(txt, xy=(x0, y0), xytext=(tx, ty), fontsize=10.5, fontweight="bold", color=col,
                arrowprops=dict(arrowstyle="->", color=col, lw=1.3, connectionstyle="arc3,rad=0.12"),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.92, lw=0.9))

ax.set_xlim(0.83900, 0.83930)
ax.set_ylim(0.83887, 0.839145)
ax.set_xlabel("Public LB ROC-AUC", fontweight="bold", fontsize=14)
ax.set_ylabel("Private LB ROC-AUC", fontweight="bold", fontsize=14)
ax.set_title("S6E12 Shakeup Anatomy Across 159 Scored Submissions\nPure Exact SKF5-42 (A2) Beat Public-Bank & 10-Fold Stacks on Private LB", fontsize=15, fontweight="bold", pad=14)
ax.legend(loc="lower right", fontsize=10.5)
fig.tight_layout(pad=1.5)
fig.savefig(fig_dir / "fig1_public_vs_private_shakeup.png")
plt.close(fig)

# === FIGURE 2: OOF Gain vs Actual Private LB Delta (The 10-Fold Illusion) ===
# Ground-truth pairs: (label, oof_delta_vs_27u_u, priv_delta_vs_27u_u, group)
# Baseline anchor: A1_26u_antiQ_absPFN_g3 (OOF=0.8380591, Priv=0.83909)
pairs = [
    ("A2_absPFN_g3 (Own 5f)*",   -4.4,  +3.0, "Clean Own 5f"),
    ("A2_v2 (Submitted)*",       -3.6,  +1.0, "Clean Own 5f"),
    ("A2_v3 (OwnParAUC ridge)*", +3.5,  -3.0, "Fitted Ridge (Own)"),
    ("income7 (Submitted)",      +3.0,  +1.0, "Incremental Safe"),
    ("income7 + HPVTEcap (0.4%)",+4.1,  +1.0, "Incremental Safe"),
    ("live - 394v2_cb (s=0.006)",+1.2,   0.0, "Incremental Safe"),
    ("C2_ZeroL2_10f",           +10.5,  -5.0, "10f Dipole / ParAUC"),
    ("C3_ZeroDavut_HP",         +13.8,  -8.0, "10f Dipole / ParAUC"),
    ("C4_Clean_ZeroL2",         +16.4, -10.0, "10f Dipole / ParAUC"),
    ("C5_HighParity",           +17.2,  -8.0, "10f Dipole / ParAUC"),
    ("C4plusGPU_ZeroL2",        +18.7, -13.0, "10f Dipole / ParAUC"),
    ("C5_MaxGain22u",           +20.1, -11.0, "10f Dipole / ParAUC"),
    ("C5plusGPU (Expl. Sub)",   +21.9, -14.0, "10f Dipole / ParAUC"),
    ("C6_Balanced",             +26.6, -18.0, "10f Dipole / ParAUC"),
    ("C6_MaxGain",              +32.1, -20.0, "10f Dipole / ParAUC"),
]
GCOLS = {
    "Clean Own 5f":         "#0F4D92",
    "Incremental Safe":     "#42949E",
    "Fitted Ridge (Own)":   "#E9A6A1",
    "10f Dipole / ParAUC":  "#B64342",
}

fig, ax = plt.subplots(figsize=(10.5, 6.2))
ax.axhline(0, color="#4D4D4D", lw=1.2, ls="--")
ax.axvline(0, color="#4D4D4D", lw=1.2, ls="--")
ax.axhspan(0, 5.5, color="#DDF3DE", alpha=0.35, zorder=0)
ax.axhspan(-22, 0, color="#F6CFCB", alpha=0.22, zorder=0)

for grp in GCOLS:
    xs_g = [p[1] for p in pairs if p[3] == grp]
    ys_g = [p[2] for p in pairs if p[3] == grp]
    ax.scatter(xs_g, ys_g, c=GCOLS[grp], s=115, edgecolors="black", linewidths=0.9, label=grp, zorder=4)

# Fit trendline through the C2-C6 10f dipole series
c_x = np.array([p[1] for p in pairs if p[3] == "10f Dipole / ParAUC"])
c_y = np.array([p[2] for p in pairs if p[3] == "10f Dipole / ParAUC"])
m_sl, b_ic = np.polyfit(c_x, c_y, 1)
xx = np.linspace(9, 33, 50)
ax.plot(xx, m_sl * xx + b_ic, "--", color="#B64342", lw=2.0, alpha=0.8, label=f"10f C-series slope = {m_sl:.2f}u Priv / +1u OOF")

offsets = {
    "A2_absPFN_g3 (Own 5f)*":    (-2.8,  1.2),
    "A2_v2 (Submitted)*":        (-3.6, -2.5),
    "A2_v3 (OwnParAUC ridge)*":  (-6.5, -2.6),
    "income7 (Submitted)":       (-2.0,  2.4),
    "income7 + HPVTEcap (0.4%)": ( 4.2,  1.7),
    "live - 394v2_cb (s=0.006)": ( 1.8, -1.6),
    "C2_ZeroL2_10f":             ( 1.6,  0.8),
    "C4_Clean_ZeroL2":           (-8.8, -2.0),
    "C5plusGPU (Expl. Sub)":     ( 2.0,  0.2),
    "C6_MaxGain":                (-8.0, -2.2),
}
for lbl, xo, yp, grp in pairs:
    if lbl in offsets:
        dx, dy = offsets[lbl]
        ax.annotate(lbl, xy=(xo, yp), xytext=(xo + dx, yp + dy), fontsize=9.8,
                    fontweight="bold" if grp != "10f Dipole / ParAUC" or "C6" in lbl or "C4_" in lbl or "C5plus" in lbl else "normal",
                    color=GCOLS[grp],
                    arrowprops=dict(arrowstyle="->", color=GCOLS[grp], lw=1.0, alpha=0.8))

ax.set_xlim(-8, 35)
ax.set_ylim(-22.5, 5.2)
ax.set_xlabel("OOF AUC Delta vs Live 27u Anchor (1u = 1e−5 ROC-AUC)", fontweight="bold", fontsize=13)
ax.set_ylabel("Actual Private LB Delta vs Live 27u (0.83909)", fontweight="bold", fontsize=13)
ax.set_title("OOF Gain vs Private LB Reality: Why Higher OOF Meant Worse Private LB\n(*A2 has lower OOF only because it excludes all public & 10-fold models)", fontsize=14, fontweight="bold", pad=12)
ax.legend(loc="lower left", fontsize=10)
fig.tight_layout(pad=1.5)
fig.savefig(fig_dir / "fig2_oof_vs_private_postmortem.png")
plt.close(fig)

# === FIGURE 3: Flagship Model Families (OOF AUC + Diversity) & $128.79 Compute Breakdown ===
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1.55, 1.0]})

models = [
    ("GPT-2 Multi-Order (#345/391)", 0.83747, "#0F4D92"),
    ("FT / TabM Neural (#ft)",       0.83737, "#3775BA"),
    ("Tabular Core GBDT (#tab)",     0.83727, "#42949E"),
    ("Cross-Backbone FieldLLR (#394)",0.83721,"#3775BA"),
    ("GAM-Offset TabM-k16 (#383)",   0.83717, "#8BCF8B"),
    ("GLM-Start Ultra-Shallow (#380)",0.83713,"#42949E"),
    ("GAM-Offset PLR-SwiGLU (#383)", 0.83708, "#8BCF8B"),
    ("7-Backbone Hybrid CB (#394v2)",0.83680, "#42949E"),
    ("TabPFN-4 View V19 (699k ctx)", 0.83669, "#9A4D8E"),
    ("TabPFN-4 View V33 All4Scales", 0.83579, "#9A4D8E"),
    ("TabICL-v2 Raw27 (559k ctx)",   0.83281, "#767676"),
]
models = models[::-1]
names_m = [m[0] for m in models]
aucs_m  = [m[1] for m in models]
cols_m  = [m[2] for m in models]

bars = ax1.barh(range(len(models)), [a - 0.8320 for a in aucs_m], left=0.8320, color=cols_m, edgecolor="black", linewidth=1.1, height=0.68)
ax1.set_yticks(range(len(models)))
ax1.set_yticklabels(names_m, fontsize=11)
ax1.set_xlim(0.8320, 0.8384)
ax1.set_xlabel("5-Fold Exact SKF5-42 OOF ROC-AUC", fontweight="bold", fontsize=12)
ax1.set_title("Flagship Own Exact SKF5-42 L1 Backbones\n(Published in Clean OOF/Test Bank)", fontweight="bold", fontsize=13)
for i, a in enumerate(aucs_m):
    ax1.text(a + 0.00008, i, f"{a:.5f}", va="center", fontsize=10, fontweight="bold", color="#272727")

# Right panel: Vast.ai $128.79 spend breakdown
cats = ["GPU\n(5090 / A100)", "Bandwidth\n(Relays)", "Storage\n(Checkpoints)"]
vals = [111.94, 9.24, 7.61]
c_sp = ["#0F4D92", "#E9A6A1", "#8BCF8B"]
b2 = ax2.bar(cats, vals, color=c_sp, edgecolor="black", linewidth=1.4, width=0.52)
ax2.set_ylim(0, 134)
ax2.set_ylabel("USD ($)", fontweight="bold", fontsize=12)
ax2.set_title("Total Vast.ai Spend: $128.79\n(Dec 21, 2026 – Jan 1, 2027)", fontweight="bold", fontsize=13)
for rect, v in zip(b2, vals):
    pct = 100.0 * v / sum(vals)
    ax2.text(rect.get_x() + rect.get_width()/2, v + 3.0, f"${v:.2f}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=11, fontweight="bold")
ax2.text(0.66, 0.68, "Zero Modal spend in finals\nFree Colab L4/A100 +\nlocal RTX 3060 assisted\nTabPFN & 391 runs",
         transform=ax2.transAxes, ha="center", fontsize=9.8, color="#4D4D4D",
         bbox=dict(boxstyle="round,pad=0.4", fc="#F7F7F7", ec="#CFCECE"))

fig.tight_layout(pad=1.6)
fig.savefig(fig_dir / "fig3_flagship_models_and_compute.png")
plt.close(fig)
print("Generated all 3 publication-grade figures in", fig_dir)
