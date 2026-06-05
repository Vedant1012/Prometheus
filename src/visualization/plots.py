#!/usr/bin/env python3
"""
src/visualization/plots.py  — v3 (final)

Fixes vs v2:
  Fig 1: removed ax2.set_zorder fix (was hiding ILD line) — ghost marker
         was already prevented by explicit handles=[l1,l2] in legend call
  Fig 5: pad_inches=0.3 on savefig to stop p= clipping
  Fig 5: separator text moved x=310 → x=200 to clear BC bar
  Fig 3: MMR offset -60 → -80, Kronos λ=0.5 display jitter for bubble separation
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── CONFIRMED CONFIG ──────────────────────────────────────────────────────────
KRONOS_25M_LAMBDA  = 0.5
COL_ITEMS          = "Unique Items"
PURE_AIRL_25M_KEY  = "Pure AIRL (Lambda=0)"
PURE_AIRL_1M_KEY   = "Pure AIRL (λ=0)"
NAIVE_RL_25M_KEY   = "Naive RL (R_env+λILD)"
NAIVE_RL_1M_KEY    = "Naive RL"

OUT_DIR = "submission_package/figures"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         12,
    "axes.titlesize":    14,
    "axes.labelsize":    12,
    "xtick.labelsize":   11,
    "ytick.labelsize":   11,
    "legend.fontsize":   10,
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
})

COLORS = {
    "BC Baseline":              "#4C72B0",
    "Kronos (λ=0.25)":          "#DD8452",
    "Kronos (Ours)":            "#DD8452",
    "Kronos (λ=0.5)":           "#55A868",
    "Pure AIRL (λ=0)":          "#C44E52",
    "Pure AIRL (Lambda=0)":     "#C44E52",
    "Naive RL":                 "#8172B2",
    "Naive RL (R_env+λILD)":    "#8172B2",
    "DPP (θ=0.5)":              "#937860",
    "DPP (θ=2.0)":              "#937860",
    "MMR (λ=0.3)":              "#DA8BC3",
}

df1m  = pd.read_csv("submission_package/final_comprehensive_metrics_ml1m.csv")
df25m = pd.read_csv("submission_package/final_comprehensive_metrics_25m.csv")

assert COL_ITEMS in df1m.columns,  f"Column '{COL_ITEMS}' not in ML-1M CSV.  Got: {df1m.columns.tolist()}"
assert COL_ITEMS in df25m.columns, f"Column '{COL_ITEMS}' not in ML-25M CSV. Got: {df25m.columns.tolist()}"

def get(df, model, col):
    row = df[df["Model"] == model]
    if row.empty:
        raise KeyError(f"Model '{model}' not found.\nAvailable: {df['Model'].tolist()}")
    return float(row[col].values[0])


# ══════════════════════════════════════════════════════════════════════════════
# FIG 1 — λ-SWEEP (ML-1M)
# FIX v3: removed ax2.set_zorder + ax.patch lines — they hid the ILD line.
#         Ghost marker is already prevented by explicit handles=[l1,l2].
#         Per-point annotation offsets retained from v2.
# ══════════════════════════════════════════════════════════════════════════════
lam_vals    = [0.0,              0.25,               0.5]
model_names = [PURE_AIRL_1M_KEY, "Kronos (λ=0.25)",  "Kronos (λ=0.5)"]
hit_vals    = [get(df1m, m, "Hit@10") for m in model_names]
ild_vals    = [get(df1m, m, "ILD")    for m in model_names]

fig, ax = plt.subplots(figsize=(8, 5))
ax2 = ax.twinx()
# NOTE: do NOT set ax2.set_zorder or ax.patch.set_visible — hides ILD line

l1, = ax.plot(lam_vals,  hit_vals, "o-",  color="#4C72B0", lw=2.5, ms=9, label="Hit@10")
l2, = ax2.plot(lam_vals, ild_vals, "s--", color="#DD8452", lw=2.5, ms=9, label="ILD")

hit_offsets = [(0,  10), (0,   10), (0,   10)]
ild_offsets = [(0,  10), (-20, -16), (0,  -16)]   # λ=0 up, λ=0.25 left, λ=0.5 down

for lx, h, d, ho, io in zip(lam_vals, hit_vals, ild_vals, hit_offsets, ild_offsets):
    ax.annotate(f"{h:.4f}",  (lx, h), textcoords="offset points",
                xytext=ho, ha="center", fontsize=9, color="#4C72B0")
    ax2.annotate(f"{d:.4f}", (lx, d), textcoords="offset points",
                 xytext=io, ha="center", fontsize=9, color="#DD8452")

ax.set_xlabel("Diversity Penalty  λ")
ax.set_ylabel("Hit@10", color="#4C72B0")
ax2.set_ylabel("ILD",   color="#DD8452")
ax.set_title(
    "Effect of Diversity Penalty λ on Relevance and Diversity\n"
    "MovieLens-1M  (λ=0 = Pure AIRL,  λ=0.25/0.5 = Kronos variants)",
    fontsize=13, fontweight="bold"
)
ax.set_xticks(lam_vals)
ax.tick_params(axis="y", labelcolor="#4C72B0")
ax2.tick_params(axis="y", labelcolor="#DD8452")
ax2.grid(False)
ax.legend(handles=[l1, l2], loc="lower right", framealpha=0.8)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig1_lambda_sweep.png")
plt.close()
print("✅ fig1_lambda_sweep.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 2 — FRONTIER ML-25M  (unchanged from v2)
# ══════════════════════════════════════════════════════════════════════════════
FRONTIER_25M = [
    ("BC Baseline",      "BC Baseline",       False),
    ("Kronos (Ours)",    "Kronos (Ours)",      False),
    ("Naive RL",         NAIVE_RL_25M_KEY,     False),
    ("DPP (θ=2.0)",      "DPP (θ=2.0)",        False),
    ("MMR (λ=0.3)",      "MMR (λ=0.3)",        False),
    ("Pure AIRL (λ=0)",  PURE_AIRL_25M_KEY,    True),
]

fig, ax = plt.subplots(figsize=(9, 6))
items_25m_lookup = {}
for label, model_key, hollow in FRONTIER_25M:
    ild   = get(df25m, model_key, "ILD")
    hit   = get(df25m, model_key, "Hit@10")
    items = int(get(df25m, model_key, COL_ITEMS))
    items_25m_lookup[label] = items
    c     = COLORS.get(model_key, "#888888")
    size  = max(items / 4, 30)
    if hollow:
        ax.scatter(ild, hit, s=size, facecolors="none", edgecolors=c,
                   linewidths=2.5, zorder=5)
        ax.annotate(
            "Pure AIRL\n(!! 10 items -- collapse)", (ild, hit),
            textcoords="offset points", xytext=(8, -22),
            fontsize=9, color=c, fontstyle="italic"
        )
    else:
        ax.scatter(ild, hit, s=size, color=c, alpha=0.85, zorder=5)
        ax.annotate(label, (ild, hit), textcoords="offset points",
                    xytext=(6, 5), fontsize=9, color=c, fontweight="bold")

ax.set_xlabel("ILD  (Intra-List Diversity)",  fontsize=12)
ax.set_ylabel("Hit@10  (Relevance)",          fontsize=12)
ax.set_title(
    "Diversity-Relevance-Coverage Frontier  (MovieLens-25M)\n"
    "Bubble size proportional to unique items recommended across 5,542 users",
    fontsize=13, fontweight="bold"
)
legend_handles = [
    mpatches.Patch(
        color=COLORS.get(mk if not h else PURE_AIRL_25M_KEY, "#888"),
        label=f"{lbl}  ({items_25m_lookup[lbl]:,} items)"
    )
    for lbl, mk, h in FRONTIER_25M
]
ax.legend(handles=legend_handles, loc="lower left", framealpha=0.9, fontsize=9)
ax.set_xlim(0.32, 0.46)
ax.set_ylim(0.256, 0.306)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig2_frontier_25m.png")
plt.close()
print("✅ fig2_frontier_25m.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 3 — FRONTIER ML-1M
# FIX v3a: MMR offset -60 → -80 to stop right-edge clipping
# FIX v3b: Kronos λ=0.5 display-only jitter (+0.003 ILD, -0.002 Hit) for
#          bubble separation — caption must note "jittered slightly for visibility"
# ══════════════════════════════════════════════════════════════════════════════
FRONTIER_1M = [
    ("BC Baseline",     "BC Baseline",    ( 6,   5), 0,      0     ),
    ("Kronos (λ=0.25)", "Kronos (λ=0.25)",(  6,  10), 0,      0     ),
    ("Kronos (λ=0.5)",  "Kronos (λ=0.5)", (  6, -18), 0.003, -0.002),  # display jitter
    (PURE_AIRL_1M_KEY,  PURE_AIRL_1M_KEY, (  6,   5), 0,      0     ),
    ("Naive RL",        NAIVE_RL_1M_KEY,  (  6,   5), 0,      0     ),
    ("DPP (θ=0.5)",     "DPP (θ=0.5)",   (  6,   5), 0,      0     ),
    ("MMR (λ=0.3)",     "MMR (λ=0.3)",   (-80,   5), 0,      0     ),  # -60 → -80
]

fig, ax = plt.subplots(figsize=(9, 6))
items_1m_lookup = {}
for label, model_key, offset, jit_ild, jit_hit in FRONTIER_1M:
    ild   = get(df1m, model_key, "ILD")
    hit   = get(df1m, model_key, "Hit@10")
    items = int(get(df1m, model_key, COL_ITEMS))
    items_1m_lookup[label] = items
    c     = COLORS.get(label, "#888888")
    # Apply display-only jitter for overlapping Kronos bubbles
    disp_ild = ild + jit_ild
    disp_hit = hit + jit_hit
    ax.scatter(disp_ild, disp_hit, s=max(items / 3, 30), color=c, alpha=0.85, zorder=5)
    ax.annotate(label, (disp_ild, disp_hit), textcoords="offset points",
                xytext=offset, fontsize=9, color=c, fontweight="bold")

ax.set_xlabel("ILD  (Intra-List Diversity)",  fontsize=12)
ax.set_ylabel("Hit@10  (Relevance)",          fontsize=12)
ax.set_title(
    "Diversity-Relevance-Coverage Frontier  (MovieLens-1M)\n"
    "Bubble size proportional to unique items recommended across 5,553 users",
    fontsize=13, fontweight="bold"
)
legend_handles = [
    mpatches.Patch(
        color=COLORS.get(lbl, "#888"),
        label=f"{lbl}  ({items_1m_lookup[lbl]:,} items)"
    )
    for lbl, _, _, _, _ in FRONTIER_1M
]
ax.legend(handles=legend_handles, loc="lower right", framealpha=0.9, fontsize=9)
ax.set_xlim(0.595, 0.670)
ax.set_ylim(0.044, 0.116)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig3_frontier_1m.png")
plt.close()
print("✅ fig3_frontier_1m.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 4 — COVERAGE COLLAPSE  (unchanged — publication-ready)
# ══════════════════════════════════════════════════════════════════════════════
COLLAPSE_MODELS = [
    ("Pure AIRL (λ=0)", PURE_AIRL_25M_KEY),
    ("MMR (λ=0.3)",     "MMR (λ=0.3)"),
    ("DPP (θ=2.0)",     "DPP (θ=2.0)"),
    ("Naive RL",        NAIVE_RL_25M_KEY),
    ("BC Baseline",     "BC Baseline"),
    ("Kronos (Ours)",   "Kronos (Ours)"),
]

names_c  = [m[0] for m in COLLAPSE_MODELS]
items_c  = [int(get(df25m, m[1], COL_ITEMS)) for m in COLLAPSE_MODELS]
colors_c = [COLORS.get(m[0], "#888") for m in COLLAPSE_MODELS]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(names_c, items_c, color=colors_c, alpha=0.85,
               edgecolor="white", linewidth=0.8)

for bar, val in zip(bars, items_c):
    ax.text(val + 10, bar.get_y() + bar.get_height() / 2,
            f"{val:,}", va="center", fontsize=11, fontweight="bold")

ax.axvline(x=10, color="red", linestyle=":", linewidth=1.5, alpha=0.8)
ax.text(15, 0.15,
        "Catastrophic collapse\n(10 of 26,744 catalog items)",
        color="red", fontsize=9, va="bottom")

ax.set_xlabel("Unique Items Recommended  (catalog size: 26,744)", fontsize=11)
ax.set_title(
    "Catalog Coverage on MovieLens-25M\n"
    "Unique items recommended across all 5,542 users",
    fontsize=13, fontweight="bold"
)
ax.set_xlim(0, 1750)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig4_coverage_collapse_25m.png")
plt.close()
print("✅ fig4_coverage_collapse_25m.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 5 — McNemar SIGNIFICANCE
# FIX v3a: pad_inches=0.3 on savefig — stops p= label clipping on bottom row
# FIX v3b: separator text x=310 → x=200 — clears BC (ML-25M) bar at ~330
# ══════════════════════════════════════════════════════════════════════════════
sig_rows = [
    # ── ML-1M (bottom, indices 0-2) ───────────────────────────────────────────
    ("Kronos vs BC  (ML-1M)",                  384, 316, "p=0.010 *",   True),
    ("Kronos vs DPP (ML-1M)",                  430, 149, "p<0.001 ***", True),
    ("Kronos vs MMR (ML-1M)",                  372, 161, "p<0.001 ***", True),
    # ── ML-25M (top, indices 3-6) ─────────────────────────────────────────────
    ("Kronos vs BC  (ML-25M)",                 330, 267, "p=0.010 **",  True),
    ("Kronos vs DPP (ML-25M)",                 338, 227, "p<0.001 ***", True),
    ("Kronos vs MMR (ML-25M)",                 326, 230, "p<0.001 ***", True),
    ("Kronos vs Naive RL (ML-25M)\n"
     "!! Kronos loses -- diversity tradeoff",  232, 281, "p=0.031 *",   False),
]

labels     = [r[0] for r in sig_rows]
a_vals     = np.array([r[1] for r in sig_rows])
b_vals     = np.array([r[2] for r in sig_rows])
p_labs     = [r[3] for r in sig_rows]
kronos_win = [r[4] for r in sig_rows]

y = np.arange(len(labels))
h = 0.35

fig, ax = plt.subplots(figsize=(12, 7))

for i, (av, bv, pl, kw) in enumerate(zip(a_vals, b_vals, p_labs, kronos_win)):
    a_color = "#DD8452" if kw else "#C44E52"
    ax.barh(y[i] + h/2, av, h, color=a_color,  alpha=0.85)
    ax.barh(y[i] - h/2, bv, h, color="#4C72B0", alpha=0.85)
    longer = max(av, bv)
    ax.text(longer + 6, y[i], pl, va="center", fontsize=10,
            fontweight="bold",
            color="#C44E52" if not kw else "#333333")

# Separator: ML-1M rows 0-2 (bottom), ML-25M rows 3-6 (top)
ax.axhline(y=2.5, color="gray", linestyle=":", linewidth=1.2, alpha=0.6)
ax.text(200, 2.65,                               # FIX v3b: x=310 → x=200
        "ML-25M above  |  ML-1M below",
        fontsize=9, color="gray", style="italic", ha="center")

ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=10)
ax.set_xlabel("Per-User Win Count  (McNemar's paired test)", fontsize=11)
ax.set_title(
    "McNemar Significance Tests: Kronos vs Baselines\n"
    "ML-1M (5,553 users)  and  ML-25M (5,542 users)",
    fontsize=13, fontweight="bold"
)
ax.set_xlim(0, 620)

legend_handles = [
    mpatches.Patch(color="#DD8452", label="Kronos wins"),
    mpatches.Patch(color="#C44E52", label="Kronos loses (diversity tradeoff)"),
    mpatches.Patch(color="#4C72B0", label="Baseline wins"),
]
ax.legend(handles=legend_handles, loc="lower right", framealpha=0.9)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig5_significance_summary.png",
            bbox_inches="tight", pad_inches=0.3)   # FIX v3a: stops p= clipping
plt.close()
print("✅ fig5_significance_summary.png")

print(f"\n✅ All 5 figures saved to {OUT_DIR}/")
