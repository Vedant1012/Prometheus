#!/usr/bin/env python3
"""
generate_figures.py
-------------------
Generates all paper figures from locked eval data.
Run: python generate_figures.py

Requirements: matplotlib, numpy
Output: figures/ directory with PDF + PNG at 300 DPI
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os

os.makedirs("figures", exist_ok=True)

# ── Locked data (eval_kronos_all.csv) ────────────────────────────────────────
CATALOG_1M  = 3706
CATALOG_25M = 26744
USERS_1M    = 5553
USERS_25M   = 5542

MODELS = [
    "Kronos Full",
    "Kronos No-Context",
    "DQN",
    "BC Baseline",
    "Pure AIRL",
    "Naive RL",
    "MMR (λ=0.5)",
    "DPP (θ=0.5)",
]

DATA = {
    "Kronos Full":       dict(ndcg_1m=0.02343, ild_1m=0.63632, hit_1m=0.097,
                               cov_1m=0.43034,  ndcg_25m=0.05906, ild_25m=0.44550,
                               hit_25m=0.273,   cov_25m=0.00045),
    "Kronos No-Context": dict(ndcg_1m=0.02136, ild_1m=0.63167, hit_1m=0.099,
                               cov_1m=0.43832,  ndcg_25m=0.05564, ild_25m=0.34718,
                               hit_25m=0.256,   cov_25m=0.02487),
    "DQN":               dict(ndcg_1m=0.02986, ild_1m=0.59425, hit_1m=0.125,
                               cov_1m=0.33196,  ndcg_25m=0.06021, ild_25m=0.32071,
                               hit_25m=0.276,   cov_25m=0.02430),
    "BC Baseline":       dict(ndcg_1m=0.01770, ild_1m=0.61360, hit_1m=0.080,
                               cov_1m=0.32449,  ndcg_25m=0.05915, ild_25m=0.34686,
                               hit_25m=0.273,   cov_25m=0.01253),
    "Pure AIRL":         dict(ndcg_1m=0.01881, ild_1m=0.63218, hit_1m=0.081,
                               cov_1m=0.43987,  ndcg_25m=0.05704, ild_25m=0.45132,
                               hit_25m=0.274,   cov_25m=0.00041),
    "Naive RL":          dict(ndcg_1m=0.02155, ild_1m=0.62595, hit_1m=0.095,
                               cov_1m=0.44141,  ndcg_25m=0.05285, ild_25m=0.35208,
                               hit_25m=0.263,   cov_25m=0.03100),
    "MMR (λ=0.5)":       dict(ndcg_1m=0.01502, ild_1m=0.67132, hit_1m=0.071,
                               cov_1m=0.35076,  ndcg_25m=0.06260, ild_25m=0.42717,
                               hit_25m=0.283,   cov_25m=0.00378),
    "DPP (θ=0.5)":       dict(ndcg_1m=0.01584, ild_1m=0.61224, hit_1m=0.079,
                               cov_1m=0.27968,  ndcg_25m=0.06611, ild_25m=0.36297,
                               hit_25m=0.286,   cov_25m=0.00037),
}

COLORS = {
    "Kronos Full":       "#e63946",
    "Kronos No-Context": "#457b9d",
    "DQN":               "#2a9d8f",
    "BC Baseline":       "#264653",
    "Pure AIRL":         "#f4a261",
    "Naive RL":          "#8338ec",
    "MMR (λ=0.5)":       "#fb8500",
    "DPP (θ=0.5)":       "#6d6875",
}

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
    "figure.dpi":        300,
})


def save(name):
    plt.savefig(f"figures/{name}.pdf", bbox_inches="tight")
    plt.savefig(f"figures/{name}.png", bbox_inches="tight", dpi=300)
    plt.close()
    print(f"  ✓ figures/{name}.pdf  +  .png")


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Diversity-Relevance-Coverage Frontier  ML-1M
# ════════════════════════════════════════════════════════════════════════════
print("Generating fig1_frontier_1m ...")

OFFSETS_1M = {
    "Kronos Full":       ( 0,  12),
    "Kronos No-Context": ( 0, -15),
    "DQN":               (-22,  8),
    "BC Baseline":       (-22, -13),
    "Pure AIRL":         ( 22,  8),
    "Naive RL":          (  0, -15),
    "MMR (λ=0.5)":       (  0,  12),
    "DPP (θ=0.5)":       ( 24,  0),
}

fig, ax = plt.subplots(figsize=(10, 7))
for m in MODELS:
    d = DATA[m]
    cov_items = d["cov_1m"] * CATALOG_1M
    size      = max(90, cov_items * 0.55)
    is_k      = (m == "Kronos Full")
    ax.scatter(d["ild_1m"], d["ndcg_1m"],
               s=size, color=COLORS[m],
               edgecolors="black" if is_k else COLORS[m],
               linewidths=2.0 if is_k else 0.6,
               alpha=0.88, zorder=5)
    ox, oy = OFFSETS_1M[m]
    ax.annotate(
        f"{m}\n({int(cov_items):,} items)",
        (d["ild_1m"], d["ndcg_1m"]),
        textcoords="offset points", xytext=(ox, oy),
        ha="center", va="bottom" if oy >= 0 else "top",
        fontsize=8, fontweight="bold" if is_k else "normal",
        color=COLORS[m],
    )

ax.set_xlabel("Intra-List Diversity (ILD)", fontsize=12, labelpad=8)
ax.set_ylabel("NDCG@10",               fontsize=12, labelpad=8)
ax.set_title("Diversity–Relevance–Coverage Frontier  (ML-1M)",
             fontsize=13, fontweight="bold", pad=10)
ax.text(0.5, 1.012,
        f"Bubble size ∝ unique items recommended across {USERS_1M:,} users",
        transform=ax.transAxes, ha="center", fontsize=9, color="#555555")
plt.tight_layout()
save("fig1_frontier_1m")


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Diversity-Relevance-Coverage Frontier  ML-25M
# ════════════════════════════════════════════════════════════════════════════
print("Generating fig2_frontier_25m ...")

OFFSETS_25M = {
    "Kronos Full":       (  0,  12),
    "Kronos No-Context": (  0, -15),
    "DQN":               (  0, -15),
    "BC Baseline":       (-24,   6),
    "Pure AIRL":         ( 24,   6),
    "Naive RL":          (  0,  12),
    "MMR (λ=0.5)":       ( 24,   0),
    "DPP (θ=0.5)":       (  0, -15),
}

fig, ax = plt.subplots(figsize=(10, 7))
for m in MODELS:
    d = DATA[m]
    cov_items = d["cov_25m"] * CATALOG_25M
    size      = max(60, cov_items * 0.90)
    is_k      = (m == "Kronos Full")
    collapse  = (cov_items < 50)
    ax.scatter(d["ild_25m"], d["ndcg_25m"],
               s=size, color=COLORS[m],
               edgecolors="black"   if is_k      else
                          "#d62728" if collapse   else COLORS[m],
               linewidths=2.0 if is_k else (1.8 if collapse else 0.6),
               alpha=0.88, zorder=5)
    ox, oy = OFFSETS_25M[m]
    label  = f"{m}\n({int(cov_items):,} items)" + ("  ⚠" if collapse else "")
    ax.annotate(
        label,
        (d["ild_25m"], d["ndcg_25m"]),
        textcoords="offset points", xytext=(ox, oy),
        ha="center", va="bottom" if oy >= 0 else "top",
        fontsize=8, fontweight="bold" if is_k else "normal",
        color="#d62728" if collapse else COLORS[m],
    )

ax.set_xlabel("Intra-List Diversity (ILD)", fontsize=12, labelpad=8)
ax.set_ylabel("NDCG@10",               fontsize=12, labelpad=8)
ax.set_title("Diversity–Relevance–Coverage Frontier  (ML-25M)",
             fontsize=13, fontweight="bold", pad=10)
ax.text(0.5, 1.012,
        f"Bubble size ∝ coverage  |  ⚠ = collapse (<50 items / {CATALOG_25M:,} catalog)",
        transform=ax.transAxes, ha="center", fontsize=9, color="#555555")
plt.tight_layout()
save("fig2_frontier_25m")


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Catalog Coverage Collapse  ML-25M
# ════════════════════════════════════════════════════════════════════════════
print("Generating fig3_coverage_25m ...")

order = sorted(MODELS, key=lambda m: DATA[m]["cov_25m"] * CATALOG_25M)
vals  = [DATA[m]["cov_25m"] * CATALOG_25M for m in order]
AIRL_COLLAPSED = {"Kronos Full", "Pure AIRL"}
bcolors = ["#d62728" if m in AIRL_COLLAPSED else COLORS[m]
           for m, v in zip(order, vals)]

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.barh(range(len(order)), vals,
        color=bcolors, edgecolor="white", linewidth=0.4, height=0.62)
for i, (v, m) in enumerate(zip(vals, order)):
    ax.text(v + 12, i, f"{int(v):,}",
            va="center", fontsize=9,
            fontweight="bold" if v < 50 else "normal",
            color="#d62728" if m in AIRL_COLLAPSED else "#333333")
ax.axvline(50, color="#d62728", linestyle=":", linewidth=1.5,
           alpha=0.75, label="Collapse threshold  (<50 items)")
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order, fontsize=10)
ax.set_xlabel("Unique Items Recommended", fontsize=11, labelpad=8)
ax.set_title(f"Catalog Coverage  —  ML-25M  ({CATALOG_25M:,} items)",
             fontsize=13, fontweight="bold", pad=18)
ax.text(0.5, 1.022,
        f"AIRL-trained models with slate context collapse to <15 unique items across {USERS_25M:,} users",
        transform=ax.transAxes, ha="center", fontsize=9, color="#555555")
ax.set_xlim(0, max(vals) * 1.22)
ax.legend(fontsize=9, framealpha=0.8, loc="lower right")
plt.tight_layout()
save("fig3_coverage_25m")


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — ILD vs NDCG@10  (both datasets, side-by-side)
# ════════════════════════════════════════════════════════════════════════════
print("Generating fig4_ild_vs_ndcg ...")

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, (ild_k, ndcg_k, title) in zip(
        axes,
        [("ild_1m",  "ndcg_1m",  "ML-1M"),
         ("ild_25m", "ndcg_25m", "ML-25M")]):
    for m in MODELS:
        d    = DATA[m]
        is_k = (m == "Kronos Full")
        ph   = m in ["MMR (λ=0.5)", "DPP (θ=0.5)"]
        mk   = "*" if is_k else ("D" if ph else "o")
        sz   = 300 if is_k else (110 if ph else 85)
        ax.scatter(d[ild_k], d[ndcg_k],
                   s=sz, c=COLORS[m], marker=mk,
                   edgecolors="black" if is_k else COLORS[m],
                   linewidths=1.8 if is_k else 0.5,
                   alpha=0.90, zorder=5, label=m)
    ax.set_xlabel("ILD",     fontsize=11, labelpad=7)
    ax.set_ylabel("NDCG@10", fontsize=11, labelpad=7)
    ax.set_title(title,      fontsize=12, fontweight="bold")

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels,
           loc="lower center", ncol=4,
           bbox_to_anchor=(0.5, -0.14),
           fontsize=9, framealpha=0.9,
           title="★ Kronos Full  |  ◆ Post-hoc reranking  |  ● Learned policy",
           title_fontsize=8)
fig.suptitle("ILD vs NDCG@10 — All Models",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
save("fig4_ild_vs_ndcg")


print()
print("════════════════════════════════════════════════════════")
print(f"  All figures saved to ./figures/  (PDF + PNG, 300 DPI)")
print("════════════════════════════════════════════════════════")
print()
print("  fig1_frontier_1m   — bubble chart: ILD × NDCG@10 × Coverage, ML-1M")
print("  fig2_frontier_25m  — bubble chart: ILD × NDCG@10 × Coverage, ML-25M")
print("  fig3_coverage_25m  — bar chart: coverage collapse, ML-25M")
print("  fig4_ild_vs_ndcg   — scatter: ILD vs NDCG@10, both datasets")
print()