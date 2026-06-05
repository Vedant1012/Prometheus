#!/usr/bin/env python3
"""
fig3_training_dynamics.py — Generate Figure 3 for the Kronos RecSys paper.

Reads training_curve_ml25m.csv and training_curve_ml1m.csv, produces a
publication-quality dual-panel figure showing how ILD and NDCG evolve
over training episodes for each model variant.

Usage:
  python fig3_training_dynamics.py
  python fig3_training_dynamics.py --ml25m artifacts/training_curve_ml25m.csv --ml1m artifacts/training_curve_ml1m.csv

Output: figures/fig3_training_dynamics.png (+ .pdf)
"""

import os
import argparse
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ══════════════════════════════════════════════════════════════════════════════
# STYLE
# ══════════════════════════════════════════════════════════════════════════════
MODEL_COLORS = {
    "Kronos Full":   "#2563EB",   # blue
    "Kronos λ=0.25": "#16A34A",  # green
    "Pure AIRL":     "#DC2626",   # red
}

MODEL_DASH = {
    "Kronos Full":    "solid",
    "Kronos λ=0.25":  "solid",
    "Pure AIRL":      "dash",
}

FONT_FAMILY = "Inter, Helvetica Neue, Arial, sans-serif"


def make_figure(df_25m, df_1m=None):
    """
    Primary figure: ML-25M dual-panel (ILD + NDCG).
    If ML-1M data is provided, adds a second row for cross-dataset comparison.
    """
    has_1m = df_1m is not None and not df_1m.empty
    n_rows = 2 if has_1m else 1
    row_heights = [0.5, 0.5] if has_1m else [1.0]

    subplot_titles = [
        "<b>(a)</b> Intra-List Diversity (ML-25M)",
        "<b>(b)</b> NDCG@10 (ML-25M)",
    ]
    if has_1m:
        subplot_titles += [
            "<b>(c)</b> Intra-List Diversity (ML-1M)",
            "<b>(d)</b> NDCG@10 (ML-1M)",
        ]

    fig = make_subplots(
        rows=n_rows, cols=2,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.10,
        vertical_spacing=0.18 if has_1m else 0.0,
        row_heights=row_heights,
    )

    # ── Helper to add traces ──────────────────────────────────────────────
    def add_model_traces(df, row):
        models = df["model"].unique()
        for model in models:
            md = df[df["model"] == model].sort_values("episode")
            color = MODEL_COLORS.get(model, "#888888")
            dash  = MODEL_DASH.get(model, "solid")
            show_legend = (row == 1)  # legend only on first row

            # ILD trace (col 1)
            fig.add_trace(
                go.Scatter(
                    x=md["episode"] / 1000,
                    y=md["ild"],
                    name=model,
                    mode="lines+markers",
                    line=dict(color=color, width=2.5, dash=dash),
                    marker=dict(size=5, color=color),
                    showlegend=show_legend,
                    legendgroup=model,
                ),
                row=row, col=1,
            )

            # NDCG trace (col 2)
            fig.add_trace(
                go.Scatter(
                    x=md["episode"] / 1000,
                    y=md["ndcg"],
                    name=model,
                    mode="lines+markers",
                    line=dict(color=color, width=2.5, dash=dash),
                    marker=dict(size=5, color=color),
                    showlegend=False,
                    legendgroup=model,
                ),
                row=row, col=2,
            )

    # ── Add ML-25M traces ─────────────────────────────────────────────────
    add_model_traces(df_25m, row=1)

    # ── Add ML-1M traces (if available) ───────────────────────────────────
    if has_1m:
        add_model_traces(df_1m, row=2)

    # ── Collapse annotation for ML-25M ILD panel ─────────────────────────
    # Mark the phase transition zone where Kronos Full ILD drops
    kronos_full = df_25m[df_25m["model"] == "Kronos Full"].sort_values("episode")
    if not kronos_full.empty:
        # Find the episode with biggest ILD drop
        ild_vals = kronos_full["ild"].values
        eps_vals = kronos_full["episode"].values
        if len(ild_vals) > 1:
            diffs = ild_vals[1:] - ild_vals[:-1]
            worst_idx = diffs.argmin()
            collapse_ep = eps_vals[worst_idx + 1] / 1000
            collapse_ild = ild_vals[worst_idx + 1]

            fig.add_annotation(
                x=collapse_ep, y=collapse_ild,
                text="diversity<br>collapse",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.2,
                arrowcolor="#DC2626",
                ax=40, ay=-40,
                font=dict(size=10, color="#DC2626", family=FONT_FAMILY),
                xref="x",
                yref="y",
            )

    # ── Layout ────────────────────────────────────────────────────────────
    fig_height = 750 if has_1m else 420
    fig.update_layout(
        width=900,
        height=fig_height,
        template="plotly_white",
        font=dict(family=FONT_FAMILY, size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="center",
            x=0.5,
            font=dict(size=12),
            bgcolor="rgba(255,255,255,0.8)",
        ),
        margin=dict(l=60, r=30, t=100, b=50),
    )

    # ── Axis labels ───────────────────────────────────────────────────────
    x_label = "Training Episode (×1000)"

    # Row 1 — ML-25M
    fig.update_xaxes(title_text=x_label, row=1, col=1)
    fig.update_xaxes(title_text=x_label, row=1, col=2)
    fig.update_yaxes(title_text="ILD", row=1, col=1, range=[0.0, 0.55])
    fig.update_yaxes(title_text="NDCG@10", row=1, col=2, range=[0.0, 0.08])

    if has_1m:
        fig.update_xaxes(title_text=x_label, row=2, col=1)
        fig.update_xaxes(title_text=x_label, row=2, col=2)
        fig.update_yaxes(title_text="ILD", row=2, col=1, range=[0.55, 0.70])
        fig.update_yaxes(title_text="NDCG@10", row=2, col=2, range=[0.0, 0.025])

    return fig


def main():
    parser = argparse.ArgumentParser(description="Generate Figure 3 — Training Dynamics")
    parser.add_argument("--ml25m", type=str, default="artifacts/training_curve_ml25m.csv")
    parser.add_argument("--ml1m",  type=str, default="artifacts/training_curve_ml1m.csv")
    parser.add_argument("--out",   type=str, default="figures/fig3_training_dynamics")
    parser.add_argument("--no-ml1m", action="store_true", help="Skip ML-1M panel")
    args = parser.parse_args()

    # Load data
    print("Loading ML-25M data...")
    df_25m = pd.read_csv(args.ml25m)
    print(f"  {len(df_25m)} rows, models: {df_25m['model'].unique().tolist()}")

    df_1m = None
    if not args.no_ml1m and os.path.exists(args.ml1m):
        print("Loading ML-1M data...")
        df_1m = pd.read_csv(args.ml1m)
        print(f"  {len(df_1m)} rows, models: {df_1m['model'].unique().tolist()}")
    else:
        print("ML-1M data not found or skipped — generating ML-25M only figure")

    # Generate figure
    fig = make_figure(df_25m, df_1m)

    # Save
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    png_path = f"{args.out}.png"
    fig.write_image(png_path, scale=3)
    print(f"✅ Saved PNG → {png_path}")

    # Also show summary stats
    print("\n── ML-25M Training Dynamics Summary ──")
    for model in df_25m["model"].unique():
        md = df_25m[df_25m["model"] == model].sort_values("episode")
        first_ild = md.iloc[0]["ild"]
        last_ild  = md.iloc[-1]["ild"]
        delta_pct = (last_ild - first_ild) / first_ild * 100
        print(f"  {model:<20}  ILD: {first_ild:.4f} → {last_ild:.4f}  ({delta_pct:+.1f}%)")


if __name__ == "__main__":
    main()
