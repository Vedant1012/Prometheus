#!/usr/bin/env python3
"""
fig2_lambda_sweep.py — λ ablation: NDCG@10 and ILD vs diversity penalty strength
Figure 2 for Kronos RecSys paper.
Data source: artifacts/eval_kronos_ep20000.csv (ep20000 checkpoints)
Output: figures/fig2_lambda_sweep.png
"""

import os, json
import plotly.graph_objects as go
from plotly.subplots import make_subplots

os.makedirs("figures", exist_ok=True)

# ── DATA from eval_kronos_ep20000.csv ─────────────────────────────────────────
lambdas = [0.0, 0.25, 0.5]

ml25m = {
    'ndcg': [0.032944, 0.057015, 0.031866],   # Pure AIRL, Kronos λ=0.25, Kronos Full
    'ild':  [0.238899, 0.397529, 0.241966],
}
ml1m = {
    'ndcg': [0.019690, 0.021173, 0.020312],
    'ild':  [0.632478, 0.632130, 0.633680],
}

# ── FIGURE ────────────────────────────────────────────────────────────────────
fig = make_subplots(
    rows=1, cols=2,
    subplot_titles=("ML-25M (59k items)", "ML-1M (3.7k items)"),
    horizontal_spacing=0.14
)

colors = {'ndcg': '#2980B9', 'ild': '#E74C3C'}

for col, dataset in enumerate([ml25m, ml1m], 1):
    show_legend = (col == 1)

    fig.add_trace(go.Scatter(
        x=lambdas, y=dataset['ndcg'],
        mode='lines+markers',
        name='NDCG@10',
        line=dict(color=colors['ndcg'], width=2.5),
        marker=dict(size=10, color=colors['ndcg']),
        legendgroup='ndcg', showlegend=show_legend,
        hovertemplate="λ=%{x}<br>NDCG@10=%{y:.4f}<extra></extra>",
    ), row=1, col=col)

    fig.add_trace(go.Scatter(
        x=lambdas, y=dataset['ild'],
        mode='lines+markers',
        name='ILD',
        line=dict(color=colors['ild'], width=2.5, dash='dash'),
        marker=dict(size=10, color=colors['ild'], symbol='diamond'),
        legendgroup='ild', showlegend=show_legend,
        hovertemplate="λ=%{x}<br>ILD=%{y:.4f}<extra></extra>",
    ), row=1, col=col)

    fig.add_vline(x=0.25, line_dash="dot", line_color="#27AE60",
                  line_width=1.5, row=1, col=col)

fig.add_annotation(x=0.25, y=0.0600, text="λ=0.25<br>optimal",
                   showarrow=False, font=dict(size=10, color='#27AE60'),
                   xref='x', yref='y')
fig.add_annotation(x=0.25, y=0.6380, text="no effect",
                   showarrow=False, font=dict(size=10, color='#27AE60'),
                   xref='x2', yref='y2')

fig.update_layout(
    title=dict(text="λ Ablation: NDCG@10 and ILD vs Diversity Penalty Strength"),
    legend=dict(orientation='h', yanchor='bottom', y=1.05, xanchor='center', x=0.5),
    width=860, height=420,
    margin=dict(l=60, r=40, t=100, b=60),
    plot_bgcolor='white', paper_bgcolor='white',
)
fig.update_xaxes(title_text="λ (penalty strength)", tickvals=[0, 0.25, 0.5],
                 showgrid=True, gridcolor='#EBEBEB', row=1, col=1)
fig.update_xaxes(title_text="λ (penalty strength)", tickvals=[0, 0.25, 0.5],
                 showgrid=True, gridcolor='#EBEBEB', row=1, col=2)
fig.update_yaxes(title_text="Score", showgrid=True, gridcolor='#EBEBEB', row=1, col=1)
fig.update_yaxes(title_text="Score", showgrid=True, gridcolor='#EBEBEB', row=1, col=2)

# ── SAVE ──────────────────────────────────────────────────────────────────────
out = "figures/fig2_lambda_sweep.png"
fig.write_image(out, scale=2)
print(f"✅ Saved: {out}")
