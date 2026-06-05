#!/usr/bin/env python3
"""
fig1_ild_vs_coverage.py — ILD vs Catalog Coverage scatter plot (ML-25M, ep20000)
Figure 1 for Kronos RecSys paper.
Usage: python fig1_ild_vs_coverage.py
Output: figures/ild_vs_coverage_ml25m.png
"""

import os
import json
import plotly.graph_objects as go

os.makedirs("figures", exist_ok=True)

# ── DATA (from eval_kronos_ep20000.csv, ML-25M) ───────────────────────────────
data = {
    'Kronos Full':    {'ild': 0.2420, 'cov': 0.0658},
    'Kronos λ=0.25': {'ild': 0.3975, 'cov': 0.0181},
    'Kronos No-Ctx':  {'ild': 0.2877, 'cov': 0.0607},
    'DQN':            {'ild': 0.3172, 'cov': 0.0301},
    'BC':             {'ild': 0.3469, 'cov': 0.0125},
    'Pure AIRL':      {'ild': 0.2389, 'cov': 0.0515},
    'Naive RL':       {'ild': 0.3521, 'cov': 0.0310},
    'MMR':            {'ild': 0.4272, 'cov': 0.0038},
    'DPP':            {'ild': 0.3630, 'cov': 0.0004},
}

# ── GROUPS ────────────────────────────────────────────────────────────────────
groups = [
    ('RL / BC Baselines', ['DQN', 'BC', 'Naive RL'],                     'circle',  '#7F8C8D', 12),
    ('AIRL Variants',     ['Pure AIRL', 'Kronos Full', 'Kronos No-Ctx'], 'square',  '#E67E22', 12),
    ('Post-hoc (Rigid)',  ['MMR', 'DPP'],                                'diamond', '#E74C3C', 14),
    ('Kronos λ=0.25',    ['Kronos λ=0.25'],                              'star',    '#27AE60', 20),
]

label_pos = {
    'Kronos λ=0.25': 'top center',
    'MMR':           'middle right',
    'DPP':           'middle right',
    'BC':            'bottom center',
    'Pure AIRL':     'middle left',
    'Kronos Full':   'top left',
    'Kronos No-Ctx': 'top center',
    'DQN':           'top right',
    'Naive RL':      'bottom right',
}

# ── FIGURE ────────────────────────────────────────────────────────────────────
fig = go.Figure()

# Rigidity zone shading + label
fig.add_shape(type="rect", x0=0.395, x1=0.445, y0=-0.3, y1=8.8,
              fillcolor="rgba(231,76,60,0.08)", line_width=0, layer="below")
fig.add_annotation(x=0.42, y=8.2, text="Rigidity Zone", showarrow=False,
                   font=dict(size=10, color="#C0392B"))

for gname, models, sym, col, sz in groups:
    fig.add_trace(go.Scatter(
        x=[data[m]['ild'] for m in models],
        y=[data[m]['cov'] * 100 for m in models],
        mode='markers+text',
        name=gname,
        marker=dict(symbol=sym, size=sz, color=col, line=dict(width=1.5, color='white')),
        text=models,
        textposition=[label_pos[m] for m in models],
        textfont=dict(size=9),
        hovertemplate="<b>%{text}</b><br>ILD: %{x:.3f}<br>Cov: %{y:.2f}%<extra></extra>",
    ))

fig.update_layout(
    title=dict(
        text="ILD vs Catalog Coverage — ML-25M (ep20000)",  # shorter, no subtitle
        x=0.5, xanchor='center'
    ),
    legend=dict(
        orientation='h',
        yanchor='bottom', y=1.02,
        xanchor='center', x=0.5,
        font=dict(size=10),
        bgcolor='rgba(255,255,255,0.8)',
        bordercolor='#CCCCCC',
        borderwidth=1
    ),
    margin=dict(l=65, r=45, t=100, b=65),
    width=800, height=540,
    plot_bgcolor='white',
    paper_bgcolor='white',
)
fig.update_xaxes(title_text="Intra-List Diversity (ILD)", range=[0.17, 0.46], dtick=0.05,
                 showgrid=True, gridcolor='#EBEBEB', zeroline=False)
fig.update_yaxes(title_text="Catalog Coverage (%)", range=[-0.3, 9.0], dtick=2.0,
                 showgrid=True, gridcolor='#EBEBEB', zeroline=False)
fig.update_traces(cliponaxis=False)

# ── SAVE ──────────────────────────────────────────────────────────────────────
out = "figures/ild_vs_coverage_ml25m.png"
fig.write_image(out, scale=2)
print(f"✅ Saved: {out}")
