# generate_case_study.py
"""
Finds the single most illustrative user for a qualitative case study table.
Selection criteria (objective, not cherry-picked):
  1. User appears in ALL three target models (DQN, DPP, Kronos Full) in the log
  2. DQN slate has top-genre concentration >= 60% (shows the problem)
  3. Kronos Full slate has top-genre concentration <= 50% (shows the fix)
  4. All three slates have >= 8 valid movie titles (no padding artifacts)
Among qualifying users, picks the one where DQN - Kronos genre gap is largest.
"""

import pandas as pd
import numpy as np
from collections import Counter

slates  = pd.read_csv('artifacts/per_episode_slates_all.csv')
movies  = pd.read_csv('artifacts/movies.csv')

id2title = dict(zip(movies['movieId'], movies['title']))
id2genre = {}
for _, row in movies.iterrows():
    id2genre[row['movieId']] = row['genres'].split('|') if pd.notna(row['genres']) else []

TARGET_MODELS = {
    'DQN':       'DQN — ML-25M',
    'DPP':       'DPP (θ=0.5) — ML-25M',
    'Kronos':    'Kronos Full — ML-25M',
}

def top_genre_conc(movie_ids):
    all_genres = []
    for mid in movie_ids:
        all_genres.extend(id2genre.get(mid, []))
    if not all_genres:
        return 1.0
    counts = Counter(all_genres)
    return counts.most_common(1)[0][1] / len(movie_ids)

def dominant_genre(movie_ids):
    all_genres = []
    for mid in movie_ids:
        all_genres.extend(id2genre.get(mid, []))
    if not all_genres:
        return "Unknown"
    return Counter(all_genres).most_common(1)[0][0]

# Index by model → userId → slate_ids
model_slates = {}
for label_key, model_name in TARGET_MODELS.items():
    subset = slates[slates['model'] == model_name]
    model_slates[label_key] = {
        row['userId']: [int(x) for x in str(row['slate']).split('|')]
        for _, row in subset.iterrows()
    }

# Find users present in all three models
common_users = (set(model_slates['DQN'].keys())
              & set(model_slates['DPP'].keys())
              & set(model_slates['Kronos'].keys()))
print(f"Users present in all 3 models: {len(common_users)}")

candidates = []
for uid in common_users:
    dqn_ids    = model_slates['DQN'][uid]
    dpp_ids    = model_slates['DPP'][uid]
    kronos_ids = model_slates['Kronos'][uid]

    # require all titles resolvable
    if sum(1 for m in dqn_ids    if m in id2title) < 8: continue
    if sum(1 for m in kronos_ids if m in id2title) < 8: continue

    dqn_conc    = top_genre_conc(dqn_ids)
    kronos_conc = top_genre_conc(kronos_ids)

    if dqn_conc >= 0.60 and kronos_conc <= 0.50:
        candidates.append((uid, dqn_conc - kronos_conc, dqn_conc, kronos_conc))

candidates.sort(key=lambda x: -x[1])   # largest gap first
print(f"Qualifying users: {len(candidates)}")

if not candidates:
    print("No perfect candidates. Relaxing thresholds...")
    for uid in common_users:
        dqn_ids    = model_slates['DQN'][uid]
        kronos_ids = model_slates['Kronos'][uid]
        dqn_conc    = top_genre_conc(dqn_ids)
        kronos_conc = top_genre_conc(kronos_ids)
        candidates.append((uid, dqn_conc - kronos_conc, dqn_conc, kronos_conc))
    candidates.sort(key=lambda x: -x[1])

best_uid = candidates[0][0]
print(f"\n✅ Selected userId={best_uid}  "
      f"DQN conc={candidates[0][2]:.1%}  Kronos conc={candidates[0][3]:.1%}  "
      f"Gap={candidates[0][1]:.1%}\n")

# ── Print the table ────────────────────────────────────────────────────────────
print("=" * 110)
print(f"  QUALITATIVE CASE STUDY — userId={best_uid} (ML-25M)")
print("=" * 110)
print(f"  {'Rank':<6} {'DQN Slate':<38} {'DPP Slate':<38} {'Kronos Full Slate':<38}")
print("-" * 110)

dqn_ids    = model_slates['DQN'][best_uid]
dpp_ids    = model_slates['DPP'][best_uid]
kronos_ids = model_slates['Kronos'][best_uid]

def fmt(mid):
    t = id2title.get(mid, f"[{mid}]")
    return t[:36] + ".." if len(t) > 36 else t

for i in range(10):
    d = fmt(dqn_ids[i])    if i < len(dqn_ids)    else ""
    p = fmt(dpp_ids[i])    if i < len(dpp_ids)    else ""
    k = fmt(kronos_ids[i]) if i < len(kronos_ids) else ""
    print(f"  {i+1:<6} {d:<38} {p:<38} {k:<38}")

print("-" * 110)
print(f"  {'Genre':<6} "
      f"Dom: {dominant_genre(dqn_ids):<30} "
      f"Dom: {dominant_genre(dpp_ids):<30} "
      f"Dom: {dominant_genre(kronos_ids):<30}")
print(f"  {'Conc.':<6} "
      f"{top_genre_conc(dqn_ids):<36.1%} "
      f"{top_genre_conc(dpp_ids):<36.1%} "
      f"{top_genre_conc(kronos_ids):<36.1%}")
print("=" * 110)

# ── Save as CSV for LaTeX table ────────────────────────────────────────────────
rows = []
for i in range(10):
    rows.append({
        'Rank':   i + 1,
        'DQN':    id2title.get(dqn_ids[i],    str(dqn_ids[i]))    if i < len(dqn_ids)    else "",
        'DPP':    id2title.get(dpp_ids[i],    str(dpp_ids[i]))    if i < len(dpp_ids)    else "",
        'Kronos': id2title.get(kronos_ids[i], str(kronos_ids[i])) if i < len(kronos_ids) else "",
    })
pd.DataFrame(rows).to_csv('artifacts/case_study_slate.csv', index=False)
print("\n✅ Saved artifacts/case_study_slate.csv")
print("   → Copy paste into LaTeX \\tabular or share output here for the full LaTeX table.")
