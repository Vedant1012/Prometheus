#!/usr/bin/env python3
"""
compute_genre_concentration.py — Compute genre concentration for all ML-25M models.
For each model: what fraction of all recommended items belong to the most common genre?
Also reports top-3 genres and unique genre count.
"""
import pandas as pd
import numpy as np
from collections import Counter

# Load genre mapping
movies = pd.read_csv('artifacts/movies.csv')
movie_genres = {}
for _, row in movies.iterrows():
    mid = row['movieId']
    genres = str(row['genres']).split('|')
    movie_genres[mid] = genres

# Load slate logs
slates = pd.read_csv('artifacts/per_episode_slates_all.csv')

# Filter to ML-25M models only
ml25m_models = [m for m in slates['model'].unique() if 'ML-25M' in m]

print(f"{'Model':<40} {'Top Genre':<15} {'Concentration':>14} {'Unique Genres':>14} {'Top-3 Genres'}")
print("=" * 120)

results = []
for model_name in sorted(ml25m_models):
    subset = slates[slates['model'] == model_name]
    
    # Collect all genres across all slates
    all_genres = []
    total_items = 0
    for slate_str in subset['slate']:
        items = [int(x) for x in str(slate_str).split('|') if x.strip()]
        total_items += len(items)
        for mid in items:
            if mid in movie_genres:
                all_genres.extend(movie_genres[mid])
    
    if not all_genres:
        continue
    
    genre_counts = Counter(all_genres)
    total_genre_tags = sum(genre_counts.values())
    top_genre, top_count = genre_counts.most_common(1)[0]
    concentration = top_count / total_genre_tags
    
    top3 = genre_counts.most_common(3)
    top3_str = ", ".join(f"{g}({c/total_genre_tags:.1%})" for g, c in top3)
    
    unique_genres = len(genre_counts)
    
    print(f"  {model_name:<38} {top_genre:<15} {concentration:>13.1%} {unique_genres:>14} {top3_str}")
    
    results.append({
        'model': model_name,
        'top_genre': top_genre,
        'concentration': concentration,
        'unique_genres': unique_genres,
        'total_items': total_items,
    })

print()
print("=" * 120)

# Also do ML-1M
print("\n\nML-1M Models:")
print(f"{'Model':<40} {'Top Genre':<15} {'Concentration':>14} {'Unique Genres':>14} {'Top-3 Genres'}")
print("=" * 120)

ml1m_models = [m for m in slates['model'].unique() if 'ML-1M' in m]
for model_name in sorted(ml1m_models):
    subset = slates[slates['model'] == model_name]
    all_genres = []
    for slate_str in subset['slate']:
        items = [int(x) for x in str(slate_str).split('|') if x.strip()]
        for mid in items:
            if mid in movie_genres:
                all_genres.extend(movie_genres[mid])
    
    if not all_genres:
        continue
    
    genre_counts = Counter(all_genres)
    total_genre_tags = sum(genre_counts.values())
    top_genre, top_count = genre_counts.most_common(1)[0]
    concentration = top_count / total_genre_tags
    top3 = genre_counts.most_common(3)
    top3_str = ", ".join(f"{g}({c/total_genre_tags:.1%})" for g, c in top3)
    unique_genres = len(genre_counts)
    
    print(f"  {model_name:<38} {top_genre:<15} {concentration:>13.1%} {unique_genres:>14} {top3_str}")
