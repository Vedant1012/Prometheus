#!/usr/bin/env python3
"""
compute_genre_concentration_v2.py — Per-slate genre concentration, matching the paper's methodology.
For each slate: what fraction of the 10 items contain the most common genre in that slate?
Average across all slates.
"""
import pandas as pd
import numpy as np
from collections import Counter

# Load genre mapping
movies = pd.read_csv('artifacts/movies.csv')
genre_map = {}
for _, row in movies.iterrows():
    genre_map[row['movieId']] = set(row['genres'].split('|')) if pd.notna(row['genres']) else set()

# Load slate logs
slates = pd.read_csv('artifacts/per_episode_slates_all.csv')

print(f"{'Model':<40} {'Top Genre Conc':>15} {'≥5 Genre Slates':>16}")
print("=" * 75)

for dataset_label in ['ML-25M', 'ML-1M']:
    print(f"\n--- {dataset_label} ---")
    models = sorted([m for m in slates['model'].unique() if dataset_label in m])
    
    for model_name in models:
        subset = slates[slates['model'] == model_name]
        
        per_slate_conc = []
        multi_genre_pct = []
        
        for _, row in subset.iterrows():
            movie_ids = [int(x) for x in str(row['slate']).split('|')]
            all_genres = [genre_map.get(mid, set()) for mid in movie_ids]
            unique_genres = set().union(*all_genres) if all_genres else set()
            
            multi_genre_pct.append(1.0 if len(unique_genres) >= 5 else 0.0)
            
            # Per-slate top genre concentration
            genre_counts = Counter()
            for gset in all_genres:
                for g in gset:
                    genre_counts[g] += 1
            
            if genre_counts:
                top_count = genre_counts.most_common(1)[0][1]
                per_slate_conc.append(top_count / len(movie_ids))
            else:
                per_slate_conc.append(0.0)
        
        avg_conc = np.mean(per_slate_conc) * 100
        avg_multi = np.mean(multi_genre_pct) * 100
        
        print(f"  {model_name:<38} {avg_conc:>14.1f}% {avg_multi:>15.1f}%")
