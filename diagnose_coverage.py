#!/usr/bin/env python3
"""
diagnose_coverage.py — Investigate the coverage anomaly at λ=0.10 and λ=0.75 on ML-25M.
Reads the slate log from the most recent evaluation and counts unique items per model.
"""
import pandas as pd
import numpy as np

df = pd.read_csv('artifacts/per_episode_slates_all.csv')
print(f"Total rows in slate log: {len(df)}")
print(f"Columns: {df.columns.tolist()}")
print()

# Show all ML-25M models
models_25m = df[df['model'].str.contains('ML-25M')]
unique_models = models_25m['model'].unique()
print(f"ML-25M models in slate log: {len(unique_models)}")

for model_name in sorted(unique_models):
    subset = df[df['model'] == model_name]
    n_episodes = len(subset)
    
    # Count unique items across all slates
    all_items = set()
    for slate_str in subset['slate']:
        items = str(slate_str).split('|')
        all_items.update(items)
    
    # Count how many unique slates (exact duplicates)
    unique_slates = subset['slate'].nunique()
    
    print(f"\n  {model_name}:")
    print(f"    Episodes: {n_episodes}")
    print(f"    Unique items recommended: {len(all_items)}")
    print(f"    Unique slate compositions: {unique_slates} / {n_episodes}")
    
    # Show the most common slate
    top_slates = subset['slate'].value_counts().head(3)
    print(f"    Top 3 most repeated slates:")
    for slate, count in top_slates.items():
        print(f"      {count}x: {slate[:80]}...")

# Also check catalog size
import joblib, torch
embs = joblib.load('artifacts/movie_embeddings.pkl')
print(f"\nML-25M catalog size (movie_embeddings): {len(embs)}")
print(f"Coverage = unique_items / {len(embs)}")

# Compute coverage for each model
print("\n--- COVERAGE RECOMPUTATION ---")
for model_name in sorted(unique_models):
    subset = df[df['model'] == model_name]
    all_items = set()
    for slate_str in subset['slate']:
        items = str(slate_str).split('|')
        all_items.update(int(x) for x in items if x.strip())
    coverage = len(all_items) / len(embs)
    print(f"  {model_name}: {len(all_items)} unique items → coverage = {coverage:.4f}")
