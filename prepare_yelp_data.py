#!/usr/bin/env python3
"""
prepare_yelp_data.py — Prepare Yelp dataset for Kronos.

Input:  data/raw/yelp_academic_dataset_review.json
        data/raw/yelp_academic_dataset_business.json
Output: data/processed/yelp_train_df.csv
        data/processed/yelp_test_df.csv

Pipeline:
  1. Parse review JSON → DataFrame (user_id, business_id, stars, date)
  2. Normalize columns to (userId, itemId, rating, timestamp)
  3. N_min = 20 filter (keep all ratings, same as MovieLens)
  4. Global chronological 80/20 split
  5. Remove cold-start users (must appear in both train and test)
"""

import pandas as pd
import numpy as np
import json
import os
from datetime import datetime
from tqdm import tqdm

REVIEW_JSON = 'data/raw/yelp_academic_dataset_review.json'
BUSINESS_JSON = 'data/raw/yelp_academic_dataset_business.json'
TRAIN_OUT = 'data/processed/yelp_train_df.csv'
TEST_OUT = 'data/processed/yelp_test_df.csv'

def main():
    print("--- Starting Yelp Data Prep ---")

    if not os.path.exists(REVIEW_JSON):
        print(f"ERROR: Could not find {REVIEW_JSON}")
        return

    # ── Step 1: Parse reviews ─────────────────────────────────────────────
    print("Parsing review JSON (this may take a minute)...")
    reviews = []
    with open(REVIEW_JSON, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Reading reviews"):
            r = json.loads(line)
            reviews.append({
                'userId': r['user_id'],
                'itemId': r['business_id'],
                'rating': float(r['stars']),
                'date':   r['date'],
            })

    df = pd.DataFrame(reviews)
    print(f"Initial raw interactions: {len(df):,}")

    # ── Step 2: Convert date to unix timestamp for sorting ────────────────
    print("Converting dates to timestamps...")
    df['timestamp'] = pd.to_datetime(df['date']).astype(np.int64) // 10**9
    df.drop(columns=['date'], inplace=True)

    # ── Step 3: N_min = 20 filter (keep ALL ratings, same as MovieLens) ──
    # NOTE: We do NOT filter by rating here. All ratings (1-5) are kept in
    # training so that BPR/AIRL can learn from negative signals.
    counts = df.groupby('userId').size()
    valid_users = counts[counts >= 20].index
    df = df[df['userId'].isin(valid_users)].copy()
    print(f"After N_min=20 user filter: {len(df):,}")

    # Also filter items that appear too rarely (N_min_item = 5)
    item_counts = df.groupby('itemId').size()
    valid_items = item_counts[item_counts >= 5].index
    df = df[df['itemId'].isin(valid_items)].copy()
    print(f"After N_min_item=5 filter: {len(df):,}")

    # ── Step 4: Global chronological 80/20 split ─────────────────────────
    df.sort_values('timestamp', inplace=True)
    split_idx = int(len(df) * 0.80)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    # ── Step 5: Remove cold-start users ──────────────────────────────────
    test_users = test_df['userId'].unique()
    train_users = train_df['userId'].unique()
    common_users = set(test_users) & set(train_users)
    train_df = train_df[train_df['userId'].isin(common_users)].copy()
    test_df = test_df[test_df['userId'].isin(common_users)].copy()

    # Also ensure test has liked items (rating >= 4.0) for evaluation
    test_liked_users = set(
        test_df[test_df['rating'] >= 4.0]['userId'].unique()
    )
    final_users = common_users & test_liked_users
    train_df = train_df[train_df['userId'].isin(final_users)].copy()
    test_df = test_df[test_df['userId'].isin(final_users)].copy()

    eval_users = test_df['userId'].nunique()
    n_items = pd.concat([train_df, test_df])['itemId'].nunique()

    print(f"\n--- Split Results ---")
    print(f"Training interactions: {len(train_df):,}")
    print(f"Testing interactions:  {len(test_df):,}")
    print(f"Unique items:          {n_items:,}")
    print(f"-> FINAL EVALUATION COHORT: {eval_users:,} users <-")

    if eval_users < 3000:
        print("⚠️  WARNING: Under 3,000 users. Dataset too sparse.")
    elif eval_users < 5000:
        print("⚠️  MARGINAL: Proceed with caution.")
    else:
        print("✅  GOOD: Viable. Proceed to SBERT embeddings.")

    # Quick density check
    avg_per_user = len(train_df) / eval_users
    print(f"Avg train interactions/user: {avg_per_user:.1f}")

    os.makedirs(os.path.dirname(TRAIN_OUT), exist_ok=True)
    train_df.to_csv(TRAIN_OUT, index=False)
    test_df.to_csv(TEST_OUT, index=False)
    print("✅ Saved.")

if __name__ == "__main__":
    main()
