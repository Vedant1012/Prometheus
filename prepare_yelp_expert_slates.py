#!/usr/bin/env python3
"""
prepare_yelp_expert_slates.py — Identify expert users for AIRL demonstrations.
"""
import pandas as pd
import os

TRAIN_PATH  = 'data/processed/yelp_train_df.csv'
TEST_PATH   = 'data/processed/yelp_test_df.csv'
OUTPUT_PATH = 'artifacts/yelp_expert_slates.csv'

MIN_INTERACTIONS          = 20
MIN_POSITIVE_INTERACTIONS = 5
RATING_THRESHOLD          = 4.0

print("Loading Yelp train/test data...")
train_df = pd.read_csv(TRAIN_PATH)
test_df  = pd.read_csv(TEST_PATH)

train_users = set(train_df['userId'].unique())
test_users  = set(test_df[test_df['rating'] >= RATING_THRESHOLD]['userId'].unique())
valid_users = train_users & test_users

interaction_counts = (
    train_df[train_df['userId'].isin(valid_users)]
    .groupby('userId').size()
)
users_enough_total = set(
    interaction_counts[interaction_counts >= MIN_INTERACTIONS].index
)

positive_counts = (
    train_df[
        (train_df['userId'].isin(users_enough_total)) &
        (train_df['rating'] >= RATING_THRESHOLD)
    ].groupby('userId').size()
)
users_enough_positive = set(
    positive_counts[positive_counts >= MIN_POSITIVE_INTERACTIONS].index
)

expert_user_ids = sorted(users_enough_positive)
out_df = pd.DataFrame({'userId': expert_user_ids})

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
out_df.to_csv(OUTPUT_PATH, index=False)

print(f"Saved {len(expert_user_ids):,} expert users to {OUTPUT_PATH}")
