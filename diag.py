import pandas as pd
from src.environments.slate_env import SlateRecSimEnvironment
import sys

print("Initializing environment...")
env = SlateRecSimEnvironment()

def parse_slate(slate_str):
    if pd.isna(slate_str): return []
    return [int(x) for x in str(slate_str).split("|") if x.strip()]

print("Loading slates...")
slates_df = pd.read_csv("artifacts/per_episode_slates_fullpop.csv")
print(f"Loaded {len(slates_df)} total slates.")

slates_df['slate_ids'] = slates_df['slate'].apply(parse_slate)

# Only consider ML-1M model slates to test ML-1M candidate generation
print("Filtering to ML-1M models only...")
ml1m_slates = slates_df[slates_df['model'].str.contains("ML-1M", na=False)]
print(f"Filtered down to {len(ml1m_slates)} ML-1M slates.")

hits_possible = 0
total = 0
for uid, positives in env.test_user_likes.items():
    user_slates = ml1m_slates[ml1m_slates['userId'] == uid]['slate_ids']
    if len(user_slates) == 0:
        continue # User was never generated a slate
    
    hit_flag = False
    for slate in user_slates:
        if any(p in slate for p in positives):
            hit_flag = True
            break
            
    if hit_flag:
        hits_possible += 1
    total += 1

if total == 0:
    print("No users matched in both test dict and slates.")
else:
    print(f"\nUsers where a test positive item appeared in ANY ML-1M slate:")
    print(f"{hits_possible} / {total} = {hits_possible/total:.2%}")
