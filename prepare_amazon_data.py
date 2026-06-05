import pandas as pd
import os

RAW_CSV = 'data/raw/CDs_and_Vinyl.csv'
TRAIN_OUT = 'data/processed/amazon_train_df.csv'
TEST_OUT = 'data/processed/amazon_test_df.csv'

def main():
    print("--- Starting Amazon Data Prep ---")

    if not os.path.exists(RAW_CSV):
        print(f"ERROR: Could not find {RAW_CSV}.")
        return

    print("Loading raw CSV...")
    df = pd.read_csv(RAW_CSV, names=['itemId', 'userId', 'rating', 'timestamp'])
    print(f"Initial raw interactions: {len(df)}")

    # NOTE: We do NOT filter by rating here. All ratings (1-5) are kept in
    # training so that BPR/AIRL can learn from negative signals. The test
    # positive set is filtered to rating >= 4.0 in slate_env_amazon.py.
    # This matches the MovieLens pipeline exactly.

    # Step 1: N_min = 20
    counts = df.groupby('userId').size()
    valid_users = counts[counts >= 20].index
    df = df[df['userId'].isin(valid_users)].copy()
    print(f"After N_min=20 filter: {len(df)}")

    # Step 3: Global chronological 80/20 split
    df.sort_values('timestamp', inplace=True)
    split_idx = int(len(df) * 0.80)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    # Step 4: Remove zero-test-period users
    test_users = test_df['userId'].unique()
    train_df = train_df[train_df['userId'].isin(test_users)].copy()
    test_df = test_df[test_df['userId'].isin(test_users)].copy()
    eval_users = test_df['userId'].nunique()

    print(f"\n--- Split Results ---")
    print(f"Training interactions: {len(train_df)}")
    print(f"Testing interactions:  {len(test_df)}")
    print(f"-> FINAL EVALUATION COHORT: {eval_users} users <-")

    if eval_users < 3000:
        print("⚠️  WARNING: Under 3,000 users. Dataset too sparse — abort.")
    elif eval_users < 5000:
        print("⚠️  MARGINAL: Proceed with caution.")
    else:
        print("✅  GOOD: Viable. Proceed to SBERT embeddings.")

    os.makedirs(os.path.dirname(TRAIN_OUT), exist_ok=True)
    train_df.to_csv(TRAIN_OUT, index=False)
    test_df.to_csv(TEST_OUT, index=False)
    print("✅ Saved.")

if __name__ == "__main__":
    main()