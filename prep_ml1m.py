# prep_ml1m.py
import pandas as pd
from pathlib import Path

RAW_DIR = Path("data_ml1m/raw")
OUT_DIR = Path("data_ml1m/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ratings.dat: UserID::MovieID::Rating::Timestamp
ratings = pd.read_csv(
    RAW_DIR / "ratings.dat",
    sep="::",
    engine="python",
    encoding="latin-1",       # <-- add this
    names=["userId", "movieId", "rating", "timestamp"],
)

# movies.dat: MovieID::Title::Genres
movies = pd.read_csv(
    RAW_DIR / "movies.dat",
    sep="::",
    engine="python",
    encoding="latin-1",       # <-- and here
    names=["movieId", "title", "genres"],
)

ratings = ratings.sort_values(["userId", "timestamp"])

def split_user(df, min_train=5, min_test_pos=1, tail_k=5):
    if len(df) < min_train + min_test_pos:
        return None, None
    train = df.iloc[:-tail_k]
    test = df.iloc[-tail_k:]
    if (test["rating"] >= 4.0).sum() < min_test_pos:
        return None, None
    return train, test

train_parts, test_parts = [], []
for uid, g in ratings.groupby("userId"):
    tr, te = split_user(g)
    if tr is None:
        continue
    train_parts.append(tr)
    test_parts.append(te)

train_df = pd.concat(train_parts, ignore_index=True)
test_df = pd.concat(test_parts, ignore_index=True)

train_df.to_csv(OUT_DIR / "train_df.csv", index=False)
test_df.to_csv(OUT_DIR / "test_df.csv", index=False)
movies.to_csv(OUT_DIR / "movies.csv", index=False)

print(f"Saved ML-1M train/test to {OUT_DIR}")
