# extract_expert_slates_ml1m.py

import pandas as pd
from pathlib import Path

TRAIN_PATH = "data_ml1m/processed/train_df.csv"
OUT_PATH = "artifacts/expert_slates_ml1m.csv"
SLATE_SIZE = 10


def main():
    df = pd.read_csv(TRAIN_PATH)
    df = df.sort_values(["userId", "timestamp"])

    rows = []

    for uid, hist in df.groupby("userId"):
        movies = hist["movieId"].tolist()
        if len(movies) < SLATE_SIZE:
            continue

        # Sliding windows with stride SLATE_SIZE to keep count manageable
        for start in range(0, len(movies) - SLATE_SIZE + 1, SLATE_SIZE):
            slate = movies[start : start + SLATE_SIZE]
            rows.append(
                {
                    "userId": uid,
                    "slate": " ".join(str(m) for m in slate),
                }
            )

    out_dir = Path(OUT_PATH).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_PATH, index=False)
    print(f"Saved {len(rows)} expert slates to {OUT_PATH}")


if __name__ == "__main__":
    main()
