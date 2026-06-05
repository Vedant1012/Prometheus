import pandas as pd
import joblib
from pathlib import Path
from sentence_transformers import SentenceTransformer

MOVIES_PATH = Path("data_ml1m/processed/movies.csv")
OUT_PATH = Path("artifacts/ml1m_movie_embeddings.pkl")

if __name__ == "__main__":
    movies = pd.read_csv(MOVIES_PATH)
    model = SentenceTransformer("all-MiniLM-L6-v2")  # same as 25M

    embeddings = {}
    for _, row in movies.iterrows():
        mid = int(row["movieId"])
        text = f"{row['title']} {row['genres']}"
        emb = model.encode(text, show_progress_bar=False)
        embeddings[mid] = emb

    joblib.dump(embeddings, OUT_PATH)
    print(f"Saved ML-1M embeddings to {OUT_PATH}")
