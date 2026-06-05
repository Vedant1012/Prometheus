import pandas as pd
slates = pd.read_csv("artifacts/per_episode_slates_all.csv")

# ML-25M
print("=== ML-25M coverage ===")
models_25m = ["Pure AIRL — ML-25M", "Kronos λ=0.10 — ML-25M", "Kronos λ=0.25 — ML-25M", "Kronos Full — ML-25M", "Kronos λ=0.75 — ML-25M"]
lambdas = [0.00, 0.10, 0.25, 0.50, 0.75]
total_25m = 26744
for lam, model in zip(lambdas, models_25m):
    df = slates[slates["model"] == model]
    items = set()
    for s in df["slate"]:
        items.update(int(x) for x in str(s).split("|"))
    print(f"  λ={lam}: {len(items)/total_25m:.4f} ({len(items)} items)")

# ML-1M
print("\n=== ML-1M coverage ===")
models_1m = ["Pure AIRL — ML-1M", "Kronos λ=0.10 — ML-1M", "Kronos λ=0.25 — ML-1M", "Kronos Full — ML-1M", "Kronos λ=0.75 — ML-1M"]
import joblib
emb_1m = joblib.load("artifacts/ml1m_movie_embeddings.pkl")
total_1m = len(emb_1m)
print(f"  Total ML-1M catalog: {total_1m}")
for lam, model in zip(lambdas, models_1m):
    df = slates[slates["model"] == model]
    items = set()
    for s in df["slate"]:
        items.update(int(x) for x in str(s).split("|"))
    print(f"  λ={lam}: {len(items)/total_1m:.4f} ({len(items)} items)")
