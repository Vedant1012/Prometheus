import pandas as pd
slates = pd.read_csv("artifacts/per_episode_slates_all.csv")
models = ["Pure AIRL — ML-25M", "Kronos λ=0.10 — ML-25M", "Kronos λ=0.25 — ML-25M", "Kronos Full — ML-25M", "Kronos λ=0.75 — ML-25M"]
lambdas = [0.00, 0.10, 0.25, 0.50, 0.75]
total_items = 26744
for lam, model in zip(lambdas, models):
    df = slates[slates["model"] == model]
    all_items = set()
    for s in df["slate"]:
        all_items.update(int(x) for x in str(s).split("|"))
    cov = len(all_items) / total_items
    print(f"  lambda={lam:.2f}: {len(all_items):>5} unique items, coverage={cov:.4f} ({model})")
