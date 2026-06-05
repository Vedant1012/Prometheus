"""Full Pareto verification — compute ILD from slates directly for all models."""
import pandas as pd
import numpy as np
import joblib

slates = pd.read_csv("artifacts/per_episode_slates_all.csv")
scores = pd.read_csv("artifacts/per_episode_scores.csv")

movie_emb = joblib.load("artifacts/movie_embeddings.pkl")
total_items = len(movie_emb)

EMBEDDING_DIM = 384
zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)

def get_emb(mid):
    v = movie_emb.get(int(mid), zero_vec)
    if hasattr(v, 'numpy'):
        return v.numpy().astype(np.float32)
    return np.array(v, dtype=np.float32)

def compute_ild(items):
    """Compute ILD from item IDs."""
    embs = np.array([get_emb(m) for m in items])
    n = len(embs)
    if n < 2:
        return 0.0
    # Normalize
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    norms[norms == 0] = 1
    embs = embs / norms
    # Pairwise cosine similarity
    sim = embs @ embs.T
    # ILD = average pairwise distance
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    return float(1.0 - sim[mask].mean())

# Get ML-25M models from slates
models_25m = [m for m in slates["model"].unique() if "ML-25M" in m]
models_25m = sorted(models_25m)

print(f"{'Model':<28s}  {'NDCG':>8s}  {'ILD':>8s}  {'Coverage':>10s}")
print("=" * 60)

results = {}
for model in models_25m:
    sl = slates[slates["model"] == model]
    short = model.replace(" — ML-25M", "")
    
    # Coverage from slates
    all_items = set()
    for s in sl["slate"]:
        all_items.update(int(x) for x in str(s).split("|"))
    cov = len(all_items) / total_items
    
    # ILD from slates (sample 200 for speed)
    slate_lists = [list(map(int, str(s).split("|"))) for s in sl["slate"]]
    sample = slate_lists[:200]
    ilds = [compute_ild(s) for s in sample]
    ild = np.mean(ilds)
    
    # NDCG from scores if available
    score_name = short
    sc = scores[(scores["model"] == score_name) & (scores["dataset"] == "ML-25M")]
    ndcg = sc["ndcg"].mean() if len(sc) > 0 else np.nan
    
    results[short] = (ild, cov, ndcg)
    print(f"  {short:<26s}  {ndcg:8.4f}  {ild:8.4f}  {cov:10.4f}")

print("\n\n=== DOMINATION CHECK: Naive RL vs DPP ===")
nr = results["Naive RL"]
dpp = results["DPP (θ=0.5)"]
print(f"  Naive RL:  ILD={nr[0]:.4f}, Coverage={nr[1]:.4f}")
print(f"  DPP:       ILD={dpp[0]:.4f}, Coverage={dpp[1]:.4f}")
print(f"  Naive RL ILD > DPP ILD?  {nr[0] > dpp[0]}  (Δ={nr[0] - dpp[0]:+.4f})")
print(f"  Naive RL Cov > DPP Cov?  {nr[1] > dpp[1]}  (ratio={nr[1]/dpp[1]:.1f}×)")
if nr[0] > dpp[0] and nr[1] > dpp[1]:
    print("  ✅ Naive RL DOMINATES DPP")
else:
    print("  ❌ Naive RL does NOT dominate DPP")

# Full domination check for DPP
print(f"\nWhat dominates DPP (needs ILD > {dpp[0]:.4f} AND Coverage > {dpp[1]:.4f})?")
for name, (ild, cov, ndcg) in results.items():
    if "DPP" in name:
        continue
    if ild > dpp[0] and cov > dpp[1]:
        print(f"  ✅ {name} dominates DPP")

# Full Pareto frontier
print("\n\n=== PARETO FRONTIER ===")
frontier = []
for name, (ild, cov, ndcg) in results.items():
    dominated = False
    dominator = None
    for other_name, (o_ild, o_cov, _) in results.items():
        if other_name != name:
            if o_ild >= ild and o_cov >= cov and (o_ild > ild or o_cov > cov):
                dominated = True
                dominator = other_name
                break
    status = f"OFF (dominated by {dominator})" if dominated else "ON FRONTIER"
    frontier.append((name, ild, cov, ndcg, status))
    
frontier.sort(key=lambda x: x[1])
for name, ild, cov, ndcg, status in frontier:
    marker = "🟢" if "ON" in status else "⚪"
    print(f"  {marker} {name:<26s}  ILD={ild:.4f}  Cov={cov:.4f}  NDCG={ndcg:.4f}  {status}")
