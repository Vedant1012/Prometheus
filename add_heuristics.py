with open("src/evaluation/evaluate_kronos_all.py", "r") as f:
    c = f.read()

heuristic_fn = '''
# ══════════════════════════════════════════════════════════════════════════════
# EVALUATE HEURISTIC BASELINES (MMR, DPP)
# ══════════════════════════════════════════════════════════════════════════════
def evaluate_heuristic(label, heuristic_type, env, movie_embeddings,
                       bpr_fn, sbert_fn, user_to_pos, UserStateCls,
                       lam=0.5, theta=0.5):
    print(f"\\n  Evaluating: {label}")
    ndcgs, ilds, hits, all_recs = [], [], [], set()
    rng = np.random.default_rng(seed=42)
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)

    for _ in tqdm(range(args.episodes), desc=f"    {label}", leave=False):
        uid = int(rng.choice(env.valid_user_ids))
        user_data = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")
        user_hist = user_data["movieId"].tolist()
        if not user_hist:
            continue
        pool_ids, _ = build_pool(uid, user_hist, movie_embeddings, bpr_fn, sbert_fn)

        def get_emb(mid):
            v = movie_embeddings.get(mid, zero_vec)
            return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)

        embs = np.stack([get_emb(mid) for mid in pool_ids])
        norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
        embs_norm = embs / norms
        rel_scores = np.array([1.0 / (i + 1) for i in range(len(pool_ids))], dtype=np.float32)

        if heuristic_type == "mmr":
            selected, remaining = [], list(range(len(pool_ids)))
            for _ in range(SLATE_SIZE):
                if not remaining: break
                if not selected:
                    best = max(remaining, key=lambda i: rel_scores[i])
                else:
                    sel_embs = embs_norm[selected]
                    scores = [(1 - lam) * rel_scores[i] - lam * float(np.max(embs_norm[i] @ sel_embs.T))
                              for i in remaining]
                    best = remaining[int(np.argmax(scores))]
                selected.append(best); remaining.remove(best)
            slate = [pool_ids[i] for i in selected]

        elif heuristic_type == "dpp":
            sim_matrix = embs_norm @ embs_norm.T
            np.fill_diagonal(sim_matrix, 1.0)
            q = rel_scores
            L = np.outer(q, q) * (theta * sim_matrix + (1 - theta) * np.eye(len(pool_ids)))
            selected, remaining = [], list(range(len(pool_ids)))
            for _ in range(SLATE_SIZE):
                if not remaining: break
                if not selected:
                    best = max(remaining, key=lambda i: L[i, i])
                else:
                    L_sel = L[np.ix_(selected, selected)]
                    try: L_inv = np.linalg.inv(L_sel + 1e-6 * np.eye(len(selected)))
                    except: L_inv = np.linalg.pinv(L_sel)
                    gains = []
                    for i in remaining:
                        l_i = L[np.ix_([i], selected)][0]
                        gains.append(max(L[i,i] - l_i @ L_inv @ l_i, 0.0))
                    best = remaining[int(np.argmax(gains))]
                selected.append(best); remaining.remove(best)
            slate = [pool_ids[i] for i in selected]

        positives = user_to_pos.get(uid, set())
        ndcgs.append(ndcg_at_k(slate, positives))
        ilds.append(ild(slate, movie_embeddings))
        hits.append(1.0 if any(m in positives for m in slate) else 0.0)
        all_recs.update(slate)

    catalog_size = len(movie_embeddings)
    coverage = len(all_recs) / catalog_size if catalog_size > 0 else 0.0
    return {"model": label, "ndcg@10": float(np.mean(ndcgs)), "ndcg_se": float(stats.sem(ndcgs)),
            "ild": float(np.mean(ilds)), "ild_se": float(stats.sem(ilds)),
            "hit_rate": float(np.mean(hits)), "hit_se": float(stats.sem(hits)), "coverage": coverage}

'''

heuristics_loop = '''
    # ── HEURISTIC BASELINES ───────────────────────────────────────────────
    HEURISTICS = [
        ("MMR (λ=0.5) — ML-1M",  "mmr", env_1m,  movie_emb_1m,  bpr_1m,  sbert_1m,  pos_1m,  UserState1M),
        ("MMR (λ=0.5) — ML-25M", "mmr", env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M),
        ("DPP (θ=0.5) — ML-1M",  "dpp", env_1m,  movie_emb_1m,  bpr_1m,  sbert_1m,  pos_1m,  UserState1M),
        ("DPP (θ=0.5) — ML-25M", "dpp", env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M),
    ]
    for label, htype, env, emb, bpr_fn, sbert_fn, pos, USC in HEURISTICS:
        r = evaluate_heuristic(label, htype, env, emb, bpr_fn, sbert_fn, pos, USC)
        results.append(r)
'''

# Insert heuristic function before MAIN
c = c.replace(
    "# ══════════════════════════════════════════════════════════════════════════════\n# MAIN",
    heuristic_fn + "# ══════════════════════════════════════════════════════════════════════════════\n# MAIN"
)

# Insert heuristics loop before results table
c = c.replace(
    "    # ── RESULTS TABLE",
    heuristics_loop + "    # ── RESULTS TABLE"
)

with open("src/evaluation/evaluate_kronos_all.py", "w") as f:
    f.write(c)
print("✅ Heuristics patch applied")
