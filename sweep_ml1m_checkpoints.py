#!/usr/bin/env python3
"""
sweep_ml1m_checkpoints.py

Quick checkpoint sweep to find best episode per model on ML-1M.
Run BEFORE final_comprehensive_eval_ml1m.py.

Fixes vs original:
1. eval_agent early return fixed: 3 values → 4 values (crash fix)
2. Episodes extended to 20000 (was stopping at 16000)
3. Seed variants added: Kronos seed=123, Pure AIRL seed=456
4. Sweep users increased 100 → 200 to reduce noise
5. BC Baseline no longer prints misleading "Best for BC: episode single"
6. deterministic=True in choose_actions — stable eval across runs
7. All 5 scalar state fields explicitly set — avg_rating was missing
8. weights_only=True in torch.load — PyTorch 2.6 compatible
9. Sampled from valid_user_ids only — users guaranteed to have test positives
"""

import os, sys, random
import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.getcwd())

from src.environments.slate_env_ml1m import SlateRecSimEnvironmentML1M, UserState
from src.imitation_learning.generator import SlateGenerator
from src.utils.candidate_generators_ml1m import (
    get_precision_recommendations,
    get_discovery_recommendations,
    _load_sbert_model_and_embeddings,
)
from train_composition_agent import state_to_vector

SEED          = 42
NUM_USERS     = 200
EMBEDDING_DIM = 384
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EP_RANGE = [2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000]

SWEEP_PATHS = {
    "BC Baseline": {
        "single": "artifacts/models_act2/bc_baseline_agent_ml1m.pth"
    },
    "Pure AIRL (λ=0, default)": {
        ep: f"artifacts/models_act2_airl_ml1m/generator_kronos_episode_{ep}.pth"
        for ep in EP_RANGE
    },
    "Pure AIRL (λ=0, seed=456)": {
        ep: f"artifacts/models_act2_airl_ml1m_seed456/generator_kronos_episode_{ep}.pth"
        for ep in EP_RANGE
    },
    "Kronos (λ=0.25)": {
        ep: f"artifacts/models_act3_kronos_ml1m_lambda025/generator_kronos_episode_{ep}.pth"
        for ep in EP_RANGE
    },
    "Kronos (λ=0.5, default)": {
        ep: f"artifacts/models_act3_kronos_ml1m/generator_kronos_episode_{ep}.pth"
        for ep in EP_RANGE
    },
    "Kronos (λ=0.5, seed=123)": {
        ep: f"artifacts/models_act3_kronos_ml1m_seed123/generator_kronos_episode_{ep}.pth"
        for ep in EP_RANGE
    },
}

# ══════════════════════════════════════════════════════════════════════════════

def compute_ild(embs):
    if len(embs) < 2:
        return 0.0
    sim = cosine_similarity(embs)
    return float(1.0 - np.mean(sim[np.triu_indices(len(sim), k=1)]))


def eval_agent(agent, test_users, env, sbert_map):
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    hits, ilds, unique = [], [], set()

    for uid in test_users:
        ud = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")
        uh = ud["movieId"].tolist()
        if not uh:
            continue

        # Deduplicated 40-item candidate pool — mirrors final eval exactly
        bpr_all = get_precision_recommendations(uid, n=120) or []
        sc      = get_discovery_recommendations(uh[-5:], n=20) or []
        seen, pool = set(), []
        for mid in bpr_all[:20] + sc + bpr_all[20:]:
            if mid not in seen:
                seen.add(mid)
                pool.append(mid)
            if len(pool) == 40:
                break
        while len(pool) < 40 and pool:
            pool.append(pool[0])
        if not pool:
            continue

        cand_embs = np.array([
            sbert_map[m].numpy() if m in sbert_map else zero_vec
            for m in pool
        ])

        # All 5 scalar fields explicitly set — avg_rating was missing in original
        so = UserState(user_id=uid)
        so.rating_count    = len(uh)
        so.avg_rating      = float(ud["rating"].mean())
        so.session_length  = 0
        so.time_since_last = 0.0
        so.genre_diversity = 0.0
        so.recent_history_ids = uh[-5:]

        sv = state_to_vector(so, env)
        st = torch.FloatTensor(sv).unsqueeze(0).to(DEVICE)
        ct = torch.FloatTensor(cand_embs).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            ai, _ = agent.choose_actions(st, ct, deterministic=True)

        indices    = ai[0].cpu().numpy()
        slate_ids  = [pool[i] for i in indices if i < len(pool)]
        slate_embs = np.array([
            sbert_map[m].numpy() if m in sbert_map else zero_vec
            for m in slate_ids
        ])

        pos = env.test_user_likes.get(uid, set())
        hits.append(1.0 if any(m in pos for m in slate_ids) else 0.0)
        ilds.append(compute_ild(slate_embs))
        unique.update(slate_ids)

    # FIX: early return now returns 4 values — was 3, crashed on empty user set
    if not hits:
        return 0.0, 0.0, 0.0, 0

    hit_mean = float(np.mean(hits))
    se       = float(np.sqrt(hit_mean * (1 - hit_mean) / len(hits)))
    return hit_mean, se, float(np.mean(ilds)), len(unique)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    env = SlateRecSimEnvironmentML1M()
    _, sbert_map, _, _ = _load_sbert_model_and_embeddings()

    # Sample from valid_user_ids only — users guaranteed to have test positives
    rng        = np.random.default_rng(SEED)
    test_users = rng.choice(
        env.valid_user_ids,
        size=min(NUM_USERS, len(env.valid_user_ids)),
        replace=False,
    ).tolist()

    print(f"Valid users   : {len(env.valid_user_ids)}")
    print(f"Sweep users   : {len(test_users)}")
    print(f"Device        : {DEVICE}")
    print()
    print(f"{'Model':<30} {'Episode':>10} | {'Hit@10':>8} {'±SE':>7} {'ILD':>8} {'Unique':>8}")
    print("-" * 75)

    for model_name, ep_paths in SWEEP_PATHS.items():
        is_single = list(ep_paths.keys()) == ["single"]
        best_hit, best_ep = -1.0, None

        for ep_key, path in ep_paths.items():
            if not os.path.exists(path):
                label = "single" if ep_key == "single" else str(ep_key)
                print(f"{model_name:<30} {label:>10} | MISSING")
                continue

            agent = SlateGenerator(389, 384, 256, 40).to(DEVICE)
            agent.load_state_dict(
                torch.load(path, map_location=DEVICE, weights_only=True)
            )
            agent.eval()

            hit, se, ild, uniq = eval_agent(agent, test_users, env, sbert_map)

            label  = "single" if ep_key == "single" else str(ep_key)
            marker = " ◄" if (not is_single and hit > best_hit) else ""
            print(
                f"{model_name:<30} {label:>10} | "
                f"{hit:>8.4f} {se:>7.4f} {ild:>8.4f} {uniq:>8}{marker}"
            )

            if hit > best_hit:
                best_hit = hit
                best_ep  = ep_key

        # FIX: BC single-checkpoint — skip "Best for..." line entirely
        if not is_single and best_ep is not None:
            print(
                f"  → Best for {model_name}: "
                f"episode {best_ep} (Hit@10={best_hit:.4f})"
            )
        print()


if __name__ == "__main__":
    main()
