with open("src/evaluation/evaluate_kronos_all.py", "r") as f:
    c = f.read()

# 1. Add remap function + BCModel after SlateQNetwork class
old_marker = "# ══════════════════════════════════════════════════════════════════════════════\n# METRICS"
new_block = '''# ── LSTM KEY REMAPPER (BC and Pure AIRL use old-style key names) ─────────────
def remap_lstm_keys(sd):
    remap = {
        "lstm.weight_ih": "lstm.weight_ih_l0",
        "lstm.weight_hh": "lstm.weight_hh_l0",
        "lstm.bias_ih":   "lstm.bias_ih_l0",
        "lstm.bias_hh":   "lstm.bias_hh_l0",
    }
    return {remap.get(k, k): v for k, v in sd.items()}

# ── BC / PURE AIRL MODEL (LSTM architecture) ──────────────────────────────────
class BCModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm         = nn.LSTM(INPUT_DIM, HIDDEN_DIM, batch_first=True)
        self.output_layer = nn.Linear(HIDDEN_DIM, NUM_CANDIDATES)
    def forward(self, state, candidates):
        B, N, _ = candidates.shape
        state_exp = state.unsqueeze(1).expand(-1, N, -1)
        x = torch.cat([state_exp, candidates], dim=-1)
        out, _ = self.lstm(x)
        return self.output_layer(out[:, -1, :])

# ══════════════════════════════════════════════════════════════════════════════
# METRICS'''
c = c.replace(old_marker, new_block)

# 2. Fix model loading to handle bc type + remap
old_load = '''    if model_type == "kronos":
        model = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
    else:
        model = SlateQNetwork().to(DEVICE)

    # weights_only=True: verified correct for this PyTorch version
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))'''
new_load = '''    if model_type == "kronos":
        model = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
    elif model_type == "bc":
        model = BCModel().to(DEVICE)
    else:
        model = SlateQNetwork().to(DEVICE)

    sd = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    if model_type == "bc":
        sd = remap_lstm_keys(sd)
    model.load_state_dict(sd)'''
c = c.replace(old_load, new_load)

# 3. Fix inference to handle bc type
old_infer = '''        with torch.no_grad():
            if model_type == "kronos":
                # choose_actions signature verified:
                #   def choose_actions(self, user_state_vec, candidate_embeddings,
                #                      slate_size=10, deterministic=False)
                action_indices, _ = model.choose_actions(state_t, cand_t, deterministic=True)
                slate = [pool_ids[i] for i in action_indices[0].tolist()]
            else:
                q_vals  = model(state_t, cand_t)[0]
                top_idx = q_vals.topk(SLATE_SIZE).indices.cpu().tolist()
                slate   = [pool_ids[i] for i in top_idx if i < len(pool_ids)]'''
new_infer = '''        with torch.no_grad():
            if model_type == "kronos":
                action_indices, _ = model.choose_actions(state_t, cand_t, deterministic=True)
                slate = [pool_ids[i] for i in action_indices[0].tolist()]
            elif model_type == "bc":
                scores  = model(state_t, cand_t)[0]
                top_idx = scores.topk(SLATE_SIZE).indices.cpu().tolist()
                slate   = [pool_ids[i] for i in top_idx if i < len(pool_ids)]
            else:
                q_vals  = model(state_t, cand_t)[0]
                top_idx = q_vals.topk(SLATE_SIZE).indices.cpu().tolist()
                slate   = [pool_ids[i] for i in top_idx if i < len(pool_ids)]'''
c = c.replace(old_infer, new_infer)

# 4. Add new models to MODELS registry before closing bracket
old_models_end = '''        # DQN ML-25M: ep9000 — max checkpoint in artifacts/models_dqn_ml25m/ (confirmed by `ls | tail -3`)
        ("DQN — ML-25M",
         "dqn",
         "artifacts/models_dqn_ml25m/dqn_episode10000.pth",
         env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M),
    ]'''
new_models_end = '''        # DQN ML-25M: ep9000 — max checkpoint in artifacts/models_dqn_ml25m/ (confirmed by `ls | tail -3`)
        ("DQN — ML-25M",
         "dqn",
         "artifacts/models_dqn_ml25m/dqn_episode10000.pth",
         env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M),

        # BC Baseline — LSTM pretrained model
        ("BC Baseline — ML-1M",
         "bc",
         "artifacts/models_act2/bc_baseline_agent_ml1m.pth",
         env_1m,  movie_emb_1m,  bpr_1m,  sbert_1m,  pos_1m,  UserState1M),

        ("BC Baseline — ML-25M",
         "bc",
         "artifacts/models_act2/bc_baseline_agent_25m.pth",
         env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M),

        # Pure AIRL (λ=0) — sweep-verified optimal checkpoints
        ("Pure AIRL — ML-1M",
         "bc",
         "artifacts/models_act2_airl_ml1m/generator_kronos_episode_13000.pth",
         env_1m,  movie_emb_1m,  bpr_1m,  sbert_1m,  pos_1m,  UserState1M),

        ("Pure AIRL — ML-25M",
         "bc",
         "artifacts/models_act2_airl/generator_airl_episode_3000.pth",
         env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M),

        # Naive RL — reward shaping, final checkpoint
        ("Naive RL — ML-1M",
         "bc",
         "artifacts/models_naive_shaping_ml1m/generator_naive_shaping_episode_20000.pth",
         env_1m,  movie_emb_1m,  bpr_1m,  sbert_1m,  pos_1m,  UserState1M),

        ("Naive RL — ML-25M",
         "bc",
         "artifacts/models_naive_shaping/generator_naive_shaping_episode_20000.pth",
         env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M),
    ]'''
c = c.replace(old_models_end, new_models_end)

with open("src/evaluation/evaluate_kronos_all.py", "w") as f:
    f.write(c)
print("✅ Patch applied successfully")

# Verify
import subprocess
result = subprocess.run(["grep", "-n", "BCModel\|remap_lstm\|BC Baseline\|Pure AIRL\|Naive RL",
                        "src/evaluation/evaluate_kronos_all.py"], capture_output=True, text=True)
print(result.stdout)
