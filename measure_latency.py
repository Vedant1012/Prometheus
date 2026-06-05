#!/usr/bin/env python3
import time
import torch
import numpy as np
import sys
import os

sys.path.insert(0, os.getcwd())
from src.baselines.sasrec import SASRec
from src.imitation_learning.generator import SlateGenerator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dummy inputs
batch_size = 1
seq_len = 50
num_candidates = 40
hidden_dim = 128
state_size = 160
embedding_dim = 384

sasrec = SASRec(num_items=1000, max_seq_len=seq_len, hidden_dim=hidden_dim).to(device)
kronos = SlateGenerator(state_size=state_size, embedding_dim=embedding_dim, hidden_dim=256, num_candidates=num_candidates).to(device)

# warmup
sasrec.eval()
kronos.eval()
sasrec_in = torch.zeros(batch_size, seq_len, dtype=torch.long).to(device)
sasrec_cand = torch.zeros(batch_size, num_candidates, dtype=torch.long).to(device)
kronos_state = torch.zeros(batch_size, state_size).to(device)
kronos_cand = torch.zeros(batch_size, num_candidates, embedding_dim).to(device)

with torch.no_grad():
    for _ in range(10):
        sasrec.predict(sasrec_in, sasrec_cand)
        kronos.choose_actions(kronos_state, kronos_cand, deterministic=True)

N_TESTS = 1000

torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():
    for _ in range(N_TESTS):
        sasrec.predict(sasrec_in, sasrec_cand)
torch.cuda.synchronize()
t_sasrec = (time.time() - t0) / N_TESTS * 1000

torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():
    for _ in range(N_TESTS):
        kronos.choose_actions(kronos_state, kronos_cand, deterministic=True)
torch.cuda.synchronize()
t_kronos = (time.time() - t0) / N_TESTS * 1000

print("=== INFERENCE LATENCY (ms per batch) ===")
print(f"SASRec: {t_sasrec:.3f} ms")
print(f"Kronos: {t_kronos:.3f} ms")
