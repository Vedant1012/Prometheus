# patch_fullpop.py
# Creates evaluate_fullpop.py by patching evaluate_kronos_all.py
# Changes ONLY the user sampling loop — nothing else

import re
import os

src_path = "src/evaluation/evaluate_kronos_all.py"
dst_path = "evaluate_fullpop.py"

if not os.path.exists(src_path):
    # Try alternate path if not in current dir
    src_path = "project_prometheus/src/evaluation/evaluate_kronos_all.py"

with open(src_path, 'r') as f:
    source = f.read()

# ── Patch 1: Remove rng initialization ───────────────────────────────────────
# Original: rng = np.random.default_rng(seed=42)
source = source.replace(
    "rng = np.random.default_rng(seed=42)  # fixed seed — reproducible across runs",
    "# [FULLPOP PATCH] rng removed — iterating all valid users sequentially"
)
source = source.replace(
    "rng = np.random.default_rng(seed=42)",
    "# [FULLPOP PATCH] rng removed — iterating all valid users sequentially"
)

# ── Patch 2: Replace loop header ─────────────────────────────────────────────
# This regex targets the tqdm(range(args.episodes) loop
source = re.sub(
    r'for _ in tqdm\(range\(args\.episodes\),(.*?)\):',
    r'for uid in tqdm(list(env.valid_user_ids),\1):',
    source,
    flags=re.DOTALL
)

# ── Patch 3: Remove the uid sampling line ────────────────────────────────────
source = source.replace(
    "uid = int(rng.choice(env.valid_user_ids))",
    "uid = int(uid)  # [FULLPOP PATCH] uid from sequential iteration"
)

# ── Patch 4: Update output filenames ─────────────────────────────────────────
source = source.replace(
    '"artifacts/per_episode_slates_all.csv"',
    '"artifacts/per_episode_slates_fullpop.csv"'
)
# Update the default output path in argparse
source = source.replace(
    'default="artifacts/eval_kronos_all.csv"',
    'default="artifacts/eval_fullpop.csv"'
)

with open(dst_path, 'w') as f:
    f.write(source)

print(f"✅ Patched file written to: {dst_path}")
print(f"\nVerify the 3 key changes:")
print("─"*50)

# Show the patched lines in context
lines = source.split('\n')
for i, line in enumerate(lines):
    if any(marker in line for marker in ['FULLPOP PATCH', 'valid_user_ids']):
        start = max(0, i-1)
        end   = min(len(lines), i+3)
        for j in range(start, end):
            marker = " ◄" if j == i else ""
            print(f"  {j+1:4d}: {lines[j]}{marker}")
        print()
