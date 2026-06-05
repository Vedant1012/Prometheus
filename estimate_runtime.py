# estimate_runtime.py
import sys, os
sys.path.insert(0, 'src')
from environments.slate_env import SlateRecSimEnvironment

print("Loading environment to count users...")
env = SlateRecSimEnvironment()
n = len(list(env.valid_user_ids))

print(f"\nTotal valid users: {n:,}")
print(f"Current eval was: 1,000 users")
print(f"Scale factor: {n/1000:.2f}x")

# We know from logs that 1,000 users across ~20 models takes ~15-20 mins
# Let's use a conservative estimate: 1.5 mins per model for 1,000 users.
mins_per_model_1k = 1.5
total_models = 22 # From peek_slates output

est_mins_per_model = (n / 1000) * mins_per_model_1k
total_hours = (est_mins_per_model * total_models) / 60

print(f"Estimated time per model (Full Pop): {est_mins_per_model:.1f} min")
print(f"Estimated total time for all {total_models} models: {total_hours:.1f} hours")
