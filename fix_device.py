import os

files = [
    "src/imitation_learning/pretrain_generator.py",
    "train_kronos.py",
    "probe_reward_function.py",
    "train_gail.py",
    "train_airl.py"
]

# The correct line for Windows/WSL + Mac compatibility
new_line = '    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")\n'

print("Patching files for RTX 5060 (CUDA)...")
for fpath in files:
    if os.path.exists(fpath):
        with open(fpath, "r") as f:
            lines = f.readlines()
        
        with open(fpath, "w") as f:
            for line in lines:
                # Replace the old Mac-only check (handling indentation)
                if "device = torch.device" in line and '"mps"' in line and '"cuda"' not in line:
                    # Preserve indentation if possible, else default to 4 spaces
                    indent = line[:line.find("device")]
                    if len(indent) == 0: indent = "    " 
                    f.write(indent + new_line.strip() + "\n")
                else:
                    f.write(line)
        print(f"✅ Updated {fpath}")
    else:
        print(f"❌ Could not find {fpath}")
