# Read the file
with open("run_airl_sweep.py", "r") as f:
    content = f.read()

old = '''def load_model(ckpt_path):
    arch = detect_arch(ckpt_path)
    if arch == "lstm":
        model = LSTMGenerator().to(DEVICE)
    else:
        model = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    model.eval()
    return model, arch'''

new = '''def remap_lstm_keys(state_dict):
    """Remaps old-style LSTM keys (no _l0 suffix) to PyTorch nn.LSTM format."""
    remap = {
        "lstm.weight_ih": "lstm.weight_ih_l0",
        "lstm.weight_hh": "lstm.weight_hh_l0",
        "lstm.bias_ih":   "lstm.bias_ih_l0",
        "lstm.bias_hh":   "lstm.bias_hh_l0",
    }
    return {remap.get(k, k): v for k, v in state_dict.items()}

def load_model(ckpt_path):
    arch = detect_arch(ckpt_path)
    if arch == "lstm":
        model = LSTMGenerator().to(DEVICE)
        sd = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(remap_lstm_keys(sd))
    else:
        model = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    model.eval()
    return model, arch'''

content = content.replace(old, new)
with open("run_airl_sweep.py", "w") as f:
    f.write(content)
print("✅ Done")
