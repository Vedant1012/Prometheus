import os, glob

# Check what eval artifacts exist
for ext in ['*.pkl', '*.json', '*.csv', '*.pt', '*.npy']:
    found = glob.glob(f'./**/{ext}', recursive=True)
    if found:
        print(f"{ext}: {found[:3]}")
