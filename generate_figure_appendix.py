# generate_figure_appendix.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Data extracted from a failed GAIL training log showing mode collapse
data = {
    'Episode': [1000, 2000, 3000, 4000, 5000, 6000, 7000],
    'Generator Loss': [-0.22, -0.37, -0.84, -1.65, -1.71, -2.47, -0.85],
    'Discriminator Loss': [0.71, 0.32, 0.14, 0.07, 0.03, 0.01, 0.01]
}
df = pd.DataFrame(data)

# --- Plotting ---
sns.set_style("whitegrid")
plt.figure(figsize=(10, 6))

# Plot losses
sns.lineplot(x='Episode', y='Generator Loss', data=df, marker='o', color='b', label='Generator Loss')
sns.lineplot(x='Episode', y='Discriminator Loss', data=df, marker='s', linestyle='--', color='r', label='Discriminator Loss')

# Set plot titles and labels
plt.title('Example of Catastrophic Mode Collapse', fontsize=16)
plt.xlabel('Training Episode', fontsize=12)
plt.ylabel('Loss Value', fontsize=12)
plt.xticks(range(1000, 8000, 1000))
plt.axhline(0, color='grey', linestyle='-', linewidth=0.5) # Add a zero line
plt.legend()
plt.tight_layout()

# Save the figure
output_path = os.path.join('figures', 'mode_collapse_final.png')
if not os.path.exists('figures'):
    os.makedirs('figures')
plt.savefig(output_path, dpi=300)

print(f"Appendix Figure saved to: {output_path}")