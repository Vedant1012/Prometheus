# generate_figure_1.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Data extracted from our final, successful training log
data = {
    'Episode': [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 
                11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000, 20000],
    'Generator Loss': [-0.1633, -0.2830, -0.3168, -1.3077, -0.7924, -4.2667, -3.8931, -4.4015, -4.8319, -5.0655, 
                       -6.0465, -5.2776, -7.4351, -7.7946, -6.8144, -6.9840, -7.5782, -8.2407, -7.6286, -7.8976],
    'Discriminator Loss': [1.2572, 1.2111, 0.7613, 0.6263, 0.7307, 0.6857, 0.5188, 0.5526, 0.7091, 0.7148, 
                           0.3833, 0.5659, 0.3249, 0.4897, 0.5161, 0.2459, 0.5147, 0.4812, 0.4215, 0.3823]
}
df = pd.DataFrame(data)

# --- Plotting ---
sns.set_style("whitegrid")
plt.figure(figsize=(10, 6))

# Plot Generator Loss
sns.lineplot(x='Episode', y='Generator Loss', data=df, marker='o', color='b', label='Generator Loss')

# Plot Discriminator Loss
sns.lineplot(x='Episode', y='Discriminator Loss', data=df, marker='s', linestyle='--', color='r', label='Discriminator Loss')

# Set plot titles and labels
plt.title('Kronos Agent Training Dynamics', fontsize=16)
plt.xlabel('Training Episode', fontsize=12)
plt.ylabel('Loss Value', fontsize=12)
plt.xticks(range(1000, 21000, 1000), rotation=45)
plt.legend()
plt.tight_layout()

# Save the figure
output_path = os.path.join('figures', 'kronos_loss_curve.png')
if not os.path.exists('figures'):
    os.makedirs('figures')
plt.savefig(output_path, dpi=300)

print(f"Figure 1 saved to: {output_path}")