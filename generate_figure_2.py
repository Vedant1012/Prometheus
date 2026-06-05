# generate_figure_2.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Final, unified evaluation data
data = {
    'Policy': ['Heuristic', 'Binary DQN (Alpha)', 'Composition Agent', 'Kronos (AIRL)'],
    'Mean Reward': [12.8200, 11.3860, 10.9696, 5.2030]
}
df = pd.DataFrame(data)

# --- Plotting ---
sns.set_style("whitegrid")
plt.figure(figsize=(8, 6))

# Create the bar plot
bar_plot = sns.barplot(x='Policy', y='Mean Reward', data=df)

# Add the values on top of the bars
for index, row in df.iterrows():
    bar_plot.text(index, row['Mean Reward'] + 0.2, f"{row['Mean Reward']:.4f}", 
                  color='black', ha="center")

# Set plot titles and labels
plt.title('Final Policy Performance Comparison', fontsize=16)
plt.xlabel('Policy', fontsize=12)
plt.ylabel('Mean Accumulated Reward', fontsize=12)
plt.ylim(0, 15) # Set y-axis limit to give space for text
plt.tight_layout()

# Save the figure
output_path = os.path.join('figures', 'final_performance_barchart.png')
if not os.path.exists('figures'):
    os.makedirs('figures')
plt.savefig(output_path, dpi=300)

print(f"Figure 2 saved to: {output_path}")