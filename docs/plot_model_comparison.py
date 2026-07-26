#!/usr/bin/env python3
"""
Create a simple grouped bar chart comparing hypothesis-only vs. premise+hypothesis accuracy
for Standard ELECTRA and Ensemble Debiasing models.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Set style
sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11

# Data for the chart
models = ['Standard\nELECTRA', 'Ensemble\nDebiasing']
hypothesis_only = [54.2, 55.5]  # Hypothesis-only accuracy (matched dev)
premise_hypothesis = [76.9, 76.1]  # Full model accuracy (matched dev)

# Create DataFrame for seaborn
df = pd.DataFrame({
    'Model': models * 2,
    'Accuracy': hypothesis_only + premise_hypothesis,
    'Input Type': ['Hypothesis-Only'] * len(models) + ['Premise+Hypothesis'] * len(models)
})

# Create figure
fig, ax = plt.subplots(figsize=(10, 6))

# Create grouped bar chart
bar_width = 0.35
x = np.arange(len(models))

bars1 = ax.bar(x - bar_width/2, hypothesis_only, bar_width, 
               label='Hypothesis-Only', color='#FF6B6B', alpha=0.8)
bars2 = ax.bar(x + bar_width/2, premise_hypothesis, bar_width,
               label='Premise+Hypothesis', color='#4ECDC4', alpha=0.8)

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

# Customize chart
ax.set_xlabel('Model Type', fontsize=13, fontweight='bold')
ax.set_ylabel('Accuracy (%)', fontsize=13, fontweight='bold')
ax.set_title('Model Performance: Hypothesis-Only vs. Premise+Hypothesis\n(Matched Dev Set)',
             fontsize=14, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=12)
ax.set_ylim(0, 85)

# Add random chance line
ax.axhline(y=33.3, color='gray', linestyle='--', linewidth=1.5, alpha=0.7, 
           label='Random Chance (33.3%)')

# Add legend
ax.legend(loc='upper left', fontsize=11, framealpha=0.9)

# Add grid
ax.grid(True, alpha=0.3, axis='y')
ax.set_axisbelow(True)

# Tight layout
plt.tight_layout()

# Save figure
output_file = 'model_comparison.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f'Chart saved to {output_file}')

# Show plot
plt.show()

print('\n✓ Chart generated successfully!')
