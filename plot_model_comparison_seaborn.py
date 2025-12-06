#!/usr/bin/env python3
"""
Simple seaborn bar chart comparing hypothesis-only vs. premise+hypothesis accuracy
across different models: Standard ELECTRA, Cartography Ambiguous-Only, and Ensemble Debiasing.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Set style
sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11

# Data from experiments
data = {
    'Model': ['Standard ELECTRA', 'Standard ELECTRA', 
              'Cartography Ambiguous-Only', 'Cartography Ambiguous-Only',
              'Ensemble Debiasing', 'Ensemble Debiasing'],
    'Input Type': ['Hypothesis-Only', 'Premise+Hypothesis',
                   'Hypothesis-Only', 'Premise+Hypothesis',
                   'Hypothesis-Only', 'Premise+Hypothesis'],
    'Accuracy': [54.2, 76.9,
                 0.0, 73.0,  # Note: 0.0 needs re-evaluation
                 55.5, 76.1]
}

df = pd.DataFrame(data)

# Create figure and axis
fig, ax = plt.subplots(figsize=(10, 6))

# Create grouped bar chart
x = np.arange(len(df['Model'].unique()))
width = 0.35

# Get data for each input type
hyp_only = df[df['Input Type'] == 'Hypothesis-Only']['Accuracy'].values
full = df[df['Input Type'] == 'Premise+Hypothesis']['Accuracy'].values

# Create bars
bars1 = ax.bar(x - width/2, hyp_only, width, label='Hypothesis-Only', 
               color='#FF6B6B', alpha=0.8, edgecolor='black', linewidth=0.5)
bars2 = ax.bar(x + width/2, full, width, label='Premise+Hypothesis', 
               color='#4ECDC4', alpha=0.8, edgecolor='black', linewidth=0.5)

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                   f'{height:.1f}%',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
        else:
            ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                   'N/A',
                   ha='center', va='bottom', fontsize=10, style='italic', color='gray')

# Add random chance line
ax.axhline(y=33.3, color='gray', linestyle='--', linewidth=1.5, 
           label='Random Chance (33.3%)', alpha=0.7)

# Customize plot
ax.set_xlabel('Model Type', fontsize=13, fontweight='bold')
ax.set_ylabel('Accuracy (%)', fontsize=13, fontweight='bold')
ax.set_title('NLI Model Performance: Hypothesis-Only vs. Premise+Hypothesis', 
             fontsize=14, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(['Standard\nELECTRA', 'Cartography\nAmbiguous-Only', 'Ensemble\nDebiasing'])
ax.set_ylim(0, 85)
ax.legend(loc='upper left', fontsize=10, frameon=True, shadow=True, framealpha=0.9)

# Add grid
ax.yaxis.grid(True, alpha=0.3)
ax.set_axisbelow(True)

# Add note about missing data
fig.text(0.5, 0.02, 
         'Note: Cartography Hypothesis-Only accuracy pending re-evaluation (shown as N/A)',
         ha='center', fontsize=9, style='italic', color='gray')

# Add insight annotation
fig.text(0.5, 0.96, 
         'Key Insight: 22.7% gap between full and hypothesis-only ELECTRA reveals dataset artifacts',
         ha='center', fontsize=10, style='italic', color='darkblue',
         bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', edgecolor='orange', alpha=0.5))

plt.tight_layout()

# Save figure
output_file = 'model_comparison_seaborn.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f'Chart saved to {output_file}')

# Also save as PDF
output_pdf = 'model_comparison_seaborn.pdf'
plt.savefig(output_pdf, bbox_inches='tight')
print(f'Chart also saved to {output_pdf}')

plt.show()

print('\n✓ Chart generated successfully!')
print(f'Output files: {output_file}, {output_pdf}')
