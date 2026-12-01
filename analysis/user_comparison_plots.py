import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.preprocessing.kdprint_preprocess import KDPrintPreprocessor

DATA_PATH = 'data/Mobile_keys_db_6_features.npy'
OUTPUT_DIR = 'analysis/plots'
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading dataset...")
dataset = np.load(DATA_PATH, allow_pickle=True)

# Select 5 specific users
# I'll just pick carefully to ensure they have enough sessions
num_users = 5
users = dataset[:num_users]

feature_names = ['Hold Time (s)', 'Inter-Press (s)', 'Inter-Release (s)', 'Inter-Key (s)']
colors = sns.color_palette("husl", num_users)

raw_data_dict = {i: [] for i in range(num_users)}
zscore_data_dict = {i: [] for i in range(num_users)}

prep = KDPrintPreprocessor(buffer_size=1)

for user_idx, user_sessions in enumerate(users):
    enrol_sessions = user_sessions[:5]
    test_sessions = user_sessions[5:15]
    
    if len(enrol_sessions) == 0 or len(test_sessions) == 0:
        continue
        
    prep.fit(enrol_sessions)
    
    for sess in test_sessions:
        raw_timing = sess[:, :4]
        zscore_timing = prep.standardize(sess)[:, :4]
        
        raw_data_dict[user_idx].append(raw_timing)
        zscore_data_dict[user_idx].append(zscore_timing)

# Stack sessions per user
for user_idx in range(num_users):
    if raw_data_dict[user_idx]:
        raw_data_dict[user_idx] = np.vstack(raw_data_dict[user_idx]).astype(np.float64)
        zscore_data_dict[user_idx] = np.vstack(zscore_data_dict[user_idx]).astype(np.float64)

print("Generating Density Plots (KDE) for 5 Users...")

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
fig.suptitle('Per-User Feature Distributions: Raw vs Z-Score Standardized (5 Users)', fontsize=18)

# Row 0: Raw Data
# Row 1: Z-Score Standardized Data

for f_idx, feat_name in enumerate(feature_names):
    # Plot Raw
    ax_raw = axes[0, f_idx]
    for user_idx in range(num_users):
        if len(raw_data_dict[user_idx]) == 0: continue
        sns.kdeplot(data=raw_data_dict[user_idx][:, f_idx], 
                    ax=ax_raw, 
                    color=colors[user_idx], 
                    fill=True, 
                    alpha=0.3, 
                    label=f'User {user_idx+1}')
    
    ax_raw.set_title(f'Raw: {feat_name}')
    ax_raw.set_xlabel('Value')
    ax_raw.set_ylabel('Density')
    
    # Plot Z-Score
    ax_z = axes[1, f_idx]
    for user_idx in range(num_users):
        if len(zscore_data_dict[user_idx]) == 0: continue
        sns.kdeplot(data=zscore_data_dict[user_idx][:, f_idx], 
                    ax=ax_z, 
                    color=colors[user_idx], 
                    fill=True, 
                    alpha=0.3,
                    label=f'User {user_idx+1}')
                    
    ax_z.set_title(f'Z-Score: {feat_name}')
    ax_z.set_xlabel('Standard Deviations (Z)')
    ax_z.set_ylabel('Density')

# Add legend to the last plot of each row
axes[0, 3].legend(loc='upper right', bbox_to_anchor=(1.35, 1.0))
axes[1, 3].legend(loc='upper right', bbox_to_anchor=(1.35, 1.0))

plt.tight_layout()
# Adjust right bound to make room for legend
plt.subplots_adjust(right=0.90, top=0.90)

plot_path = os.path.join(OUTPUT_DIR, 'user_density_comparison.png')
plt.savefig(plot_path, dpi=150)
plt.close()

print(f"Plot saved to {plot_path}")
