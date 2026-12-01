import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path
import os

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.preprocessing.kdprint_preprocess import KDPrintPreprocessor

DATA_PATH = 'data/Mobile_keys_db_6_features.npy'
OUTPUT_DIR = 'analysis/plots'

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading dataset...")
dataset = np.load(DATA_PATH, allow_pickle=True)

# Use a subset of training users for distribution analysis
# (e.g. first 500 users) to avoid OOM and keep it fast
users = dataset[:500]

print("Aggregating data...")
all_raw = []
all_zscore = []

# To extract accurate Z-scores, we fit KDPrintPreprocessor per user
for user_sessions in users:
    # Use first 5 sessions as enrollment, rest as "test" 
    # to see how z-score applies to genuine unseen data
    enrol_sessions = user_sessions[:5]
    test_sessions = user_sessions[5:15]
    
    if len(enrol_sessions) == 0 or len(test_sessions) == 0:
        continue
        
    prep = KDPrintPreprocessor(buffer_size=1) # B=1 means no buffering for this specific raw feature distribution test
    prep.fit(enrol_sessions)
    
    for sess in test_sessions:
        # Keep only the timing cols to evaluate distribution
        raw_timing = sess[:, :4]
        # Standardize returns 5 columns, we take the first 4
        zscore_timing = prep.standardize(sess)[:, :4]
        
        all_raw.append(raw_timing)
        all_zscore.append(zscore_timing)

all_raw = np.vstack(all_raw)
all_zscore = np.vstack(all_zscore)
all_zscore_clipped = np.clip(all_zscore, -5, 5)

feature_names = ['Hold Time', 'Inter-Press Time', 'Inter-Release Time', 'Inter-Key Time']

print("Plotting distributions...")
fig, axes = plt.subplots(4, 3, figsize=(15, 12))
fig.suptitle('Keystroke Timing Feature Distributions (N=500 users)', fontsize=16)

# Column titles
axes[0, 0].set_title('Raw Data (ms)', fontsize=12)
axes[0, 1].set_title('Z-Score (Unclipped)', fontsize=12)
axes[0, 2].set_title('Z-Score (Clipped [-5, +5])', fontsize=12)

for i in range(4):
    feat_name = feature_names[i]
    
    # 1. Raw
    # Aalto data can have large outliers (up to 2000ms), 
    # we filter for visual clarity on raw to [0, 1000]
    raw_data = all_raw[:, i]
    axes[i, 0].hist(raw_data, bins=50, range=(0, 1000), color='skyblue', edgecolor='black')
    axes[i, 0].set_ylabel(feat_name, fontsize=11, fontweight='bold')
    
    # 2. Z-Score Unclipped
    z_data = all_zscore[:, i]
    # Keep range roughly [-10, 10] for unclipped visual, though outliers exist
    axes[i, 1].hist(z_data, bins=50, range=(-10, 10), color='salmon', edgecolor='black')
    
    # 3. Z-Score Clipped [-5, 5]
    zc_data = all_zscore_clipped[:, i]
    axes[i, 2].hist(zc_data, bins=50, range=(-6, 6), color='lightgreen', edgecolor='black')
    
    # Add stats text to plots
    stats_raw = f"μ: {raw_data.mean():.1f}\nσ: {raw_data.std():.1f}"
    axes[i, 0].text(0.7, 0.7, stats_raw, transform=axes[i, 0].transAxes, 
                    bbox=dict(facecolor='white', alpha=0.8))
                    
    stats_z = f"μ: {z_data.mean():.2f}\nσ: {z_data.std():.2f}\nMin: {z_data.min():.1f}\nMax: {z_data.max():.1f}"
    axes[i, 1].text(0.7, 0.6, stats_z, transform=axes[i, 1].transAxes, 
                    bbox=dict(facecolor='white', alpha=0.8))
                    
    pct_clipped = (np.sum(z_data < -5) + np.sum(z_data > 5)) / len(z_data) * 100
    stats_zc = f"Clipped:\n{pct_clipped:.2f}%"
    axes[i, 2].text(0.7, 0.7, stats_zc, transform=axes[i, 2].transAxes, 
                    bbox=dict(facecolor='white', alpha=0.8))

plt.tight_layout()
plt.subplots_adjust(top=0.92)

plot_path = os.path.join(OUTPUT_DIR, 'distribution_comparison.png')
plt.savefig(plot_path, dpi=150)
print(f"Plot saved to {plot_path}")

# Print numerical summary
print("\nNumerical Statistics:")
print(f"Total samples evaluated: {len(all_raw)}")
for i, feat in enumerate(feature_names):
    print(f"\n{feat}:")
    # Using np.percentile for a robust summary
    p_raw = np.percentile(all_raw[:, i], [1, 50, 99])
    print(f"  Raw     -> Median: {p_raw[1]:.1f}ms, 1st-99th Pct: [{p_raw[0]:.1f}, {p_raw[2]:.1f}]ms")
    
    p_z = np.percentile(all_zscore[:, i], [1, 50, 99])
    print(f"  Z-Score -> Median: {p_z[1]:.2f}, 1st-99th Pct: [{p_z[0]:.2f}, {p_z[2]:.2f}]")
    
    pct_clip = (np.sum(all_zscore[:, i] < -5) + np.sum(all_zscore[:, i] > 5)) / len(all_zscore) * 100
    print(f"  % points > |5|σ : {pct_clip:.2f}%")
