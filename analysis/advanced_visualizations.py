import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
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
users = dataset[:500]

print("Aggregating data for visualization...")
all_raw = []
all_zscore = []

# To keep plots readable, we'll subsample to a few users for scatter/PCA coloring
num_users_to_plot_distinctly = 5
color_labels = []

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
        
        all_raw.append(raw_timing)
        all_zscore.append(zscore_timing)
        if user_idx < num_users_to_plot_distinctly:
            color_labels.extend([user_idx] * len(raw_timing))
        else:
            color_labels.extend([-1] * len(raw_timing))

all_raw = np.vstack(all_raw).astype(np.float64)
all_zscore = np.vstack(all_zscore).astype(np.float64)
all_zscore_clipped = np.clip(all_zscore, -5, 5)
color_labels = np.array(color_labels)

feature_names = ['Hold Time (ms)', 'Inter-Press (ms)', 'Inter-Release (ms)', 'Inter-Key (ms)']

# ==========================================
# 1. Box Plots (Clearly showing outliers and clipping)
# ==========================================
print("Generating Box Plots...")
fig, axes = plt.subplots(1, 3, figsize=(15, 6))
fig.suptitle('Box Plots: Effect of Standardization and Clipping on Outliers', fontsize=16)

axes[0].boxplot(all_raw, labels=feature_names)
axes[0].set_title('Raw Data')
axes[0].set_ylabel('Values')

axes[1].boxplot(all_zscore, labels=['Hold', 'I-Press', 'I-Release', 'I-Key'])
axes[1].set_title('Z-Score (Unclipped)')
axes[1].set_ylabel('Standard Deviations (Z)')

axes[2].boxplot(all_zscore_clipped, labels=['Hold', 'I-Press', 'I-Release', 'I-Key'])
axes[2].set_title('Z-Score (Clipped [-5, 5])')
axes[2].set_ylabel('Standard Deviations (Z)')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'boxplots_clipping_effect.png'), dpi=150)
plt.close()

# Filter data to only the first 5 users for clear scatter/PCA plots
mask = color_labels != -1
sc_raw = all_raw[mask]
sc_zscore = all_zscore[mask]
sc_labels = color_labels[mask]

# ==========================================
# 2. Scatter Plot Matrix (Pairplot behavior)
# ==========================================
print("Generating Scatter Plots...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Scatter Plot: Hold Time vs Inter-Key Time (5 Users colored)', fontsize=16)

scatter1 = axes[0].scatter(sc_raw[:, 0], sc_raw[:, 3], c=sc_labels, cmap='tab10', alpha=0.5, s=15)
axes[0].set_title('Raw Features')
axes[0].set_xlabel('Hold Time')
axes[0].set_ylabel('Inter-Key Time (Flight)')

scatter2 = axes[1].scatter(sc_zscore[:, 0], sc_zscore[:, 3], c=sc_labels, cmap='tab10', alpha=0.5, s=15)
axes[1].set_title('Z-Score Standardized')
axes[1].set_xlabel('Standardized Hold Time')
axes[1].set_ylabel('Standardized Inter-Key Time')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'scatter_hold_v_interkey.png'), dpi=150)
plt.close()

# ==========================================
# 3. PCA Visualization
# ==========================================
print("Generating PCA Plots...")
pca_raw = PCA(n_components=2)
pca_zscore = PCA(n_components=2)

pca_res_raw = pca_raw.fit_transform(sc_raw)
pca_res_zscore = pca_zscore.fit_transform(sc_zscore)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('PCA Space (First 2 Principal Components)', fontsize=16)

axes[0].scatter(pca_res_raw[:, 0], pca_res_raw[:, 1], c=sc_labels, cmap='tab10', alpha=0.5, s=15)
axes[0].set_title(f'Raw Data Variance\n(PC1+PC2: {sum(pca_raw.explained_variance_ratio_)*100:.1f}%)')
axes[0].set_xlabel('PC1')
axes[0].set_ylabel('PC2')

axes[1].scatter(pca_res_zscore[:, 0], pca_res_zscore[:, 1], c=sc_labels, cmap='tab10', alpha=0.5, s=15)
axes[1].set_title(f'Z-Score Standardized Variance\n(PC1+PC2: {sum(pca_zscore.explained_variance_ratio_)*100:.1f}%)')
axes[1].set_xlabel('PC1')
axes[1].set_ylabel('PC2')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'pca_comparison.png'), dpi=150)
plt.close()

print(f"All new plots generated in {OUTPUT_DIR}/!")
