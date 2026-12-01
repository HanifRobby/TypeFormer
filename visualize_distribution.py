"""
Visualize data distributions: raw vs KDPrint vs z-score-only.
Generates charts for thesis-quality analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

FEATURE_NAMES = ["hold_lat", "inter_press", "inter_release", "inter_key", "ascii"]
FEATURE_LABELS = ["Hold Latency", "Inter-Press", "Inter-Release", "Inter-Key (Flight)", "ASCII"]
OUT_DIR = "results/distribution_analysis/"
os.makedirs(OUT_DIR, exist_ok=True)


def safe_to_float(session):
    return session[:, :5].astype(np.float64)


def collect_feature_values(data, max_users=1000):
    """Collect non-padding feature values from all users."""
    n = min(len(data), max_users)
    vals = {col: [] for col in range(5)}
    for i in range(n):
        for session in data[i]:
            s = safe_to_float(session)
            real_mask = ~np.all(s[:, :4] == 0, axis=1)
            for col in range(5):
                vals[col].extend(s[real_mask, col].tolist())
    return vals


def collect_sigma_ratios(raw_data, max_users=1000):
    """Compute sigma_15 / sigma_5 for each user."""
    n = min(len(raw_data), max_users)
    ratios = {col: [] for col in range(4)}
    zscore_diffs = {col: [] for col in range(4)}

    for i in range(n):
        sessions = raw_data[i]
        if len(sessions) < 15:
            continue

        all_15 = np.vstack([safe_to_float(s)[:, :4] for s in sessions[:15]])
        mu_15, sigma_15 = all_15.mean(0), np.maximum(all_15.std(0), 1e-4)

        all_5 = np.vstack([safe_to_float(s)[:, :4] for s in sessions[:5]])
        mu_5, sigma_5 = all_5.mean(0), np.maximum(all_5.std(0), 1e-4)

        for col in range(4):
            ratios[col].append(sigma_15[col] / sigma_5[col])

            # Z-score diff for session 10
            test = safe_to_float(sessions[10])[:, col]
            z_train = (test - mu_15[col]) / sigma_15[col]
            z_eval = (test - mu_5[col]) / sigma_5[col]
            zscore_diffs[col].extend(np.abs(z_train - z_eval).tolist())

    return ratios, zscore_diffs


print("Loading datasets...")
raw_data = np.load("data/Mobile_keys_db_6_features.npy", allow_pickle=True)
kdprint_data = np.load("src/data/processed/Mobile_keys_db_new.npy", allow_pickle=True)
zscore_data = np.load("src/data/processed/Mobile_keys_db_zscore_only.npy", allow_pickle=True)

test_slice = slice(400, 1400)

print("Collecting feature values (this may take a minute)...")
raw_vals = collect_feature_values(raw_data[test_slice])
kdprint_vals = collect_feature_values(kdprint_data[test_slice])
zscore_vals = collect_feature_values(zscore_data[test_slice])

# ═══════════════════════════════════════════════════════════════════════════
# CHART 1: Feature Distribution Comparison (histograms)
# ═══════════════════════════════════════════════════════════════════════════
print("Generating Chart 1: Feature distribution comparison...")

fig, axes = plt.subplots(4, 3, figsize=(18, 16))
fig.suptitle("Feature Distribution Comparison: Raw vs KDPrint vs Z-Score Only\n(Test Users 400–1400, Zero-Padding Excluded)",
             fontsize=14, fontweight='bold', y=0.98)

datasets = [
    (raw_vals, "Raw (TypeFormer Baseline)", "#2196F3"),
    (kdprint_vals, "KDPrint (buffer + z-score + clip)", "#FF9800"),
    (zscore_vals, "Z-Score Only (no buffer, no clip)", "#4CAF50"),
]

for row, col in enumerate(range(4)):  # timing features only
    for j, (vals, label, color) in enumerate(datasets):
        ax = axes[row][j]
        v = np.array(vals[col])

        # Clip for visualization (remove extreme outliers)
        p1, p99 = np.percentile(v, [1, 99])
        v_clipped = v[(v >= p1) & (v <= p99)]

        ax.hist(v_clipped, bins=100, color=color, alpha=0.8, density=True, edgecolor='none')
        ax.set_title(f"{FEATURE_LABELS[col]} — {label}", fontsize=9)
        ax.set_ylabel("Density" if j == 0 else "")
        ax.axvline(np.mean(v), color='red', linestyle='--', linewidth=1, alpha=0.7, label=f'μ={np.mean(v):.4f}')
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=8)

        # Add stats text box
        stats_text = f"σ={np.std(v):.4f}\nrange=[{v.min():.2f}, {v.max():.2f}]"
        ax.text(0.97, 0.95, stats_text, transform=ax.transAxes, fontsize=7,
                va='top', ha='right', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout(rect=[0, 0, 1, 0.95])
path1 = os.path.join(OUT_DIR, "1_feature_distributions.png")
plt.savefig(path1, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {path1}")

# ═══════════════════════════════════════════════════════════════════════════
# CHART 2: Sigma Ratio (train vs eval gap)
# ═══════════════════════════════════════════════════════════════════════════
print("Collecting sigma ratios...")
ratios, zdiffs = collect_sigma_ratios(raw_data[test_slice])

print("Generating Chart 2: Sigma ratio analysis...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Train/Eval Preprocessing Gap: σ₁₅ / σ₅ Ratio per User\n"
             "(Should be ~1.0 for consistent preprocessing; outlier users cause massive ratios)",
             fontsize=13, fontweight='bold')

for idx, col in enumerate(range(4)):
    ax = axes[idx // 2][idx % 2]
    r = np.array(ratios[col])

    # Clip extreme ratios for visualization
    r_clipped = r[r < 10]  # show only ratios < 10x
    n_extreme = len(r) - len(r_clipped)

    ax.hist(r_clipped, bins=80, color='#E91E63', alpha=0.8, density=True, edgecolor='none')
    ax.axvline(1.0, color='green', linestyle='-', linewidth=2, label='Ideal (ratio = 1.0)')
    ax.axvline(np.median(r), color='blue', linestyle='--', linewidth=1.5,
               label=f'Median = {np.median(r):.3f}')
    ax.set_title(f"{FEATURE_LABELS[col]}", fontsize=11)
    ax.set_xlabel("σ₁₅ / σ₅")
    ax.set_ylabel("Density")
    ax.legend(fontsize=9)

    stats_text = (f"Mean = {r.mean():.1f}\n"
                  f"Median = {np.median(r):.3f}\n"
                  f"Max = {r.max():.0f}\n"
                  f"{n_extreme} users with ratio > 10")
    ax.text(0.97, 0.95, stats_text, transform=ax.transAxes, fontsize=9,
            va='top', ha='right', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.tight_layout()
path2 = os.path.join(OUT_DIR, "2_sigma_ratio_train_eval_gap.png")
plt.savefig(path2, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {path2}")

# ═══════════════════════════════════════════════════════════════════════════
# CHART 3: Z-Score Difference Distribution
# ═══════════════════════════════════════════════════════════════════════════
print("Generating Chart 3: Z-score difference distribution...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Z-Score Instability: |z_train − z_eval| for the Same Data Point\n"
             "(Shows how differently the same keystroke is encoded during training vs evaluation)",
             fontsize=13, fontweight='bold')

for idx, col in enumerate(range(4)):
    ax = axes[idx // 2][idx % 2]
    d = np.array(zdiffs[col])

    # Clip for visualization
    d_clipped = d[d < 2.0]
    n_extreme = np.sum(d > 2.0)
    pct_extreme = 100 * n_extreme / len(d)

    ax.hist(d_clipped, bins=100, color='#9C27B0', alpha=0.8, density=True, edgecolor='none')
    ax.axvline(np.median(d), color='orange', linestyle='--', linewidth=1.5,
               label=f'Median = {np.median(d):.4f}')
    ax.set_title(f"{FEATURE_LABELS[col]}", fontsize=11)
    ax.set_xlabel("|z_train − z_eval|")
    ax.set_ylabel("Density")
    ax.legend(fontsize=9)

    stats_text = (f"Mean = {d.mean():.4f}\n"
                  f"P95 = {np.percentile(d, 95):.4f}\n"
                  f"Max = {d.max():.1f}\n"
                  f"{pct_extreme:.1f}% of values > 2.0")
    ax.text(0.97, 0.95, stats_text, transform=ax.transAxes, fontsize=9,
            va='top', ha='right', bbox=dict(boxstyle='round', facecolor='lavender', alpha=0.8))

plt.tight_layout()
path3 = os.path.join(OUT_DIR, "3_zscore_instability.png")
plt.savefig(path3, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {path3}")

# ═══════════════════════════════════════════════════════════════════════════
# CHART 4: Box plot comparison of all preprocessing methods
# ═══════════════════════════════════════════════════════════════════════════
print("Generating Chart 4: Box plot comparison...")
fig, axes = plt.subplots(1, 4, figsize=(18, 6))
fig.suptitle("Feature Scale Comparison Across Preprocessing Methods\n"
             "(Box plots clipped to P1–P99 for visibility)",
             fontsize=13, fontweight='bold')

for col in range(4):
    ax = axes[col]

    box_data = []
    labels = []
    for vals, label in [(raw_vals, "Raw"), (kdprint_vals, "KDPrint"), (zscore_vals, "Z-Score")]:
        v = np.array(vals[col])
        p1, p99 = np.percentile(v, [1, 99])
        v_clipped = v[(v >= p1) & (v <= p99)]
        box_data.append(v_clipped)
        labels.append(label)

    bp = ax.boxplot(box_data, labels=labels, patch_artist=True, widths=0.6,
                    medianprops=dict(color='red', linewidth=2))
    colors = ['#2196F3', '#FF9800', '#4CAF50']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_title(FEATURE_LABELS[col], fontsize=11)
    ax.set_ylabel("Value")
    ax.tick_params(labelsize=9)
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
path4 = os.path.join(OUT_DIR, "4_boxplot_comparison.png")
plt.savefig(path4, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {path4}")

print(f"\nAll charts saved to {OUT_DIR}")
print("Done!")
