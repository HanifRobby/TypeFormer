"""
Analyze data distributions: raw vs z-scored.

Compares the feature distributions at three levels:
  1. Global statistics across all users
  2. Per-user statistics (mean, std of z-scores)
  3. Train vs Eval preprocessing gap (Option B fit on 15 sessions vs 5 sessions)

This helps diagnose WHY the trained model achieves high val EER during training
but 21% test EER during evaluation.
"""

import numpy as np
import os
import sys
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

FEATURE_NAMES = ["hold_lat", "inter_press", "inter_release", "inter_key", "ascii"]


def collect_stats(data, label, max_users=1000):
    """Compute per-feature statistics across users."""
    print(f"\n{'='*60}")
    print(f"Distribution Analysis: {label}")
    print(f"{'='*60}")
    
    n_users = min(len(data), max_users)
    
    # Collect all values per feature (excluding zero-padding)
    all_vals = {col: [] for col in range(5)}
    per_user_means = {col: [] for col in range(5)}
    per_user_stds = {col: [] for col in range(5)}
    
    for i in range(n_users):
        for session in data[i]:
            s = np.array(session[:, :5], dtype=np.float64) if hasattr(session, 'shape') else np.array(session, dtype=np.float64)[:, :5]
            for col in range(5):
                vals = s[:, col]
                nonzero = vals[vals != 0] if col < 4 else vals  # don't filter ascii zeros
                if len(nonzero) > 0:
                    all_vals[col].extend(nonzero.tolist())
        
        # Per-user stats (across all sessions)
        user_all = np.vstack([np.array(s, dtype=np.float64)[:, :5] for s in data[i]])
        for col in range(5):
            vals = user_all[:, col]
            nonzero = vals[vals != 0] if col < 4 else vals
            if len(nonzero) > 0:
                per_user_means[col].append(float(nonzero.mean()))
                per_user_stds[col].append(float(nonzero.std()))
    
    # Print global statistics
    print(f"\n--- Global Statistics (across {n_users} users) ---")
    print(f"{'Feature':<16} {'Min':>10} {'P5':>10} {'P25':>10} {'Median':>10} {'P75':>10} {'P95':>10} {'Max':>10} {'Mean':>10} {'Std':>10}")
    print("-" * 116)
    
    stats = {}
    for col in range(5):
        v = np.array(all_vals[col])
        percentiles = np.percentile(v, [5, 25, 50, 75, 95])
        row = {
            'min': float(v.min()),
            'p5': float(percentiles[0]),
            'p25': float(percentiles[1]),
            'median': float(percentiles[2]),
            'p75': float(percentiles[3]),
            'p95': float(percentiles[4]),
            'max': float(v.max()),
            'mean': float(v.mean()),
            'std': float(v.std()),
            'count': len(v),
        }
        stats[FEATURE_NAMES[col]] = row
        print(f"{FEATURE_NAMES[col]:<16} {row['min']:>10.4f} {row['p5']:>10.4f} {row['p25']:>10.4f} "
              f"{row['median']:>10.4f} {row['p75']:>10.4f} {row['p95']:>10.4f} {row['max']:>10.4f} "
              f"{row['mean']:>10.4f} {row['std']:>10.4f}")
    
    # Print per-user mean variability
    print(f"\n--- Per-User Mean Variability ---")
    print(f"{'Feature':<16} {'Mean of Means':>14} {'Std of Means':>14} {'Min Mean':>10} {'Max Mean':>10}")
    print("-" * 70)
    for col in range(5):
        m = np.array(per_user_means[col])
        print(f"{FEATURE_NAMES[col]:<16} {m.mean():>14.4f} {m.std():>14.4f} {m.min():>10.4f} {m.max():>10.4f}")
    
    return stats


def analyze_train_eval_gap(raw_data, max_users=500):
    """
    Compare z-score statistics when fitting on 15 sessions (training)
    vs 5 sessions (evaluation with E=5).
    
    This reveals the distribution gap between training and evaluation.
    """
    print(f"\n{'='*60}")
    print(f"Train/Eval Preprocessing Gap Analysis")
    print(f"{'='*60}")
    print(f"Training: z-score fitted on ALL 15 sessions (Option B)")
    print(f"Evaluation: z-score fitted on FIRST 5 sessions (E=5)")
    
    n_users = min(len(raw_data), max_users)
    
    mu_diffs = {col: [] for col in range(4)}
    sigma_ratios = {col: [] for col in range(4)}
    zscore_diffs = {col: [] for col in range(4)}  # difference in z-score for same data point
    
    for i in range(n_users):
        sessions = raw_data[i]
        if len(sessions) < 15:
            continue
        
        # Option B: fit on all 15 sessions (what training does)
        all_15 = np.vstack([s[:, :4].astype(np.float64) for s in sessions[:15]])
        mu_15 = all_15.mean(axis=0)
        sigma_15 = all_15.std(axis=0)
        sigma_15 = np.where(sigma_15 < 1e-4, 1e-4, sigma_15)
        
        # Eval: fit on first 5 sessions (what evaluation does)
        all_5 = np.vstack([s[:, :4].astype(np.float64) for s in sessions[:5]])
        mu_5 = all_5.mean(axis=0)
        sigma_5 = all_5.std(axis=0)
        sigma_5 = np.where(sigma_5 < 1e-4, 1e-4, sigma_5)
        
        for col in range(4):
            mu_diffs[col].append(abs(mu_15[col] - mu_5[col]))
            sigma_ratios[col].append(sigma_15[col] / sigma_5[col])
            
            # How different are the z-scores for a test session?
            test_session = sessions[10][:, col].astype(np.float64)  # grab session 10
            z_train = (test_session - mu_15[col]) / sigma_15[col]   # z using training stats
            z_eval = (test_session - mu_5[col]) / sigma_5[col]      # z using eval stats
            zscore_diffs[col].extend(np.abs(z_train - z_eval).tolist())
    
    print(f"\n--- μ Difference (|μ_15 - μ_5|) ---")
    print(f"{'Feature':<16} {'Mean Diff':>12} {'Median Diff':>12} {'P95 Diff':>12} {'Max Diff':>12}")
    print("-" * 56)
    for col in range(4):
        d = np.array(mu_diffs[col])
        print(f"{FEATURE_NAMES[col]:<16} {d.mean():>12.6f} {np.median(d):>12.6f} "
              f"{np.percentile(d, 95):>12.6f} {d.max():>12.6f}")
    
    print(f"\n--- σ Ratio (σ_15 / σ_5) — should be ~1.0 if stable ---")
    print(f"{'Feature':<16} {'Mean':>10} {'Median':>10} {'P5':>10} {'P95':>10} {'Min':>10} {'Max':>10}")
    print("-" * 72)
    for col in range(4):
        r = np.array(sigma_ratios[col])
        p = np.percentile(r, [5, 95])
        print(f"{FEATURE_NAMES[col]:<16} {r.mean():>10.4f} {np.median(r):>10.4f} "
              f"{p[0]:>10.4f} {p[1]:>10.4f} {r.min():>10.4f} {r.max():>10.4f}")
    
    print(f"\n--- Z-Score Difference (|z_train - z_eval|) for same data point ---")
    print(f"{'Feature':<16} {'Mean':>10} {'Median':>10} {'P95':>10} {'Max':>10}")
    print("-" * 56)
    for col in range(4):
        d = np.array(zscore_diffs[col])
        print(f"{FEATURE_NAMES[col]:<16} {d.mean():>10.4f} {np.median(d):>10.4f} "
              f"{np.percentile(d, 95):>10.4f} {d.max():>10.4f}")


def main():
    print("Loading datasets...")
    
    raw_data = np.load("data/Mobile_keys_db_6_features.npy", allow_pickle=True)
    print(f"Raw data: {len(raw_data)} users")
    
    has_kdprint = os.path.exists("src/data/processed/Mobile_keys_db_new.npy")
    has_zscore = os.path.exists("src/data/processed/Mobile_keys_db_zscore_only.npy")
    
    # Analyze raw data (test users only: indices 400-1400)
    test_raw = raw_data[400:1400]
    collect_stats(test_raw, "RAW data (test users 400-1400)")
    
    # Analyze KDPrint preprocessed data (if available)
    if has_kdprint:
        kdprint_data = np.load("src/data/processed/Mobile_keys_db_new.npy", allow_pickle=True)
        test_kdprint = kdprint_data[400:1400]
        collect_stats(test_kdprint, "KDPrint preprocessed (buffer + z-score + clip)")
    
    # Analyze z-score only data (if available)
    if has_zscore:
        zscore_data = np.load("src/data/processed/Mobile_keys_db_zscore_only.npy", allow_pickle=True)
        test_zscore = zscore_data[400:1400]
        collect_stats(test_zscore, "Z-Score Only (no buffer, no clip)")
    
    # Analyze train/eval gap
    analyze_train_eval_gap(raw_data[400:1400])
    
    # Save summary
    print(f"\n\nAnalysis complete.")


if __name__ == "__main__":
    main()
