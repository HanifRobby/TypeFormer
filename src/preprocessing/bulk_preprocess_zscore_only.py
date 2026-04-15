"""
Bulk preprocess: Z-score only (no buffer, no clipping).

Applies ONLY z-score standardization to timing features (cols 0-3).
- No buffer aggregation (removes smoothing)
- No clipping (preserves full z-score dynamic range)
- ASCII (col 4) is unchanged

Output: src/data/processed/Mobile_keys_db_zscore_only.npy
"""

import numpy as np
import os
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))


def zscore_only(session, mu, sigma):
    """Pure z-score: (x - μ) / σ on cols 0-3. No buffer, no clip."""
    result = session[:, :5].copy().astype(np.float64)
    result[:, :4] = (result[:, :4] - mu) / sigma
    return result


def pad_or_truncate(session, seq_len=50):
    N = len(session)
    if N >= seq_len:
        return session[:seq_len]
    else:
        pad = np.zeros((seq_len - N, 5), dtype=np.float64)
        return np.vstack([session, pad])


def main():
    print("=" * 60)
    print("Bulk Preprocessing — Z-Score Only (No Buffer, No Clip)")
    print("=" * 60)

    raw_data_path = r"data\Mobile_keys_db_6_features.npy"
    print(f"\nLoading {raw_data_path}...")
    start = time.time()
    data = np.load(raw_data_path, allow_pickle=True)
    n_users = len(data)
    print(f"Loaded {n_users} users in {time.time() - start:.2f}s")

    seq_len = 50
    processed_data = []

    print(f"\nSettings:")
    print(f"  Z-score:  cols 0-3 (all timing features)")
    print(f"  Buffer:   OFF")
    print(f"  Clip:     OFF")
    print(f"  Fit:      Option B (all 15 sessions per user)")

    start = time.time()
    for i in range(n_users):
        if i % 5000 == 0 and i > 0:
            elapsed = time.time() - start
            eta = (n_users - i) / (i / elapsed) / 60
            print(f"  {i}/{n_users} users... ({elapsed:.0f}s, ~{eta:.1f}min left)")

        user_sessions = data[i]

        # Fit μ, σ on ALL sessions (Option B)
        all_timing = np.vstack(
            [s[:, :4].astype(np.float64) for s in user_sessions]
        )
        mu = all_timing.mean(axis=0)       # shape (4,)
        sigma = all_timing.std(axis=0)     # shape (4,)
        sigma = np.where(sigma < 1e-4, 1e-4, sigma)  # stability

        # Transform all sessions
        processed_sessions = []
        for s in user_sessions:
            proc = zscore_only(s, mu, sigma)
            proc = pad_or_truncate(proc, seq_len)
            processed_sessions.append(proc)

        processed_data.append(processed_sessions)

    print(f"Finished in {time.time() - start:.2f}s")

    # Save
    out_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../src/data/processed")
    )
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "Mobile_keys_db_zscore_only.npy")

    print(f"\nSaving to {out_path}...")
    np.save(out_path, np.array(processed_data, dtype=object))

    # Verify
    verify = np.load(out_path, allow_pickle=True)
    s = np.array(verify[0][0], dtype=np.float64)
    print(f"\n--- Verification (user 0, session 0) ---")
    print(f"Shape: {s.shape}")
    for col, name in enumerate(["hold_lat", "inter_pr", "inter_re", "inter_ke", "ascii"]):
        vals = s[:, col]
        nonzero = vals[vals != 0]  # exclude padding
        if len(nonzero) > 0:
            tag = "z-scored" if col < 4 else "raw"
            print(f"  [{col}] {name:10s}: [{nonzero.min():+8.4f}, {nonzero.max():+8.4f}]  mean={nonzero.mean():+.4f}  std={nonzero.std():.4f}  ({tag})")

    print("\nDone!")


if __name__ == "__main__":
    main()
