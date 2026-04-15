# eval_trained_model.py
# Evaluate the newly trained KDPrint TypeFormer model using the proper
# enrollment-verification protocol (same as the TypeFormer paper).
#
# This tests the REAL performance — not the triplet-based validation EER
# from training, but the actual biometric verification EER.
#
# Protocol per user:
#   - Enroll:    first E sessions → compute centroid
#   - Genuine:   next 5 sessions → distance to centroid
#   - Impostor:  first session from each other test user → distance to centroid
#   - Compute per-user EER from genuine vs impostor distances
#
# Since the model was trained on KDPrint-preprocessed data, evaluation also
# uses KDPrint preprocessing (fit on enrollment, transform test sessions).

import numpy as np
import json
import sys
import time
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.model.typeformer_wrapper import TypeFormerWrapper
from src.preprocessing.kdprint_preprocess import KDPrintPreprocessor
from src.preprocessing.typeformer_preprocess import typeformer_preprocess
from src.evaluation.metrics import compute_user_metrics, aggregate_results

# ── Configuration ─────────────────────────────────────────────────────────
# Model trained from scratch on KDPrint data (Full TypeFormer, Model.py)
TRAINED_MODEL_PATH  = "latest_experiment/TypeFormer_KDPrint_retrained.pt"

# For comparison: original pretrained model (also Full TypeFormer)
PRETRAINED_PATH     = "pretrained/TypeFormer_pretrained.pt"

# Raw dataset (NOT preprocessed — preprocessing happens at eval time per user)
RAW_DATA_PATH       = "data/Mobile_keys_db_6_features.npy"

RESULTS_DIR = "results/eval_trained/"
E = 5           # enrollment sessions
L = 50          # sequence length
BUFFER_SIZE = 5

# ── Load data ─────────────────────────────────────────────────────────────
print("=" * 70)
print("TypeFormer Evaluation — Enrollment-Verification Protocol")
print("=" * 70)

print(f"\nLoading raw dataset from {RAW_DATA_PATH}...")
dataset = np.load(RAW_DATA_PATH, allow_pickle=True)
print(f"Total users: {len(dataset)}")

# Same splits as TypeFormer paper
VAL_USERS  = [u[:15] for u in dataset[0:400]]      # 400 users for threshold fitting
TEST_USERS = [u[:15] for u in dataset[400:1400]]    # 1000 users for evaluation
print(f"Validation users: {len(VAL_USERS)}")
print(f"Test users:       {len(TEST_USERS)}")


def evaluate_model(model_path, model_name, use_kdprint, buffer_size=5):
    """Run full enrollment-verification evaluation."""
    print(f"\n{'='*70}")
    print(f"Evaluating: {model_name}")
    print(f"  Weights:     {model_path}")
    print(f"  Preprocess:  {'KDPrint (z-score + buffer)' if use_kdprint else 'Raw TypeFormer'}")
    print(f"  E={E}, L={L}")
    print(f"{'='*70}")

    model = TypeFormerWrapper(model_path, device='auto', batch_size=128)
    start_time = time.time()

    # ── Step 1: Fit global threshold on validation set ────────────────
    print("\n[1/2] Fitting global threshold on validation set...")
    all_gen_scores, all_imp_scores = [], []

    for i, user_sessions in enumerate(tqdm(VAL_USERS, desc="Val users")):
        enrol_raw  = user_sessions[:E]
        verify_raw = user_sessions[E:E+5]
        impostor_raw = [VAL_USERS[j][0] for j in range(len(VAL_USERS)) if j != i]

        if use_kdprint:
            prep = KDPrintPreprocessor(buffer_size=buffer_size, seq_len=L)
            enrol_proc   = prep.fit_transform(enrol_raw, use_buffer=True)
            verify_proc  = [prep.transform(s, use_buffer=False) for s in verify_raw]
            impostor_proc = [prep.transform(s, use_buffer=False) for s in impostor_raw]
        else:
            enrol_proc   = typeformer_preprocess(enrol_raw, seq_len=L)
            verify_proc  = typeformer_preprocess(verify_raw, seq_len=L)
            impostor_proc = typeformer_preprocess(impostor_raw, seq_len=L)

        z_enrol    = model.extract_embeddings(enrol_proc)
        z_verify   = model.extract_embeddings(verify_proc)
        z_impostor = model.extract_embeddings(impostor_proc)
        z_mean = z_enrol.mean(axis=0)

        all_gen_scores.extend([float(np.linalg.norm(z - z_mean)) for z in z_verify])
        all_imp_scores.extend([float(np.linalg.norm(z - z_mean)) for z in z_impostor])

    from src.evaluation.global_threshold import GlobalThresholdEstimator
    threshold_est = GlobalThresholdEstimator()
    global_T = threshold_est.fit(all_gen_scores, all_imp_scores)
    print(f"  Global threshold = {global_T:.4f}")

    # ── Step 2: Evaluate on 1000 test users ───────────────────────────
    print("\n[2/2] Evaluating on 1000 test users...")
    all_user_metrics = []

    for i, user_sessions in enumerate(tqdm(TEST_USERS, desc="Test users")):
        enrol_raw  = user_sessions[:E]
        verify_raw = user_sessions[E:E+5]
        impostor_raw = [TEST_USERS[j][0] for j in range(len(TEST_USERS)) if j != i]

        if use_kdprint:
            prep = KDPrintPreprocessor(buffer_size=buffer_size, seq_len=L)
            enrol_proc   = prep.fit_transform(enrol_raw, use_buffer=True)
            verify_proc  = [prep.transform(s, use_buffer=False) for s in verify_raw]
            impostor_proc = [prep.transform(s, use_buffer=False) for s in impostor_raw]
        else:
            enrol_proc   = typeformer_preprocess(enrol_raw, seq_len=L)
            verify_proc  = typeformer_preprocess(verify_raw, seq_len=L)
            impostor_proc = typeformer_preprocess(impostor_raw, seq_len=L)

        z_enrol    = model.extract_embeddings(enrol_proc)
        z_verify   = model.extract_embeddings(verify_proc)
        z_impostor = model.extract_embeddings(impostor_proc)
        z_mean = z_enrol.mean(axis=0)

        genuine_scores  = [float(np.linalg.norm(z - z_mean)) for z in z_verify]
        impostor_scores = [float(np.linalg.norm(z - z_mean)) for z in z_impostor]

        metrics = compute_user_metrics(genuine_scores, impostor_scores)
        metrics['user_idx'] = i
        all_user_metrics.append(metrics)

    # ── Aggregate results ─────────────────────────────────────────────
    aggregated = aggregate_results(all_user_metrics)
    aggregated['config'] = model_name
    aggregated['model_path'] = model_path
    aggregated['use_kdprint'] = use_kdprint
    aggregated['E'] = E
    aggregated['global_threshold'] = float(global_T)
    aggregated['runtime_seconds'] = time.time() - start_time

    return aggregated, all_user_metrics


# ── Run evaluations ──────────────────────────────────────────────────────
Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)

results = {}

# Config 1: Original pretrained model + raw preprocessing (E1 baseline)
r1, m1 = evaluate_model(PRETRAINED_PATH, "E1_pretrained_raw", use_kdprint=False)
results['E1_pretrained_raw'] = r1

# Config 2: Newly trained model + KDPrint preprocessing
r2, m2 = evaluate_model(TRAINED_MODEL_PATH, "KDPrint_trained", use_kdprint=True, buffer_size=BUFFER_SIZE)
results['KDPrint_trained'] = r2

# Config 3: Newly trained model + raw preprocessing (cross-check)
r3, m3 = evaluate_model(TRAINED_MODEL_PATH, "KDPrint_trained_raw_eval", use_kdprint=False)
results['KDPrint_trained_raw_eval'] = r3

# ── Print comparison ──────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("RESULTS COMPARISON (1000 test users, E=5)")
print("=" * 70)
print(f"{'Config':<30} {'Avg EER':>10} {'Median EER':>12} {'Worst EER':>12} {'Runtime':>10}")
print("-" * 78)
for name, r in results.items():
    print(f"{name:<30} {r['avg_eer']*100:>9.4f}% {r['median_eer']*100:>11.4f}% "
          f"{r['worst_eer']*100:>11.4f}% {r['runtime_seconds']:>9.1f}s")

print(f"\nBaseline reference (TypeFormer paper): 3.25% EER")

# Save results
with open(f"{RESULTS_DIR}comparison.json", "w") as f:
    json.dump(results, f, indent=2)

for name, metrics in [("E1_pretrained_raw", m1), ("KDPrint_trained", m2), ("KDPrint_trained_raw_eval", m3)]:
    with open(f"{RESULTS_DIR}{name}_per_user.json", "w") as f:
        json.dump(metrics, f, indent=2)

print(f"\nResults saved to {RESULTS_DIR}")
