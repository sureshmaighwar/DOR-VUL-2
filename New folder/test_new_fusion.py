import json
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# ====================== LOAD DATA ======================
with open("detailed_predictions_devign.json", "r", encoding="utf-8") as f:
    data = json.load(f)

y_true = np.array([d["ground_truth"] for d in data])
binary_probs = np.array([d["binary_prob"] for d in data])
semantic_confs = np.array([d["semantic_conf"] for d in data])

print(f"Total samples: {len(data)}\n")

# ====================== ORIGINAL SADF ======================
def original_sadf(binary, semantic, lambda_fuse=0.65, threshold=0.65):
    fused = lambda_fuse * binary + (1 - lambda_fuse) * semantic
    preds = (fused > threshold).astype(int)
    return fused, preds

# ====================== NEW METHOD: DASF ======================
def disagreement_aware_fusion(binary, semantic, lambda_fuse=0.65, 
                               threshold=0.65, 
                               disagree_thresh=0.30, 
                               penalty=0.22):
    fused = lambda_fuse * binary + (1 - lambda_fuse) * semantic
    disagreement = np.abs(semantic - binary)
    
    # Penalize when heads disagree a lot
    penalty_amount = np.where(disagreement > disagree_thresh, 
                              penalty * disagreement, 
                              0.0)
    
    fused_adjusted = fused - penalty_amount
    preds = (fused_adjusted > threshold).astype(int)
    return fused_adjusted, preds

# ====================== EVALUATE BOTH ======================
print("=" * 65)
print("ORIGINAL SADF RESULTS")
print("=" * 65)
_, preds_original = original_sadf(binary_probs, semantic_confs)
print(f"F1-Score     : {f1_score(y_true, preds_original):.4f}")
print(f"Precision    : {precision_score(y_true, preds_original):.4f}")
print(f"Recall       : {recall_score(y_true, preds_original):.4f}")
print(f"Accuracy     : {accuracy_score(y_true, preds_original):.4f}")

print("\n" + "=" * 65)
print("NEW DASF (Disagreement-Aware) RESULTS")
print("=" * 65)
_, preds_new = disagreement_aware_fusion(binary_probs, semantic_confs)
print(f"F1-Score     : {f1_score(y_true, preds_new):.4f}")
print(f"Precision    : {precision_score(y_true, preds_new):.4f}")
print(f"Recall       : {recall_score(y_true, preds_new):.4f}")
print(f"Accuracy     : {accuracy_score(y_true, preds_new):.4f}")

# ====================== IMPROVEMENT SUMMARY ======================
print("\n" + "=" * 65)
print("COMPARISON SUMMARY")
print("=" * 65)
fp_original = np.sum((preds_original == 1) & (y_true == 0))
fp_new = np.sum((preds_new == 1) & (y_true == 0))
fn_original = np.sum((preds_original == 0) & (y_true == 1))
fn_new = np.sum((preds_new == 0) & (y_true == 1))

print(f"False Positives → Original: {fp_original} | New: {fp_new} | Reduced by: {fp_original - fp_new}")
print(f"False Negatives → Original: {fn_original} | New: {fn_new} | Change: {fn_new - fn_original}")