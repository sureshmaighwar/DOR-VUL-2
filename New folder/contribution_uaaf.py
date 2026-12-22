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

# ====================== METHOD 1: BASELINE SADF (Paper) ======================
def baseline_sadf(binary, semantic, lambda_fuse=0.65, threshold=0.65):
    """Original DOR-Vul Linear Fusion"""
    fused = lambda_fuse * binary + (1 - lambda_fuse) * semantic
    preds = (fused > threshold).astype(int)
    return fused, preds

# ====================== METHOD 2: UAAF (Your Contribution) ======================
def uaaf_fusion(binary, semantic, lambda_base=0.65, threshold=0.65):
    """
    Uncertainty-Aware Asymmetric Fusion (UAAF)
    Contribution: Dynamically penalizes Semantic Head overconfidence 
    in the False Positive zone (High Dissonance).
    """
    # Start with standard linear fusion
    fused = lambda_base * binary + (1 - lambda_base) * semantic
    
    # Identify the "Overconfidence Trap" (The root cause of False Positives)
    # Condition: Binary Head leans Safe (< 0.55) BUT Semantic Head is highly confident (> 0.90)
    dissonance_mask = (binary < 0.55) & (semantic > 0.90)
    
    # In this specific zone, override the fusion to heavily trust the Binary Head
    # This prevents the overconfident Semantic head from creating False Positives
    fused[dissonance_mask] = (0.85 * binary[dissonance_mask]) + (0.15 * semantic[dissonance_mask])
    
    # Secondary condition: If Binary is highly confident (> 0.8), trust it completely
    high_conf_bin_mask = binary > 0.80
    fused[high_conf_bin_mask] = binary[high_conf_bin_mask]
    
    preds = (fused > threshold).astype(int)
    return fused, preds

# ====================== EVALUATION & COMPARISON ======================
def print_metrics(name, preds):
    f1 = f1_score(y_true, preds)
    prec = precision_score(y_true, preds)
    rec = recall_score(y_true, preds)
    acc = accuracy_score(y_true, preds)
    fp = np.sum((preds == 1) & (y_true == 0))
    fn = np.sum((preds == 0) & (y_true == 1))
    
    print(f"--- {name} ---")
    print(f"F1-Score  : {f1:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f}")
    print(f"Accuracy  : {acc:.4f} | FP: {fp} | FN: {fn}\n")

print("=" * 60)
print("1. BASELINE SADF (Original DOR-Vul Paper Method)")
print("=" * 60)
_, preds_baseline = baseline_sadf(binary_probs, semantic_confs)
print_metrics("Baseline SADF", preds_baseline)

print("=" * 60)
print("2. UAAF (Your Proposed Contribution)")
print("=" * 60)
_, preds_uaaf = uaaf_fusion(binary_probs, semantic_confs)
print_metrics("UAAF (Proposed)", preds_uaaf)

# ====================== IMPROVEMENT SUMMARY ======================
fp_base = np.sum((preds_baseline == 1) & (y_true == 0))
fp_uaaf = np.sum((preds_uaaf == 1) & (y_true == 0))
f1_base = f1_score(y_true, preds_baseline)
f1_uaaf = f1_score(y_true, preds_uaaf)

print("=" * 60)
print("CONTRIBUTION IMPACT SUMMARY")
print("=" * 60)
print(f"False Positives Reduced : {fp_base - fp_uaaf} (from {fp_base} to {fp_uaaf})")
print(f"F1-Score Improvement    : {f1_uaaf - f1_base:+.4f}")
print(f"Precision Improvement   : {precision_score(y_true, preds_uaaf) - precision_score(y_true, preds_baseline):+.4f}")
print("=" * 60)