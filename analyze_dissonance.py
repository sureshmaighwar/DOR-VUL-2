import json
import numpy as np
from collections import Counter

# ====================== LOAD DATA ======================
with open("detailed_predictions_devign.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Total samples loaded: {len(data)}\n")

# ====================== BASIC STATS ======================
y_true = np.array([d["ground_truth"] for d in data])
y_pred = np.array([d["prediction"] for d in data])
binary_probs = np.array([d["binary_prob"] for d in data])
semantic_confs = np.array([d["semantic_conf"] for d in data])
fused_scores = np.array([d["fused_score"] for d in data])

print("=" * 60)
print("BASIC PERFORMANCE")
print("=" * 60)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
print(f"Accuracy     : {accuracy_score(y_true, y_pred):.4f}")
print(f"F1-Score     : {f1_score(y_true, y_pred):.4f}")
print(f"Precision    : {precision_score(y_true, y_pred):.4f}")
print(f"Recall       : {recall_score(y_true, y_pred):.4f}")

# ====================== ERROR ANALYSIS ======================
print("\n" + "=" * 60)
print("ERROR ANALYSIS")
print("=" * 60)

fp = np.where((y_pred == 1) & (y_true == 0))[0]  # False Positives
fn = np.where((y_pred == 0) & (y_true == 1))[0]  # False Negatives
tp = np.where((y_pred == 1) & (y_true == 1))[0]
tn = np.where((y_pred == 0) & (y_true == 0))[0]

print(f"True Positives  : {len(tp)}")
print(f"True Negatives  : {len(tn)}")
print(f"False Positives : {len(fp)}")
print(f"False Negatives : {len(fn)}")

# ====================== HEAD DISAGREEMENT ANALYSIS ======================
print("\n" + "=" * 60)
print("BINARY vs SEMANTIC HEAD ANALYSIS")
print("=" * 60)

# Difference between semantic and binary
diff = semantic_confs - binary_probs

print(f"Average Binary Probability     : {binary_probs.mean():.4f}")
print(f"Average Semantic Confidence    : {semantic_confs.mean():.4f}")
print(f"Average (Semantic - Binary)    : {diff.mean():.4f}")

# Cases where Semantic is much higher than Binary
high_sem_low_bin = np.where((semantic_confs > 0.9) & (binary_probs < 0.55))[0]
print(f"\nHigh Semantic (>0.9) but Low Binary (<0.55): {len(high_sem_low_bin)} samples")

# ====================== FALSE POSITIVE DEEP DIVE ======================
print("\n" + "=" * 60)
print("FALSE POSITIVES DEEP ANALYSIS (Most Important)")
print("=" * 60)

fp_binary = binary_probs[fp]
fp_semantic = semantic_confs[fp]
fp_fused = fused_scores[fp]

print(f"False Positives count          : {len(fp)}")
print(f"Avg Binary Prob in FPs         : {fp_binary.mean():.4f}")
print(f"Avg Semantic Conf in FPs       : {fp_semantic.mean():.4f}")
print(f"Avg Fused Score in FPs         : {fp_fused.mean():.4f}")

# How many FPs have very high semantic confidence?
high_sem_fps = np.sum(fp_semantic > 0.95)
print(f"FPs with Semantic Conf > 0.95  : {high_sem_fps} ({high_sem_fps/len(fp)*100:.1f}%)")

# ====================== INTERESTING CASES ======================
print("\n" + "=" * 60)
print("INTERESTING CASES FOR MANUAL INSPECTION")
print("=" * 60)

# Top False Positives with highest semantic confidence
fp_sorted = sorted(fp, key=lambda i: semantic_confs[i], reverse=True)

print("\nTop 10 False Positives (Highest Semantic Confidence):")
print("-" * 80)
for i, idx in enumerate(fp_sorted[:10]):
    print(f"{i+1}. Index: {idx} | Binary: {binary_probs[idx]:.3f} | Semantic: {semantic_confs[idx]:.3f} | Fused: {fused_scores[idx]:.3f}")
    print(f"   Code: {data[idx]['code_preview'][:120]}...")
    print()

print("\n[INFO] Analysis Complete!")