import json
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

# ====================== LOAD ======================
with open("detailed_predictions_reveal.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Total samples loaded: {len(data)}\n")

y_true = np.array([d["ground_truth"] for d in data])
y_pred = np.array([d["prediction"] for d in data])
binary = np.array([d["binary_prob"] for d in data])
semantic = np.array([d["semantic_conf"] for d in data])
fused = np.array([d["fused_score"] for d in data])

# ====================== BASIC PERFORMANCE ======================
print("="*60)
print("BASIC PERFORMANCE (Reveal)")
print("="*60)
print(f"Accuracy     : {accuracy_score(y_true, y_pred):.4f}")
print(f"F1-Score     : {f1_score(y_true, y_pred):.4f}")
print(f"Precision    : {precision_score(y_true, y_pred):.4f}")
print(f"Recall       : {recall_score(y_true, y_pred):.4f}")

# ====================== ERROR ANALYSIS ======================
tp = int(((y_pred == 1) & (y_true == 1)).sum())
tn = int(((y_pred == 0) & (y_true == 0)).sum())
fp = int(((y_pred == 1) & (y_true == 0)).sum())
fn = int(((y_pred == 0) & (y_true == 1)).sum())

print("\n" + "="*60)
print("ERROR ANALYSIS")
print("="*60)
print(f"True Positives  : {tp}")
print(f"True Negatives  : {tn}")
print(f"False Positives : {fp}")
print(f"False Negatives : {fn}")

# ====================== HEAD ANALYSIS ======================
print("\n" + "="*60)
print("BINARY vs SEMANTIC HEAD ANALYSIS")
print("="*60)
print(f"Average Binary Probability     : {binary.mean():.4f}")
print(f"Average Semantic Confidence    : {semantic.mean():.4f}")
print(f"Average (Semantic - Binary)    : {(semantic - binary).mean():.4f}")

high_sem_low_bin = int(((semantic > 0.9) & (binary < 0.55)).sum())
print(f"\nHigh Semantic (>0.9) but Low Binary (<0.55): {high_sem_low_bin} samples")

# ====================== FALSE POSITIVES DEEP ANALYSIS ======================
fp_mask = (y_pred == 1) & (y_true == 0)
fp_binary = binary[fp_mask]
fp_semantic = semantic[fp_mask]
fp_fused = fused[fp_mask]

print("\n" + "="*60)
print("FALSE POSITIVES DEEP ANALYSIS (Most Important)")
print("="*60)
print(f"False Positives count          : {fp}")
print(f"Avg Binary Prob in FPs         : {fp_binary.mean():.4f}")
print(f"Avg Semantic Conf in FPs       : {fp_semantic.mean():.4f}")
print(f"Avg Fused Score in FPs         : {fp_fused.mean():.4f}")
print(f"FPs with Semantic Conf > 0.95  : {int((fp_semantic > 0.95).sum())} ({(fp_semantic > 0.95).mean()*100:.1f}%)")

# ====================== TOP INTERESTING CASES ======================
print("\n" + "="*60)
print("TOP 10 FALSE POSITIVES (Highest Semantic Confidence)")
print("="*60)

fp_indices = np.where(fp_mask)[0]
sorted_fp = sorted(fp_indices, key=lambda i: semantic[i], reverse=True)[:10]

for rank, idx in enumerate(sorted_fp, 1):
    d = data[idx]
    print(f"\n{rank}. Index: {idx} | Binary: {d['binary_prob']:.3f} | Semantic: {d['semantic_conf']:.3f} | Fused: {d['fused_score']:.3f}")
    print(f"   Code: {d['code_preview'][:120]}...")

print("\n[INFO] Analysis Complete!")