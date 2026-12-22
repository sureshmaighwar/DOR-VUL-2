import json
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

with open("detailed_predictions_devign.json", "r", encoding="utf-8") as f:
    data = json.load(f)

y_true = np.array([d["ground_truth"] for d in data])
binary_probs = np.array([d["binary_prob"] for d in data])
semantic_confs = np.array([d["semantic_conf"] for d in data])

lambda_fuse = 0.65
fused = lambda_fuse * binary_probs + (1 - lambda_fuse) * semantic_confs

print(f"{'Threshold':<12} {'F1':<10} {'Prec':<10} {'Rec':<10} {'FP':<8} {'FN':<8}")
print("-" * 60)

best_f1 = 0
best = None

for thresh in np.arange(0.55, 0.72, 0.01):
    preds = (fused > thresh).astype(int)
    f1 = f1_score(y_true, preds)
    prec = precision_score(y_true, preds)
    rec = recall_score(y_true, preds)
    fp = np.sum((preds == 1) & (y_true == 0))
    fn = np.sum((preds == 0) & (y_true == 1))
    
    print(f"{thresh:<12.2f} {f1:<10.4f} {prec:<10.4f} {rec:<10.4f} {fp:<8} {fn:<8}")
    
    if f1 > best_f1:
        best_f1 = f1
        best = (thresh, f1, prec, rec, fp, fn)

print("\n" + "=" * 60)
print("BEST THRESHOLD")
print("=" * 60)
print(f"Threshold  : {best[0]:.2f}")
print(f"F1-Score   : {best[1]:.4f}")
print(f"Precision  : {best[2]:.4f}")
print(f"Recall     : {best[3]:.4f}")
print(f"FP         : {best[4]}")
print(f"FN         : {best[5]}")