import json
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

with open("detailed_predictions_devign.json", "r", encoding="utf-8") as f:
    data = json.load(f)

y_true = np.array([d["ground_truth"] for d in data])
binary_probs = np.array([d["binary_prob"] for d in data])
semantic_confs = np.array([d["semantic_conf"] for d in data])

def dasf(binary, semantic, lambda_fuse=0.65, threshold=0.65, 
         disagree_thresh=0.30, penalty=0.15):
    fused = lambda_fuse * binary + (1 - lambda_fuse) * semantic
    disagreement = np.abs(semantic - binary)
    penalty_amount = np.where(disagreement > disagree_thresh, penalty * disagreement, 0.0)
    fused_adjusted = fused - penalty_amount
    preds = (fused_adjusted > threshold).astype(int)
    return preds

print(f"{'Disagree':<10} {'Penalty':<10} {'F1':<10} {'Prec':<10} {'Rec':<10} {'FP':<8} {'FN':<8}")
print("-" * 70)

best_f1 = 0
best_params = None
results = []

for disagree_thresh in [0.20, 0.25, 0.30, 0.35, 0.40]:
    for penalty in [0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.22]:
        preds = dasf(binary_probs, semantic_confs, 
                     disagree_thresh=disagree_thresh, 
                     penalty=penalty)
        
        f1 = f1_score(y_true, preds)
        prec = precision_score(y_true, preds)
        rec = recall_score(y_true, preds)
        fp = np.sum((preds == 1) & (y_true == 0))
        fn = np.sum((preds == 0) & (y_true == 1))
        
        results.append((disagree_thresh, penalty, f1, prec, rec, fp, fn))
        
        print(f"{disagree_thresh:<10.2f} {penalty:<10.2f} {f1:<10.4f} {prec:<10.4f} {rec:<10.4f} {fp:<8} {fn:<8}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_params = (disagree_thresh, penalty, f1, prec, rec, fp, fn)

print("\n" + "=" * 70)
print("BEST RESULT BASED ON F1")
print("=" * 70)
print(f"Disagree Thresh : {best_params[0]}")
print(f"Penalty         : {best_params[1]}")
print(f"F1-Score        : {best_params[2]:.4f}")
print(f"Precision       : {best_params[3]:.4f}")
print(f"Recall          : {best_params[4]:.4f}")
print(f"False Positives : {best_params[5]}")
print(f"False Negatives : {best_params[6]}")