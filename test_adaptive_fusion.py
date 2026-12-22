import json
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

with open("detailed_predictions_devign.json", "r", encoding="utf-8") as f:
    data = json.load(f)

y_true = np.array([d["ground_truth"] for d in data])
binary_probs = np.array([d["binary_prob"] for d in data])
semantic_confs = np.array([d["semantic_conf"] for d in data])

print(f"{'MaxLambda':<10} {'Thresh':<8} {'F1':<10} {'Prec':<10} {'Rec':<10} {'FP':<8} {'FN':<8}")
print("-" * 70)

best_f1 = 0
best_config = None

for max_lambda in [0.70, 0.75, 0.80, 0.85, 0.90]:
    for thresh in [0.58, 0.60, 0.62, 0.65]:
        disagreement = np.abs(semantic_confs - binary_probs)
        
        # Adaptive lambda: disagreement zyada ho to binary ko zyada weight
        adaptive_lambda = 0.65 + (max_lambda - 0.65) * (disagreement / 0.5)
        adaptive_lambda = np.clip(adaptive_lambda, 0.65, max_lambda)
        
        fused = adaptive_lambda * binary_probs + (1 - adaptive_lambda) * semantic_confs
        preds = (fused > thresh).astype(int)
        
        f1 = f1_score(y_true, preds)
        prec = precision_score(y_true, preds)
        rec = recall_score(y_true, preds)
        fp = np.sum((preds == 1) & (y_true == 0))
        fn = np.sum((preds == 0) & (y_true == 1))
        
        print(f"{max_lambda:<10.2f} {thresh:<8.2f} {f1:<10.4f} {prec:<10.4f} {rec:<10.4f} {fp:<8} {fn:<8}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_config = (max_lambda, thresh, f1, prec, rec, fp, fn)

print("\n" + "=" * 70)
print("BEST CONFIG")
print("=" * 70)
print(f"Max Lambda : {best_config[0]}")
print(f"Threshold  : {best_config[1]}")
print(f"F1         : {best_config[2]:.4f}")
print(f"Precision  : {best_config[3]:.4f}")
print(f"Recall     : {best_config[4]:.4f}")
print(f"FP         : {best_config[5]}")
print(f"FN         : {best_config[6]}")