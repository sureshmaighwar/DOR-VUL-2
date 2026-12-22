import json, numpy as np
from sklearn.metrics import f1_score, roc_auc_score

data = json.load(open("detailed_predictions_devign.json"))
y = np.array([d["ground_truth"] for d in data])
b = np.array([d["binary_prob"] for d in data])
s = np.array([d["semantic_conf"] for d in data])

print("=== SEMANTIC CONFIDENCE DISTRIBUTION ===")
print(f"mean={s.mean():.4f}  std={s.std():.4f}  min={s.min():.4f}  max={s.max():.4f}")
print(f"% > 0.90 : {(s>0.9).mean()*100:.1f}%")
print(f"% > 0.95 : {(s>0.95).mean()*100:.1f}%")
print(f"% > 0.99 : {(s>0.99).mean()*100:.1f}%")

print("\n=== PER-CLASS SEMANTIC ===")
print(f"Safe (y=0): mean={s[y==0].mean():.4f}  std={s[y==0].std():.4f}")
print(f"Vuln (y=1): mean={s[y==1].mean():.4f}  std={s[y==1].std():.4f}")

print("\n=== AUC (separability) ===")
print(f"Binary   AUC: {roc_auc_score(y, b):.4f}")
print(f"Semantic AUC: {roc_auc_score(y, s):.4f}")

print("\n=== PURE BINARY BASELINE (fusion ke bina) ===")
for t in np.arange(0.40, 0.60, 0.02):
    p = (b > t).astype(int)
    print(f"  binary_thresh={t:.2f}  F1={f1_score(y,p):.4f}")