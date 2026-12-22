import json, math, numpy as np
from sklearn.metrics import roc_auc_score, f1_score

data = json.load(open("detailed_predictions_devign.json"))
if "cwe_logits" not in data[0]:
    print("ERROR: cwe_logits missing. Step 1 karo pehle."); exit(1)

y = np.array([d["ground_truth"] for d in data])
b = np.array([d["binary_prob"] for d in data])
L = np.array([d["cwe_logits"] for d in data])
N, K = L.shape
print(f"Samples: {N}, CWE classes: {K}\n")

def sigmoid(x): return 1 / (1 + np.exp(-x))
def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)
def minmax(x): return (x - x.min()) / (x.max() - x.min() + 1e-9)

probs = softmax(L)
entropy = -(probs * np.log(probs + 1e-9)).sum(axis=1)
top2 = np.sort(L, axis=1)[:, -2:]

defs = {
    "old_max_sigmoid (BUGGY)": sigmoid(L).max(axis=1),
    "softmax_max":             probs.max(axis=1),
    "entropy_conf (1-H/logK)": 1.0 - entropy / math.log(K),
    "top1_logit":              L.max(axis=1),
    "top1_minus_top2":         top2[:, 1] - top2[:, 0],
}

print(f"{'Definition':<28} {'AUC':<10} {'Range':<22}")
print("-" * 62)
for name, v in defs.items():
    print(f"{name:<28} {roc_auc_score(y, v):<10.4f} [{v.min():.3f}, {v.max():.3f}]")

print("\n=== Best Fusion (semantic_conf min-max normalized) ===")
print(f"{'Definition':<28} {'F1':<8} {'λ':<6} {'thr':<6} {'FP':<6} {'FN':<6}")
print("-" * 70)
best_overall = (0, None)
for name, v in defs.items():
    vn = minmax(v)
    best = (0, 0, 0)
    for lam in np.arange(0.30, 1.01, 0.05):
        fused = lam * b + (1 - lam) * vn
        for t in np.arange(0.20, 0.90, 0.02):
            f1 = f1_score(y, (fused > t).astype(int), zero_division=0)
            if f1 > best[0]: best = (f1, lam, t)
    fused = best[1] * b + (1 - best[1]) * vn
    preds = (fused > best[2]).astype(int)
    fp = ((preds == 1) & (y == 0)).sum()
    fn = ((preds == 0) & (y == 1)).sum()
    print(f"{name:<28} {best[0]:<8.4f} {best[1]:<6.2f} {best[2]:<6.2f} {fp:<6} {fn:<6}")
    if best[0] > best_overall[0]: best_overall = (best[0], name)

# Pure binary baseline
best_bin = (0, 0)
for t in np.arange(0.20, 0.90, 0.02):
    f1 = f1_score(y, (b > t).astype(int), zero_division=0)
    if f1 > best_bin[0]: best_bin = (f1, t)
preds = (b > best_bin[1]).astype(int)
fp = ((preds == 1) & (y == 0)).sum()
fn = ((preds == 0) & (y == 1)).sum()
print(f"\n{'Pure Binary (no fusion)':<28} {best_bin[0]:<8.4f} {'-':<6} {best_bin[1]:<6.2f} {fp:<6} {fn:<6}")
print(f"\nBEST: {best_overall[1]}  F1={best_overall[0]:.4f}")