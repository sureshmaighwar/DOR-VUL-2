import json, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

data = json.load(open("detailed_predictions_devign.json"))
y = np.array([d["ground_truth"] for d in data])
b = np.array([d["binary_prob"] for d in data])
s = np.array([d["semantic_conf"] for d in data])

# Rich feature set
X = np.column_stack([b, s, np.abs(b-s), b*s, b**2, s**2, b-s])
feature_names = ["binary", "semantic", "|b-s|", "b*s", "b^2", "s^2", "b-s"]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof = np.zeros(len(y))
coefs = []

for tr, te in cv.split(X, y):
    sc = StandardScaler().fit(X[tr])
    m = LogisticRegression(max_iter=1000).fit(sc.transform(X[tr]), y[tr])
    oof[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    coefs.append(m.coef_[0])

best_f1, best_t = 0, 0
for t in np.arange(0.30, 0.70, 0.01):
    f1 = f1_score(y, (oof > t).astype(int))
    if f1 > best_f1:
        best_f1, best_t = f1, t

print(f"Stacking OOF AUC  : {roc_auc_score(y, oof):.4f}")
print(f"Stacking best F1  : {best_f1:.4f}  (at thresh {best_t:.2f})")
print(f"Original SADF F1  : 0.6682")
print(f"Pure Binary  F1   : 0.6669")

print("\n=== AVG LOGISTIC REGRESSION COEFFICIENTS (standardized) ===")
avg_coefs = np.mean(coefs, axis=0)
for name, c in sorted(zip(feature_names, avg_coefs), key=lambda x: -abs(x[1])):
    print(f"  {name:<12} : {c:+.4f}")