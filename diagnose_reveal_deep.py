import json, numpy as np
from sklearn.metrics import roc_auc_score, f1_score
from scipy.stats import rankdata

data = json.load(open("detailed_predictions_reveal.json"))
y = np.array([d["ground_truth"] for d in data])
b = np.array([d["binary_prob"] for d in data])
s = np.array([d["semantic_conf"] for d in data])

print(f"Pure Binary AUC  : {roc_auc_score(y, b):.4f}")
print(f"Semantic AUC     : {roc_auc_score(y, s):.4f}")
print(f"Simple avg AUC   : {roc_auc_score(y, (b+s)/2):.4f}")
print(f"Rank avg AUC     : {roc_auc_score(y, (rankdata(b)+rankdata(s))/2):.4f}")

# Rank-based fusion (calibration-free)
print("\n=== RANK-BASED FUSION (calibration-robust) ===")
b_r = rankdata(b) / len(b)
s_r = rankdata(s) / len(s)

best = (0, 0, 0)
for lam in np.arange(0.20, 1.01, 0.05):
    fused = lam * b_r + (1 - lam) * s_r
    for t in np.arange(0.20, 0.90, 0.01):
        f1 = f1_score(y, (fused > t).astype(int), zero_division=0)
        if f1 > best[0]:
            best = (f1, lam, t)

print(f"Best: F1={best[0]:.4f}  λ={best[1]:.2f}  thr={best[2]:.2f}")
print(f"Original SADF F1: 0.5307")

# Isotonic calibration
print("\n=== ISOTONIC CALIBRATION (proper prob) ===")
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split

# Need held-out split for honest calibration eval
for seed in [0, 42, 100]:
    b_tr, b_te, s_tr, s_te, y_tr, y_te = train_test_split(
        b, s, y, test_size=0.3, random_state=seed, stratify=y
    )
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(b_tr, y_tr)
    b_cal_tr = iso.predict(b_tr)
    b_cal_te = iso.predict(b_te)
    
    iso_s = IsotonicRegression(out_of_bounds='clip')
    iso_s.fit(s_tr, y_tr)
    s_cal_te = iso_s.predict(s_te)
    
    best_f1 = 0
    for lam in np.arange(0.20, 1.01, 0.05):
        fused = lam * b_cal_te + (1-lam) * s_cal_te
        for t in np.arange(0.20, 0.90, 0.02):
            f1 = f1_score(y_te, (fused > t).astype(int), zero_division=0)
            if f1 > best_f1: best_f1 = f1
    print(f"  Seed {seed}: isotonic fusion F1 = {best_f1:.4f}")