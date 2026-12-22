import json, numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split

# === REVEAL ===
print("="*60)
print("REVEAL: Binary Head Calibration Test")
print("="*60)
data = json.load(open("detailed_predictions_reveal.json"))
y = np.array([d["ground_truth"] for d in data])
b = np.array([d["binary_prob"] for d in data])

print(f"Class balance: {y.mean()*100:.1f}% positive")
print(f"Raw binary F1 at config threshold (0.60): "
      f"{f1_score(y, (b > 0.60).astype(int)):.4f}")

# Cross-validated isotonic calibration on binary ONLY
from sklearn.model_selection import StratifiedKFold
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_cal = np.zeros(len(y))
for tr, te in cv.split(b.reshape(-1,1), y):
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(b[tr], y[tr])
    oof_cal[te] = iso.predict(b[te])

print(f"Calibrated binary AUC: {np.mean([f1_score(y, (oof_cal > t).astype(int)) for t in [0.4]])}\n")

# Find F1-optimal threshold on calibrated probabilities
best = (0, 0)
for t in np.arange(0.05, 0.95, 0.01):
    f1 = f1_score(y, (oof_cal > t).astype(int))
    if f1 > best[0]:
        best = (f1, t)

preds = (oof_cal > best[1]).astype(int)
print(f"Calibrated binary best F1 : {best[0]:.4f}  (thr={best[1]:.2f})")
print(f"  Precision: {precision_score(y, preds):.4f}")
print(f"  Recall   : {recall_score(y, preds):.4f}")
print(f"  FP       : {((preds==1) & (y==0)).sum()}")
print(f"  FN       : {((preds==0) & (y==1)).sum()}")

# === DEVIGN ===
print("\n" + "="*60)
print("DEVIGN: Binary Head Calibration Test")
print("="*60)
data = json.load(open("detailed_predictions_devign.json"))
y = np.array([d["ground_truth"] for d in data])
b = np.array([d["binary_prob"] for d in data])
print(f"Class balance: {y.mean()*100:.1f}% positive")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_cal = np.zeros(len(y))
for tr, te in cv.split(b.reshape(-1,1), y):
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(b[tr], y[tr])
    oof_cal[te] = iso.predict(b[te])

best = (0, 0)
for t in np.arange(0.05, 0.95, 0.01):
    f1 = f1_score(y, (oof_cal > t).astype(int))
    if f1 > best[0]:
        best = (f1, t)

preds = (oof_cal > best[1]).astype(int)
print(f"Calibrated binary best F1 : {best[0]:.4f}  (thr={best[1]:.2f})")
print(f"  Precision: {precision_score(y, preds):.4f}")
print(f"  Recall   : {recall_score(y, preds):.4f}")
print(f"  FP       : {((preds==1) & (y==0)).sum()}")
print(f"  FN       : {((preds==0) & (y==1)).sum()}")