import json
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold
import warnings
warnings.filterwarnings("ignore")


def evaluate(y, scores):
    best = {"f1": 0.0}
    for t in np.arange(0.25, 0.85, 0.01):
        preds = (scores > t).astype(int)
        f1 = f1_score(y, preds, zero_division=0)
        if f1 > best["f1"]:
            best = {
                "f1": f1,
                "prec": precision_score(y, preds, zero_division=0),
                "rec": recall_score(y, preds, zero_division=0),
                "acc": accuracy_score(y, preds),
                "thr": t,
                "fp": int(((preds == 1) & (y == 0)).sum()),
                "fn": int(((preds == 0) & (y == 1)).sum())
            }
    return best


def run_improvement(dataset_name):
    print("\n" + "=" * 70)
    print(f"RUNNING IMPROVED FUSION ON: {dataset_name.upper()}")
    print("=" * 70)

    file_path = f"detailed_predictions_{dataset_name}.json"
    
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    y = np.array([d["ground_truth"] for d in data])
    binary = np.array([d["binary_prob"] for d in data])
    semantic = np.array([d["semantic_conf"] for d in data])

    print(f"Samples: {len(y)} | Positive ratio: {y.mean()*100:.1f}%")

    # Normalize semantic confidence
    sem = (semantic - semantic.min()) / (semantic.max() - semantic.min() + 1e-9)

    results = []

    # Method 1: Linear Fusion with different lambda
    for lam in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
        fused = lam * binary + (1 - lam) * sem
        res = evaluate(y, fused)
        res["method"] = f"Linear λ={lam:.2f}"
        results.append(res)

    # Method 2: Calibrated Binary + Semantic
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    binary_cal = np.zeros_like(binary)

    for train_idx, test_idx in cv.split(binary.reshape(-1, 1), y):
        iso = IsotonicRegression(out_of_bounds='clip')
        iso.fit(binary[train_idx], y[train_idx])
        binary_cal[test_idx] = iso.predict(binary[test_idx])

    for lam in [0.60, 0.70, 0.80, 0.90]:
        fused = lam * binary_cal + (1 - lam) * sem
        res = evaluate(y, fused)
        res["method"] = f"Calibrated λ={lam:.2f}"
        results.append(res)

    # Sort by F1
    results = sorted(results, key=lambda x: x["f1"], reverse=True)

    print(f"\n{'Method':<22} {'F1':<8} {'Prec':<8} {'Rec':<8} {'FP':<6} {'FN':<6}")
    print("-" * 65)
    for r in results[:12]:
        print(f"{r['method']:<22} {r['f1']:<8.4f} {r['prec']:<8.4f} {r['rec']:<8.4f} {r['fp']:<6} {r['fn']:<6}")

    best = results[0]
    print("\n" + "-" * 65)
    print("BEST RESULT")
    print("-" * 65)
    print(f"Method     : {best['method']}")
    print(f"F1-Score   : {best['f1']:.4f}")
    print(f"Precision  : {best['prec']:.4f}")
    print(f"Recall     : {best['rec']:.4f}")
    print(f"FP / FN    : {best['fp']} / {best['fn']}")
    print(f"Threshold  : {best['thr']:.2f}")

    return best


if __name__ == "__main__":
    print("Starting Improved Fusion Experiments...")
    
    best_devign = run_improvement("devign")
    best_reveal = run_improvement("reveal")

    print("\n\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(f"Devign Best → {best_devign['method']} | F1: {best_devign['f1']:.4f}")
    print(f"Reveal Best → {best_reveal['method']} | F1: {best_reveal['f1']:.4f}")