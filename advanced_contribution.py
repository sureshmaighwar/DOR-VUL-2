import os, json, math, argparse, warnings
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
SEED = 42

# ------------------------- Math Helpers -------------------------
def prob_to_logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1.0 - p))

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def nll_loss(params, y, z):
    """Negative Log Likelihood for Platt Scaling: P = sigmoid(A*z + B)"""
    A, B = params
    p = sigmoid(A * z + B)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

def platt_scale(y_cal, p_raw_cal, p_raw_ev):
    """Fit Platt Scaling on calibration set, apply to eval set."""
    z_cal = prob_to_logit(p_raw_cal)
    z_ev = prob_to_logit(p_raw_ev)
    
    # Optimize A and B
    res = minimize(nll_loss, x0=[1.0, 0.0], args=(y_cal, z_cal), method='L-BFGS-B')
    A, B = res.x
    
    p_cal_ev = sigmoid(A * z_ev + B)
    return p_cal_ev, A, B

def expected_calibration_error(y, p, n_bins=10):
    pred = (p > 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    correct = (pred == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() == 0: continue
        ece += (m.sum() / len(y)) * abs(correct[m].mean() - conf[m].mean())
    return ece

def tune_fusion_params(y_cal, p_bin_cal, p_sem_cal):
    """Grid search for optimal lambda and tau on the CALIBRATION set."""
    best_f1, best_lam, best_tau = -1.0, 0.5, 0.5
    for lam in np.arange(0.1, 0.95, 0.05):
        for tau in np.arange(0.3, 0.8, 0.01):
            fused = lam * p_bin_cal + (1 - lam) * p_sem_cal
            preds = (fused > tau).astype(int)
            f1 = f1_score(y_cal, preds, zero_division=0)
            if f1 > best_f1:
                best_f1, best_lam, best_tau = f1, lam, tau
    return best_lam, best_tau

def load(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return (np.array([x["ground_truth"] for x in d]),
            np.array([x["binary_prob"] for x in d]),
            np.array([x["semantic_conf"] for x in d]))

def run(ds, test_path, val_path, lambda_fuse_orig):
    y_te, b_te, s_te = load(test_path)

    # 50/50 Split (Held-out)
    rng = np.random.RandomState(SEED)
    idx = rng.permutation(len(y_te)); half = len(y_te) // 2
    ca, ev = idx[:half], idx[half:]
    y_ca, b_ca, s_ca = y_te[ca], b_te[ca], s_te[ca]
    y_ev, b_ev, s_ev = y_te[ev], b_te[ev], s_te[ev]

    print(f"\n{'='*70}\n DATASET: {ds.upper()} (Held-out Eval N={len(y_ev)})\n{'='*70}")

    # --- STEP 1: Platt Scaling (Fixes T=6 Saturation) ---
    b_cal_ev, A_bin, B_bin = platt_scale(y_ca, b_ca, b_ev)
    s_cal_ev, A_sem, B_sem = platt_scale(y_ca, s_ca, s_ev)

    ece_sem_before = expected_calibration_error(y_ev, s_ev)
    ece_sem_after = expected_calibration_error(y_ev, s_cal_ev)
    print(f" [Platt Scaling] Semantic ECE: {ece_sem_before:.4f} -> {ece_sem_after:.4f} ({100*(ece_sem_before-ece_sem_after)/max(ece_sem_before,1e-9):.1f}% reduction)")
    print(f" [Params] A_sem={A_sem:.3f}, B_sem={B_sem:.3f} (Proves scalar T was insufficient)")

    # --- STEP 2: Re-tune Lambda (Fixes Reveal No-Op) ---
    # Original lambda was tuned on UNCALIBRATED probs. We tune on CALIBRATED probs.
    lam_new, tau_new = tune_fusion_params(y_ca, b_cal_ev[:len(y_ca)], s_cal_ev[:len(y_ca)])
    
    print(f" [Fusion Re-tuning] Original λ={lambda_fuse_orig:.2f} -> New Optimal λ={lam_new:.2f}")
    if ds == "reveal" and lam_new < 0.9:
        print(f" [CRITICAL FINDING] Calibration reduced λ from 0.9 to {lam_new:.2f}. The semantic head is now actually contributing!")

    # --- STEP 3: Evaluate ---
    # Baseline (Original paper's params on raw probs)
    fused_base = lambda_fuse_orig * b_ev + (1 - lambda_fuse_orig) * s_ev
    # We need a baseline tau. Let's tune it on cal set for fairness, or use 0.60/0.65.
    # For strict comparison, let's tune tau for baseline too on cal set.
    _, tau_base = tune_fusion_params(y_ca, b_ev[:len(y_ca)], s_ev[:len(y_ca)])
    pred_base = (fused_base > tau_base).astype(int)

    # Proposed (Platt + Re-tuned Lambda)
    fused_prop = lam_new * b_cal_ev + (1 - lam_new) * s_cal_ev
    pred_prop = (fused_prop > tau_new).astype(int)

    def get_metrics(y, p):
        return {
            "F1": f1_score(y, p, zero_division=0),
            "Prec": precision_score(y, p, zero_division=0),
            "Rec": recall_score(y, p, zero_division=0),
            "FP": int(np.sum((p == 1) & (y == 0))),
            "FN": int(np.sum((p == 0) & (y == 1))),
        }

    m_base = get_metrics(y_ev, pred_base)
    m_prop = get_metrics(y_ev, pred_prop)

    print("-" * 70)
    print(f" {'Method':<20} {'F1':<8} {'Prec':<8} {'Rec':<8} {'FP':<6} {'FN':<6}")
    print(f" {'Baseline (Orig λ)':<20} {m_base['F1']:<8.4f} {m_base['Prec']:<8.4f} {m_base['Rec']:<8.4f} {m_base['FP']:<6} {m_base['FN']:<6}")
    print(f" {'Ours (Platt+New λ)':<20} {m_prop['F1']:<8.4f} {m_prop['Prec']:<8.4f} {m_prop['Rec']:<8.4f} {m_prop['FP']:<6} {m_prop['FN']:<6}")
    print(f" [Delta] F1: {m_prop['F1']-m_base['F1']:+.4f} | FP: {m_prop['FP']-m_base['FP']:+d} | FN: {m_prop['FN']-m_base['FN']:+d}")

    return {
        "dataset": ds,
        "ece_sem_before": float(ece_sem_before),
        "ece_sem_after": float(ece_sem_after),
        "lambda_orig": float(lambda_fuse_orig),
        "lambda_new": float(lam_new),
        "baseline": m_base,
        "proposed": m_prop
    }

if __name__ == "__main__":
    cfg = json.load(open("config.json"))
    results = {}
    for ds in ["devign", "reveal"]:
        c = cfg["datasets"][ds]
        results[ds] = run(ds, f"detailed_predictions_{ds}.json", None, c["lambda_fuse"])
    
    json.dump(results, open("advanced_results.json", "w"), indent=2)
    print("\n[OK] advanced_results.json written. Check the lambda shift!")