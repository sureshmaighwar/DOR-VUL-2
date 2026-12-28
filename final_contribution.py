"""
final_contribution_v2.py — Single Source of Truth for C-SADF Study
Fixes all audit issues:
  1. Properly separates Temperature Scaling and Platt Scaling
  2. No array mismatch (calibration labels match calibration probabilities)
  3. Reads from results/, writes to results/ and figures/
  4. Reports exact thresholds used
  5. Consistent ECE/binning definition
"""
import os, json, math, argparse, warnings
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
SEED = 42

# ===================== MATH HELPERS =====================
def prob_to_logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1.0 - p))

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def temperature_scale(p, T):
    return sigmoid(prob_to_logit(p) / T)

def platt_scale_params(y_cal, p_cal):
    """Fit Platt Scaling (A, B) on calibration set."""
    z_cal = prob_to_logit(p_cal)
    def nll(params):
        A, B = params
        p = sigmoid(A * z_cal + B)
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -np.mean(y_cal * np.log(p) + (1 - y_cal) * np.log(1 - p))
    res = minimize(nll, x0=[1.0, 0.0], method='L-BFGS-B')
    return res.x[0], res.x[1]

def apply_platt(p, A, B):
    return sigmoid(A * prob_to_logit(p) + B)

# ===================== CONSISTENT ECE (positive-class calibration) =====================
def expected_calibration_error(y, p, n_bins=10):
    """ECE for positive-class: bin by p, compare mean(p) vs mean(y)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p > bins[i]) & (p <= bins[i + 1])
        if m.sum() == 0:
            continue
        ece += (m.sum() / len(y)) * abs(y[m].mean() - p[m].mean())
    return ece

def reliability_bins(y, p, n_bins=10):
    """Same binning as ECE: bin by p, return (mean_p, mean_y)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    confs, accs = [], []
    for i in range(n_bins):
        m = (p > bins[i]) & (p <= bins[i + 1])
        if m.sum() == 0:
            continue
        confs.append(p[m].mean())
        accs.append(y[m].mean())
    return np.array(confs), np.array(accs)

# ===================== METRICS & STATISTICS =====================
def mcnemar_pvalue(y, pred_a, pred_b):
    b = int(np.sum((pred_a != y) & (pred_b == y)))
    c = int(np.sum((pred_a == y) & (pred_b != y)))
    n = b + c
    if n == 0:
        return b, c, 1.0
    chi2 = (abs(b - c) - 1) ** 2 / n
    p = math.erfc(math.sqrt(chi2 / 2.0))
    return b, c, p

def metrics(y, pred):
    return {
        "F1": round(f1_score(y, pred, zero_division=0), 4),
        "Prec": round(precision_score(y, pred, zero_division=0), 4),
        "Rec": round(recall_score(y, pred, zero_division=0), 4),
        "Acc": round(accuracy_score(y, pred), 4),
        "FP": int(np.sum((pred == 1) & (y == 0))),
        "FN": int(np.sum((pred == 0) & (y == 1))),
    }

def tune_threshold(y, fused, grid=None):
    if grid is None:
        grid = np.arange(0.05, 0.95, 0.01)
    best_t, best_f = 0.5, -1.0
    for t in grid:
        f = f1_score(y, (fused > t).astype(int), zero_division=0)
        if f > best_f:
            best_f, best_t = f, t
    return best_t

# ===================== PLOTTING =====================
def plot_reliability(y_ev, p_raw_ev, p_temp_ev, p_platt_ev, ds, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, p, lab in [(axes[0], p_raw_ev, "Baseline"),
                       (axes[1], p_temp_ev, "Temperature Scaling"),
                       (axes[2], p_platt_ev, "Platt Scaling")]:
        c, a = reliability_bins(y_ev, p)
        ax.bar(c, a, width=0.1, edgecolor="black", alpha=0.75)
        ax.plot([0, 1], [0, 1], "--", color="red", linewidth=1.5)
        ax.set_title(f"{lab}\nECE = {expected_calibration_error(y_ev, p):.4f}")
        ax.set_xlabel("Mean Predicted Probability"); ax.set_ylabel("Empirical Positive Rate")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.suptitle(f"Reliability Diagrams — {ds.upper()} Semantic Head", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path

# ===================== MAIN STUDY =====================
def load(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return (np.array([x["ground_truth"] for x in d]),
            np.array([x["binary_prob"] for x in d]),
            np.array([x["semantic_conf"] for x in d]))

def run(ds, test_path, lambda_fuse, tau_default, alpha=0.30):
    y_te, b_te, s_te = load(test_path)

    # 50/50 held-out split
    rng = np.random.RandomState(SEED)
    idx = rng.permutation(len(y_te)); half = len(y_te) // 2
    ca, ev = idx[:half], idx[half:]
    y_ca, b_ca, s_ca = y_te[ca], b_te[ca], s_te[ca]
    y_ev, b_ev, s_ev = y_te[ev], b_te[ev], s_te[ev]

    print(f"\n{'='*70}")
    print(f" DATASET: {ds.upper()} (eval N={len(y_ev)}, cal N={len(y_ca)})")
    print(f"{'='*70}")

    # ---- Fit calibration on CALIBRATION partition ----
    T_bin = None
    for T in np.arange(0.5, 6.01, 0.05):
        loss = -np.mean(y_ca * np.log(temperature_scale(b_ca, T) + 1e-6) +
                        (1 - y_ca) * np.log(1 - temperature_scale(b_ca, T) + 1e-6))
        if T == 0.5 or loss < best_loss_bin:
            best_loss_bin, T_bin = loss, T

    T_sem = None
    for T in np.arange(0.5, 6.01, 0.05):
        loss = -np.mean(y_ca * np.log(temperature_scale(s_ca, T) + 1e-6) +
                        (1 - y_ca) * np.log(1 - temperature_scale(s_ca, T) + 1e-6))
        if T == 0.5 or loss < best_loss_sem:
            best_loss_sem, T_sem = loss, T

    A_bin, B_bin = platt_scale_params(y_ca, b_ca)
    A_sem, B_sem = platt_scale_params(y_ca, s_ca)

    # ---- Apply calibration to EVALUATION partition ----
    b_temp_ev = temperature_scale(b_ev, T_bin)
    s_temp_ev = temperature_scale(s_ev, T_sem)
    b_platt_ev = apply_platt(b_ev, A_bin, B_bin)
    s_platt_ev = apply_platt(s_ev, A_sem, B_sem)

    # ---- Also compute calibration-set calibrated probs for tuning ----
    b_temp_ca = temperature_scale(b_ca, T_bin)
    s_temp_ca = temperature_scale(s_ca, T_sem)
    b_platt_ca = apply_platt(b_ca, A_bin, B_bin)
    s_platt_ca = apply_platt(s_ca, A_sem, B_sem)

    # ---- ECE on evaluation partition ----
    ece = {
        "bin_base": expected_calibration_error(y_ev, b_ev),
        "sem_base": expected_calibration_error(y_ev, s_ev),
        "bin_temp": expected_calibration_error(y_ev, b_temp_ev),
        "sem_temp": expected_calibration_error(y_ev, s_temp_ev),
        "bin_platt": expected_calibration_error(y_ev, b_platt_ev),
        "sem_platt": expected_calibration_error(y_ev, s_platt_ev),
    }
    print(f" ECE_bin : base={ece['bin_base']:.4f} temp={ece['bin_temp']:.4f} platt={ece['bin_platt']:.4f}")
    print(f" ECE_sem : base={ece['sem_base']:.4f} temp={ece['sem_temp']:.4f} platt={ece['sem_platt']:.4f}")

    # ---- Tune thresholds on CALIBRATION partition (correct labels + correct probs) ----
    # Baseline: raw probs on calibration set
    fused_base_ca = lambda_fuse * b_ca + (1 - lambda_fuse) * s_ca
    thr_base = tune_threshold(y_ca, fused_base_ca)

    # Temperature Scaling: calibrated probs on calibration set
    fused_temp_ca = lambda_fuse * b_temp_ca + (1 - lambda_fuse) * s_temp_ca
    thr_temp = tune_threshold(y_ca, fused_temp_ca)

    # Platt Scaling: calibrated probs on calibration set
    fused_platt_ca = lambda_fuse * b_platt_ca + (1 - lambda_fuse) * s_platt_ca
    thr_platt = tune_threshold(y_ca, fused_platt_ca)

    print(f" Thresholds (tuned on cal): base={thr_base:.2f} temp={thr_temp:.2f} platt={thr_platt:.2f} (paper tau={tau_default})")

    # ---- Evaluate on EVALUATION partition ----
    pred_base = (lambda_fuse * b_ev + (1 - lambda_fuse) * s_ev > thr_base).astype(int)
    pred_temp = (lambda_fuse * b_temp_ev + (1 - lambda_fuse) * s_temp_ev > thr_temp).astype(int)
    pred_platt = (lambda_fuse * b_platt_ev + (1 - lambda_fuse) * s_platt_ev > thr_platt).astype(int)

    # CWDF (dynamic lambda) on Platt-calibrated probs
    lam_dyn = np.clip(lambda_fuse + alpha * (b_platt_ev - s_platt_ev), 0.10, 0.90)
    fused_cwdf = lam_dyn * b_platt_ev + (1 - lam_dyn) * s_platt_ev
    pred_cwdf = (fused_cwdf > thr_platt).astype(int)

    m_base = metrics(y_ev, pred_base)
    m_temp = metrics(y_ev, pred_temp)
    m_platt = metrics(y_ev, pred_platt)
    m_cwdf = metrics(y_ev, pred_cwdf)

    b_t, c_t, p_t = mcnemar_pvalue(y_ev, pred_base, pred_temp)
    b_p, c_p, p_p = mcnemar_pvalue(y_ev, pred_base, pred_platt)
    _, _, p_c = mcnemar_pvalue(y_ev, pred_base, pred_cwdf)

    print(f"\n {'Method':<22} {'F1':<8} {'Prec':<8} {'Rec':<8} {'FP':<6} {'FN':<6}")
    print(f" {'Baseline SADF':<22} {m_base['F1']:<8.4f} {m_base['Prec']:<8.4f} {m_base['Rec']:<8.4f} {m_base['FP']:<6} {m_base['FN']:<6}")
    print(f" {'C-SADF (Temp)':<22} {m_temp['F1']:<8.4f} {m_temp['Prec']:<8.4f} {m_temp['Rec']:<8.4f} {m_temp['FP']:<6} {m_temp['FN']:<6}")
    print(f" {'C-SADF (Platt)':<22} {m_platt['F1']:<8.4f} {m_platt['Prec']:<8.4f} {m_platt['Rec']:<8.4f} {m_platt['FP']:<6} {m_platt['FN']:<6}")
    print(f" {'CWDF (Platt+dyn λ)':<22} {m_cwdf['F1']:<8.4f} {m_cwdf['Prec']:<8.4f} {m_cwdf['Rec']:<8.4f} {m_cwdf['FP']:<6} {m_cwdf['FN']:<6}")
    print(f"\n McNemar Temp  vs Baseline: b={b_t}, c={c_t}, p={p_t:.4f}")
    print(f" McNemar Platt vs Baseline: b={b_p}, c={c_p}, p={p_p:.4f}")
    print(f" McNemar CWDF  vs Baseline: p={p_c:.4f}")

    # ---- Plot ----
    fig_path = plot_reliability(y_ev, s_ev, s_temp_ev, s_platt_ev, ds,
                                os.path.join("figures", f"calibration_plot_{ds}.png"))

    return {
        "dataset": ds, "mode": "HELDOUT", "eval_N": int(len(y_ev)), "cal_N": int(len(y_ca)),
        "lambda_fuse": float(lambda_fuse), "tau_paper": float(tau_default),
        "thresholds": {"base": float(thr_base), "temp": float(thr_temp), "platt": float(thr_platt)},
        "T_bin": float(T_bin), "T_sem": float(T_sem),
        "platt_params": {"A_bin": float(A_bin), "B_bin": float(B_bin),
                         "A_sem": float(A_sem), "B_sem": float(B_sem)},
        "ece": {k: float(v) for k, v in ece.items()},
        "baseline": m_base, "temp": m_temp, "platt": m_platt, "cwdf": m_cwdf,
        "mcnemar_temp": {"b": b_t, "c": c_t, "p": float(p_t)},
        "mcnemar_platt": {"b": b_p, "c": c_p, "p": float(p_p)},
        "mcnemar_cwdf": {"p": float(p_c)},
        "fig": fig_path,
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--devign_test", default=os.path.join("results", "detailed_predictions_devign.json"))
    ap.add_argument("--reveal_test", default=os.path.join("results", "detailed_predictions_reveal.json"))
    ap.add_argument("--alpha", type=float, default=0.30)
    args = ap.parse_args()

    os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)

    cfg = json.load(open("config.json"))
    out = {}
    for ds, tp in [("devign", args.devign_test), ("reveal", args.reveal_test)]:
        c = cfg["datasets"][ds]
        out[ds] = run(ds, tp, c["lambda_fuse"], c["optimal_threshold"], args.alpha)

    json.dump(out, open(os.path.join("results", "contribution_results_v2.json"), "w"), indent=2)
    print(f"\n[OK] results/contribution_results_v2.json written")
    print(f"[OK] figures/calibration_plot_*.png written (3-panel: Baseline / Temp / Platt)")