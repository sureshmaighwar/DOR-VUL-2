"""
final_contribution.py (FIXED)
C-SADF / CWDF calibration study for DOR-Vul.
SINGLE source of truth: table numbers AND reliability figures come from the
SAME evaluation partition -> zero figure/table mismatch.
"""
import os, json, math, argparse, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             accuracy_score)

warnings.filterwarnings("ignore")
SEED = 42

# ------------------------- math helpers -------------------------
def prob_to_logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1.0 - p))

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def temperature_scale(p, T):
    return sigmoid(prob_to_logit(p) / T)

def nll(y, q, eps=1e-6):
    q = np.clip(q, eps, 1 - eps)
    return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

def expected_calibration_error(y, p, n_bins=10):
    pred = (p > 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    correct = (pred == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        ece += (m.sum() / len(y)) * abs(correct[m].mean() - conf[m].mean())
    return ece

def reliability_bins(y, p, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    confs, accs = [], []
    for i in range(n_bins):
        m = (p > bins[i]) & (p <= bins[i + 1])
        if m.sum() == 0:
            continue
        confs.append(p[m].mean())
        accs.append(( (p[m] > 0.5).astype(int) == y[m] ).mean())
    return np.array(confs), np.array(accs)

def mcnemar_pvalue(y, pred_a, pred_b):
    b = int(np.sum((pred_a != y) & (pred_b == y)))
    c = int(np.sum((pred_a == y) & (pred_b != y)))
    n = b + c
    if n == 0:
        return b, c, 1.0
    chi2 = (abs(b - c) - 1) ** 2 / n
    p = math.erfc(math.sqrt(chi2 / 2.0))
    return b, c, p

# ------------------------- fitting helpers -------------------------
def fit_temperature(y, p, grid=np.arange(0.5, 6.01, 0.05)):
    best_T, best_loss = 1.0, nll(y, p)
    for T in grid:
        l = nll(y, temperature_scale(p, T))
        if l < best_loss:
            best_loss, best_T = l, T
    return best_T

def tune_threshold(y, fused, grid=np.arange(0.30, 0.80, 0.01)):
    best_t, best_f = 0.5, -1.0
    for t in grid:
        f = f1_score(y, (fused > t).astype(int), zero_division=0)
        if f > best_f:
            best_f, best_t = f, t
    return best_t

def metrics(y, pred):
    return dict(
        F1=round(f1_score(y, pred, zero_division=0), 4),
        Prec=round(precision_score(y, pred, zero_division=0), 4),
        Rec=round(recall_score(y, pred, zero_division=0), 4),
        Acc=round(accuracy_score(y, pred), 4),
        FP=int(np.sum((pred == 1) & (y == 0))),
        FN=int(np.sum((pred == 0) & (y == 1))),
    )

# ------------------------- plotting -------------------------
def plot_reliability(y_ev, p_raw_ev, p_cal_ev, ds, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, p, lab in [(ax1, p_raw_ev, "Baseline (Uncalibrated)"),
                       (ax2, p_cal_ev, "C-SADF (Calibrated)")]:
        c, a = reliability_bins(y_ev, p)
        ax.bar(c, a, width=0.1, edgecolor="black", alpha=0.75, label="Accuracy")
        ax.plot([0, 1], [0, 1], "--", color="red", label="Perfect")
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_ylabel("Fraction of Positives (Accuracy)")
        ax.set_title(f"{lab}\nECE = {expected_calibration_error(y_ev, p):.4f}")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend()
    fig.suptitle(f"Reliability Diagram — {ds.upper()} Semantic Head (eval partition)",
                 fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path

# ------------------------- main study -------------------------
def load(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return (np.array([x["ground_truth"] for x in d]),
            np.array([x["binary_prob"] for x in d]),
            np.array([x["semantic_conf"] for x in d]))

def run(ds, test_path, val_path, lambda_fuse, tau_default, alpha=0.30):
    y_te, b_te, s_te = load(test_path)

    if val_path and os.path.exists(val_path):
        mode = "GOLD"
        y_ca, b_ca, s_ca = load(val_path)
        y_ev, b_ev, s_ev = y_te, b_te, s_te
        print(f"[{ds}] MODE=GOLD  | fit on validation ({len(y_ca)}) -> report on test ({len(y_ev)})")
    else:
        mode = "HELDOUT"
        rng = np.random.RandomState(SEED)
        idx = rng.permutation(len(y_te))
        half = len(y_te) // 2
        ca, ev = idx[:half], idx[half:]  # <--- FIXED: added colon for slicing
        y_ca, b_ca, s_ca = y_te[ca], b_te[ca], s_te[ca]
        y_ev, b_ev, s_ev = y_te[ev], b_te[ev], s_te[ev]
        print(f"[{ds}] MODE=HELDOUT  | fit on cal half ({len(y_ca)}) -> report on eval half ({len(y_ev)})")
        print(f"[{ds}] *** DISCLOSURE: calibration partition drawn from TEST distribution. ***")

    T_bin = fit_temperature(y_ca, b_ca)
    T_sem = fit_temperature(y_ca, s_ca)

    b_cal = temperature_scale(b_ev, T_bin)
    s_cal = temperature_scale(s_ev, T_sem)
    ece_bin_b = expected_calibration_error(y_ev, b_ev)
    ece_sem_b = expected_calibration_error(y_ev, s_ev)
    ece_bin_a = expected_calibration_error(y_ev, b_cal)
    ece_sem_a = expected_calibration_error(y_ev, s_cal)

    thr_base = tune_threshold(y_ca, lambda_fuse * b_ca + (1 - lambda_fuse) * s_ca)
    thr_csadf = tune_threshold(y_ca, lambda_fuse * temperature_scale(b_ca, T_bin)
                                      + (1 - lambda_fuse) * temperature_scale(s_ca, T_sem))

    fused_base = lambda_fuse * b_ev + (1 - lambda_fuse) * s_ev
    pred_base = (fused_base > thr_base).astype(int)

    fused_csadf = lambda_fuse * b_cal + (1 - lambda_fuse) * s_cal
    pred_csadf = (fused_csadf > thr_csadf).astype(int)

    lam_dyn = np.clip(lambda_fuse + alpha * (b_cal - s_cal), 0.10, 0.90)
    fused_cwdf = lam_dyn * b_cal + (1 - lam_dyn) * s_cal
    thr_cwdf = thr_csadf
    pred_cwdf = (fused_cwdf > thr_cwdf).astype(int)

    m_base = metrics(y_ev, pred_base)
    m_csadf = metrics(y_ev, pred_csadf)
    m_cwdf = metrics(y_ev, pred_cwdf)
    b_fix, c_break, p_csadf = mcnemar_pvalue(y_ev, pred_base, pred_csadf)
    _, _, p_cwdf = mcnemar_pvalue(y_ev, pred_base, pred_cwdf)

    fig_path = plot_reliability(y_ev, s_ev, s_cal, ds, f"calibration_plot_{ds}.png")

    print("\n" + "=" * 70)
    print(f" DATASET: {ds.upper()}  (mode={mode}, eval N={len(y_ev)})")
    print(f" T_bin={T_bin:.2f}  T_sem={T_sem:.2f}")
    print(f" ECE_sem : {ece_sem_b:.4f} -> {ece_sem_a:.4f}  ({100*(ece_sem_b-ece_sem_a)/max(ece_sem_b,1e-9):.1f}% reduction)")
    print(f" ECE_bin : {ece_bin_b:.4f} -> {ece_bin_a:.4f}")
    print("-" * 70)
    for tag, m in [("Baseline SADF", m_base), ("C-SADF (ours)", m_csadf), ("CWDF (ours)", m_cwdf)]:
        print(f" {tag:<16} F1={m['F1']:.4f} Prec={m['Prec']:.4f} Rec={m['Rec']:.4f} "
              f"Acc={m['Acc']:.4f} FP={m['FP']} FN={m['FN']}")
    print("-" * 70)
    print(f" McNemar C-SADF vs Baseline : fixes={b_fix} breaks={c_break} p={p_csadf:.4f} "
          f"({'SIGNIFICANT' if p_csadf<0.05 else 'NOT significant -> report as maintained'})")
    print(f" McNemar CWDF   vs Baseline : p={p_cwdf:.4f}")
    print(f" [figure] {fig_path}")

    return dict(dataset=ds, mode=mode, eval_N=int(len(y_ev)),
                T_bin=float(T_bin), T_sem=float(T_sem),
                ece_sem_before=float(ece_sem_b), ece_sem_after=float(ece_sem_a),
                ece_bin_before=float(ece_bin_b), ece_bin_after=float(ece_bin_a),
                baseline=m_base, csadf=m_csadf, cwdf=m_cwdf,
                mcnemar_csadf=dict(b=b_fix, c=c_break, p=float(p_csadf)),
                mcnemar_cwdf=dict(p=float(p_cwdf)),
                fig=fig_path)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--devign_test", default="detailed_predictions_devign.json")
    ap.add_argument("--reveal_test", default="detailed_predictions_reveal.json")
    ap.add_argument("--devign_val", default="detailed_predictions_devign_val.json")
    ap.add_argument("--reveal_val", default="detailed_predictions_reveal_val.json")
    ap.add_argument("--alpha", type=float, default=0.30)
    args = ap.parse_args()

    cfg = json.load(open("config.json"))
    out = {}
    for ds, tp, vp in [("devign", args.devign_test, args.devign_val),
                       ("reveal", args.reveal_test, args.reveal_val)]:
        c = cfg["datasets"][ds]
        out[ds] = run(ds, tp, vp, c["lambda_fuse"], c["optimal_threshold"], args.alpha)

    json.dump(out, open("contribution_results.json", "w"), indent=2)
    print("\n[OK] contribution_results.json written -> paste these EXACT numbers into LaTeX.")
    print("[OK] calibration_plot_devign.png / calibration_plot_reveal.png match the table.")