"""
final_contribution.py — Journal-Ready Calibration & Triage Audit for DOR-Vul (C-SADF)
Implements:
  1. 10-seed StratifiedShuffleSplit (50/50) evaluation with mean +/- std & paired tests
  2. Expanded post-hoc calibration benchmark:
     - Uncalibrated Baseline
     - Temperature Scaling (post-max)
     - Platt Scaling (post-max)
     - Isotonic Regression
     - Beta Calibration
     - Pre-Max Temperature Scaling (on raw cwe_logits)
     - Pre-Max Platt Scaling (on raw cwe_logits)
  3. Inner 5-fold StratifiedKFold CV for 2D (lambda*, tau*) fusion re-tuning
  4. Proper scoring rules (Brier Score, NLL) & Selective Prediction (Risk-Coverage)
"""
import os, json, math, argparse, warnings
import numpy as np
from scipy.optimize import minimize
from scipy.stats import wilcoxon, ttest_rel
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    brier_score_loss, log_loss
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
SEEDS = list(range(42, 52))  # 10 fixed seeds: 42..51

# ===================== MATH & CALIBRATION HELPERS =====================
def prob_to_logit(p, eps=1e-6):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))

def sigmoid(z):
    z = np.clip(z, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-z))

def fit_temperature(y_cal, p_cal):
    best_T, best_loss = 1.0, float("inf")
    z_cal = prob_to_logit(p_cal)
    for T in np.arange(0.5, 6.01, 0.05):
        p = np.clip(sigmoid(z_cal / T), 1e-6, 1.0 - 1e-6)
        loss = -np.mean(y_cal * np.log(p) + (1 - y_cal) * np.log(1 - p))
        if loss < best_loss:
            best_loss, best_T = loss, float(T)
    return best_T

def apply_temperature(p, T):
    return sigmoid(prob_to_logit(p) / T)

def fit_platt(y_cal, p_cal):
    z_cal = prob_to_logit(p_cal)
    def nll(params):
        A, B = params
        p = np.clip(sigmoid(A * z_cal + B), 1e-6, 1.0 - 1e-6)
        return -np.mean(y_cal * np.log(p) + (1 - y_cal) * np.log(1 - p))
    res = minimize(nll, x0=[1.0, 0.0], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])

def apply_platt(p, A, B):
    return sigmoid(A * prob_to_logit(p) + B)

def fit_isotonic(y_cal, p_cal):
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p_cal, y_cal)
    return iso

def fit_beta(y_cal, p_cal):
    p_clip = np.clip(p_cal, 1e-6, 1.0 - 1e-6)
    X = np.column_stack([np.log(p_clip), -np.log(1.0 - p_clip)])
    clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    clf.fit(X, y_cal)
    return clf

def apply_beta(p, clf):
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    X = np.column_stack([np.log(p_clip), -np.log(1.0 - p_clip)])
    return clf.predict_proba(X)[:, 1]

def fit_premax_vector_platt(y_cal, logits_cal):
    """Fit per-class (A_c, B_c) BEFORE max_c(sigmoid(A_c * z_c + B_c))."""
    n_classes = logits_cal.shape[1]
    def nll(params):
        A = params[:n_classes]
        B = params[n_classes:]
        p = np.max(sigmoid(logits_cal * A + B), axis=1)
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return -np.mean(y_cal * np.log(p) + (1 - y_cal) * np.log(1 - p))
    x0 = np.concatenate([np.ones(n_classes), np.zeros(n_classes)])
    res = minimize(nll, x0=x0, method="L-BFGS-B", options={"maxiter": 100})
    return res.x[:n_classes], res.x[n_classes:]

def apply_premax_vector_platt(logits, A, B):
    return np.max(sigmoid(logits * A + B), axis=1)

# ===================== METRICS & SCORING RULES =====================
def expected_calibration_error(y, p, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p > bins[i]) & (p <= bins[i + 1])
        if m.sum() == 0:
            continue
        ece += (m.sum() / len(y)) * abs(y[m].mean() - p[m].mean())
    return float(ece)

def reliability_bins(y, p, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    confs, accs = [], []
    for i in range(n_bins):
        m = (p > bins[i]) & (p <= bins[i + 1])
        if m.sum() == 0:
            continue
        confs.append(p[m].mean())
        accs.append(y[m].mean())
    return np.array(confs), np.array(accs)

def proper_scores(y, p):
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return {
        "ECE": expected_calibration_error(y, p_clip),
        "Brier": float(brier_score_loss(y, p_clip)),
        "NLL": float(log_loss(y, p_clip, labels=[0, 1])),
    }

def mcnemar_pvalue(y, pred_a, pred_b):
    b = int(np.sum((pred_a != y) & (pred_b == y)))
    c = int(np.sum((pred_a == y) & (pred_b != y)))
    n = b + c
    if n == 0:
        return b, c, 1.0
    chi2 = (abs(b - c) - 1) ** 2 / n
    p = math.erfc(math.sqrt(chi2 / 2.0))
    return b, c, float(p)

def det_metrics(y, pred):
    return {
        "F1": float(f1_score(y, pred, zero_division=0)),
        "Prec": float(precision_score(y, pred, zero_division=0)),
        "Rec": float(recall_score(y, pred, zero_division=0)),
        "Acc": float(accuracy_score(y, pred)),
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
            best_f, best_t = f, float(t)
    return best_t

def paired_test(vals_a, vals_b):
    diffs = np.array(vals_a) - np.array(vals_b)
    if np.allclose(diffs, 0.0):
        return {"wilcoxon_p": 1.0, "ttest_p": 1.0}
    try:
        _, w_p = wilcoxon(vals_a, vals_b)
    except Exception:
        w_p = 1.0
    try:
        _, t_p = ttest_rel(vals_a, vals_b)
        if np.isnan(t_p):
            t_p = 1.0
    except Exception:
        t_p = 1.0
    return {"wilcoxon_p": float(w_p), "ttest_p": float(t_p)}

# ===================== SELECTIVE PREDICTION (RISK-COVERAGE) =====================
def risk_coverage_curve(y, fused, tau, coverages=None):
    if coverages is None:
        coverages = np.round(np.arange(0.20, 1.01, 0.10), 2)
    conf = np.maximum(fused, 1.0 - fused)
    order = np.argsort(-conf)
    y_ord = y[order]
    pred_ord = (fused[order] > tau).astype(int)
    n = len(y)
    out = {}
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        yk, pk = y_ord[:k], pred_ord[:k]
        out[str(cov)] = {
            "risk": float(1.0 - accuracy_score(yk, pk)),
            "prec": float(precision_score(yk, pk, zero_division=0)),
            "rec": float(recall_score(yk, pk, zero_division=0)),
        }
    return out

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
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Empirical Positive Rate")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    fig.suptitle(f"Reliability Diagrams — {ds.upper()} Semantic Head (Seed 42)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path

def plot_risk_coverage(rc_summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    covs = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    styles = [
        ("Baseline SADF", "o--", "#d62728"),
        ("C-SADF (Platt)", "s-", "#1f77b4"),
        ("Isotonic Regression", "^-.", "#2ca02c"),
    ]
    for ax, ds in zip(axes, ["devign", "reveal"]):
        for m_name, fmt, col in styles:
            means = [rc_summary[ds][m_name][str(c)]["risk_mean"] for c in covs]
            stds = [rc_summary[ds][m_name][str(c)]["risk_std"] for c in covs]
            ax.errorbar(covs, means, yerr=stds, fmt=fmt, color=col, capsize=3, label=m_name, linewidth=1.8)
        ax.set_title(f"{ds.upper()} — Selective Risk vs. Coverage")
        ax.set_xlabel("Coverage (Fraction Auto-Decided)")
        ax.set_ylabel("Selective Risk (Error Rate)")
        ax.set_xlim(0.18, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    fig.suptitle("CI/CD Triage: Selective Prediction (10-Seed Mean ± Std)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path

# ===================== DATA & INNER CV LAMBDA TUNING =====================
def load(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return (
        np.array([x["ground_truth"] for x in d]),
        np.array([x["binary_prob"] for x in d]),
        np.array([x["semantic_conf"] for x in d]),
        np.array([x["cwe_logits"] for x in d], dtype=float),
    )

def tune_lambda_oof(y_ca, b_ca, s_ca, seed):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_b = np.zeros_like(b_ca)
    oof_s = np.zeros_like(s_ca)
    for tr, va in skf.split(b_ca, y_ca):
        Ab, Bb = fit_platt(y_ca[tr], b_ca[tr])
        As, Bs = fit_platt(y_ca[tr], s_ca[tr])
        oof_b[va] = apply_platt(b_ca[va], Ab, Bb)
        oof_s[va] = apply_platt(s_ca[va], As, Bs)
    best_lam, best_tau, best_f1 = 0.5, 0.5, -1.0
    for lam in np.round(np.arange(0.10, 0.96, 0.05), 2):
        fused = lam * oof_b + (1.0 - lam) * oof_s
        tau = tune_threshold(y_ca, fused)
        f1 = f1_score(y_ca, (fused > tau).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_lam, best_tau = f1, float(lam), float(tau)
    return best_lam, best_tau

# ===================== MAIN STUDY =====================
METHODS = [
    "Baseline SADF",
    "C-SADF (Temp)",
    "C-SADF (Platt)",
    "Isotonic Regression",
    "Beta Calibration",
    "Pre-Max Vector Platt",
    "Platt + Tuned Lambda",
]

def run_dataset(ds, test_path, lambda_fuse):
    y_all, b_all, s_all, logits_all = load(test_path)
    per_seed = {m: [] for m in METHODS}
    rc_per_seed = {m: [] for m in ["Baseline SADF", "C-SADF (Platt)", "Isotonic Regression"]}
    tuned_lambdas = []
    rep_mcnemar = {}

    print(f"\n{'='*78}")
    print(f" DATASET: {ds.upper()} (Total N={len(y_all)}, Pos={int(y_all.sum())}, 10-Seed 50/50 Stratified)")
    print(f"{'='*78}")

    for seed in SEEDS:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
        ca, ev = next(sss.split(b_all, y_all))
        y_ca, b_ca, s_ca, l_ca = y_all[ca], b_all[ca], s_all[ca], logits_all[ca]
        y_ev, b_ev, s_ev, l_ev = y_all[ev], b_all[ev], s_all[ev], logits_all[ev]

        # Fit calibrators on calibration split
        T_bin = fit_temperature(y_ca, b_ca)
        T_sem = fit_temperature(y_ca, s_ca)
        Ab, Bb = fit_platt(y_ca, b_ca)
        As, Bs = fit_platt(y_ca, s_ca)
        iso_b = fit_isotonic(y_ca, b_ca)
        iso_s = fit_isotonic(y_ca, s_ca)
        beta_b = fit_beta(y_ca, b_ca)
        beta_s = fit_beta(y_ca, s_ca)
        Ap_vec, Bp_vec = fit_premax_vector_platt(y_ca, l_ca)

        # Calibrated probabilities on cal & eval
        cal_probs = {
            "Baseline SADF": (b_ca, s_ca, lambda_fuse),
            "C-SADF (Temp)": (apply_temperature(b_ca, T_bin), apply_temperature(s_ca, T_sem), lambda_fuse),
            "C-SADF (Platt)": (apply_platt(b_ca, Ab, Bb), apply_platt(s_ca, As, Bs), lambda_fuse),
            "Isotonic Regression": (iso_b.predict(b_ca), iso_s.predict(s_ca), lambda_fuse),
            "Beta Calibration": (apply_beta(b_ca, beta_b), apply_beta(s_ca, beta_s), lambda_fuse),
            "Pre-Max Vector Platt": (apply_platt(b_ca, Ab, Bb), apply_premax_vector_platt(l_ca, Ap_vec, Bp_vec), lambda_fuse),
        }
        ev_probs = {
            "Baseline SADF": (b_ev, s_ev, lambda_fuse),
            "C-SADF (Temp)": (apply_temperature(b_ev, T_bin), apply_temperature(s_ev, T_sem), lambda_fuse),
            "C-SADF (Platt)": (apply_platt(b_ev, Ab, Bb), apply_platt(s_ev, As, Bs), lambda_fuse),
            "Isotonic Regression": (iso_b.predict(b_ev), iso_s.predict(s_ev), lambda_fuse),
            "Beta Calibration": (apply_beta(b_ev, beta_b), apply_beta(s_ev, beta_s), lambda_fuse),
            "Pre-Max Vector Platt": (apply_platt(b_ev, Ab, Bb), apply_premax_vector_platt(l_ev, Ap_vec, Bp_vec), lambda_fuse),
        }

        # Inner 5-fold CV lambda tuning for Platt
        lam_star, tau_star = tune_lambda_oof(y_ca, b_ca, s_ca, seed)
        tuned_lambdas.append(lam_star)
        ev_probs["Platt + Tuned Lambda"] = (
            apply_platt(b_ev, Ab, Bb), apply_platt(s_ev, As, Bs), lam_star
        )

        # Evaluate each method
        seed_preds = {}
        for m in METHODS:
            be, se, lam = ev_probs[m]
            fused_ev = lam * be + (1.0 - lam) * se
            if m == "Platt + Tuned Lambda":
                tau = tau_star
            else:
                bc, sc, _ = cal_probs[m]
                fused_ca = lam * bc + (1.0 - lam) * sc
                tau = tune_threshold(y_ca, fused_ca)

            pred_ev = (fused_ev > tau).astype(int)
            seed_preds[m] = pred_ev

            dm = det_metrics(y_ev, pred_ev)
            sb = proper_scores(y_ev, be)
            ss = proper_scores(y_ev, se)
            sf = proper_scores(y_ev, fused_ev)

            per_seed[m].append({
                "F1": dm["F1"], "Prec": dm["Prec"], "Rec": dm["Rec"], "Acc": dm["Acc"],
                "FP": dm["FP"], "FN": dm["FN"], "tau": tau,
                "ECE_bin": sb["ECE"], "Brier_bin": sb["Brier"], "NLL_bin": sb["NLL"],
                "ECE_sem": ss["ECE"], "Brier_sem": ss["Brier"], "NLL_sem": ss["NLL"],
                "ECE_fused": sf["ECE"], "Brier_fused": sf["Brier"], "NLL_fused": sf["NLL"],
            })

            if m in rc_per_seed:
                rc_per_seed[m].append(risk_coverage_curve(y_ev, fused_ev, tau))

        # Representative split (seed 42): save reliability plot & McNemar vs Baseline
        if seed == 42:
            os.makedirs("figures", exist_ok=True)
            plot_reliability(
                y_ev, s_ev, ev_probs["C-SADF (Temp)"][1], ev_probs["C-SADF (Platt)"][1],
                ds, f"figures/calibration_plot_{ds}.png"
            )
            base_pred = seed_preds["Baseline SADF"]
            for m in METHODS[1:]:
                b_mc, c_mc, p_mc = mcnemar_pvalue(y_ev, base_pred, seed_preds[m])
                rep_mcnemar[m] = {"b": b_mc, "c": c_mc, "p": p_mc}

    # Aggregate mean +/- std & paired tests
    summary = {}
    base_f1s = [x["F1"] for x in per_seed["Baseline SADF"]]
    base_eces = [x["ECE_sem"] for x in per_seed["Baseline SADF"]]

    print(f"\n {'Method':<22} {'F1 (mean±std)':<16} {'ECE_sem':<15} {'Brier_sem':<15} {'NLL_sem':<15} {'tau':<12}")
    print(f" {'-'*95}")
    for m in METHODS:
        keys = per_seed[m][0].keys()
        agg = {}
        for k in keys:
            vals = [x[k] for x in per_seed[m]]
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{k}_std"] = round(float(np.std(vals, ddof=1)), 4)
        if m != "Baseline SADF":
            agg["paired_F1_vs_base"] = paired_test([x["F1"] for x in per_seed[m]], base_f1s)
            agg["paired_ECE_sem_vs_base"] = paired_test([x["ECE_sem"] for x in per_seed[m]], base_eces)
            agg["mcnemar_seed42"] = rep_mcnemar[m]
        summary[m] = agg
        print(
            f" {m:<22} "
            f"{agg['F1_mean']:.4f}±{agg['F1_std']:.4f}  "
            f"{agg['ECE_sem_mean']:.4f}±{agg['ECE_sem_std']:.4f} "
            f"{agg['Brier_sem_mean']:.4f}±{agg['Brier_sem_std']:.4f} "
            f"{agg['NLL_sem_mean']:.4f}±{agg['NLL_sem_std']:.4f} "
            f"{agg['tau_mean']:.2f}±{agg['tau_std']:.2f}"
        )

    print(f"\n Tuned lambda* (5-fold CV): {np.mean(tuned_lambdas):.3f} ± {np.std(tuned_lambdas, ddof=1):.3f} (paper={lambda_fuse})")

    print(f"\n [Paired Statistical Tests vs Baseline (10 seeds) & McNemar (Seed 42)]")
    print(f" {'Method':<22} {'Wilcoxon F1 p':<15} {'Wilcoxon ECE p':<16} {'McNemar Seed42 p':<16}")
    print(f" {'-'*70}")
    for m in METHODS[1:]:
        wf = summary[m]["paired_F1_vs_base"]["wilcoxon_p"]
        we = summary[m]["paired_ECE_sem_vs_base"]["wilcoxon_p"]
        mc = summary[m]["mcnemar_seed42"]["p"]
        print(f" {m:<22} {wf:<15.4f} {we:<16.4f} {mc:<16.4f}")

    print(f"\n [Proper Scoring Rules: Binary & Fused Heads (10-Seed Mean)]")
    print(f" {'Method':<22} {'ECE_bin':<10} {'Brier_bin':<10} {'NLL_bin':<10} {'ECE_fus':<10} {'Brier_fus':<10} {'NLL_fus':<10}")
    print(f" {'-'*84}")
    for m in METHODS:
        s = summary[m]
        print(
            f" {m:<22} {s['ECE_bin_mean']:<10.4f} {s['Brier_bin_mean']:<10.4f} {s['NLL_bin_mean']:<10.4f} "
            f"{s['ECE_fused_mean']:<10.4f} {s['Brier_fused_mean']:<10.4f} {s['NLL_fused_mean']:<10.4f}"
        )

    # Aggregate Risk-Coverage
    rc_summary = {}
    covs = list(rc_per_seed["Baseline SADF"][0].keys())
    for m, runs in rc_per_seed.items():
        rc_summary[m] = {}
        for c in covs:
            rc_summary[m][c] = {
                "risk_mean": round(float(np.mean([r[c]["risk"] for r in runs])), 4),
                "risk_std": round(float(np.std([r[c]["risk"] for r in runs], ddof=1)), 4),
                "prec_mean": round(float(np.mean([r[c]["prec"] for r in runs])), 4),
                "rec_mean": round(float(np.mean([r[c]["rec"] for r in runs])), 4),
            }

    print(f"\n [Selective Prediction / Risk-Coverage Table (10-Seed Mean)]")
    print(f" {'Cov':<6} {'Base Risk':<11} {'Platt Risk':<11} {'Iso Risk':<11} {'Base Prec':<11} {'Platt Prec':<11}")
    print(f" {'-'*65}")
    for c in ["0.2", "0.4", "0.6", "0.8", "1.0"]:
        rb = rc_summary["Baseline SADF"][c]
        rp = rc_summary["C-SADF (Platt)"][c]
        ri = rc_summary["Isotonic Regression"][c]
        print(f" {float(c)*100:4.0f}%  {rb['risk_mean']:<11.4f} {rp['risk_mean']:<11.4f} {ri['risk_mean']:<11.4f} {rb['prec_mean']:<11.4f} {rp['prec_mean']:<11.4f}")

    return {
        "methods": summary,
        "tuned_lambda_mean": round(float(np.mean(tuned_lambdas)), 4),
        "tuned_lambda_std": round(float(np.std(tuned_lambdas, ddof=1)), 4),
        "risk_coverage": rc_summary,
        "fig": f"figures/calibration_plot_{ds}.png",
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devign_test", default="results/detailed_predictions_devign.json")
    ap.add_argument("--reveal_test", default="results/detailed_predictions_reveal.json")
    args = ap.parse_args()

    out = {
        "devign": run_dataset("devign", args.devign_test, 0.65),
        "reveal": run_dataset("reveal", args.reveal_test, 0.90),
    }

    rc_fig = plot_risk_coverage(
        {"devign": out["devign"]["risk_coverage"], "reveal": out["reveal"]["risk_coverage"]},
        "figures/risk_coverage_comparison.png",
    )
    out["risk_coverage_fig"] = rc_fig

    os.makedirs("results", exist_ok=True)
    with open("results/contribution_results_v2.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n[OK] results/contribution_results_v2.json written")
    print("[OK] figures/calibration_plot_*.png and figures/risk_coverage_comparison.png written")

if __name__ == "__main__":
    main()
