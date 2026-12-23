# C-SADF: Auditing and Calibrating Head Dissonance in DOR-Vul

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue?logo=python)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Paper](https://img.shields.io/badge/Paper-Result_Report-red?logo=arxiv)](Result_Report.pdf)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.neucom.2026.135164-blue?logo=elsevier)](https://doi.org/10.1016/j.neucom.2026.135164)

> **A Trustworthiness Study of DOR-Vul** — Empirical calibration audit of the Semantic-Aware Decision Fusion (SADF) mechanism in distilled vulnerability detectors.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Key Contributions](#key-contributions)
- [Results Summary](#results-summary)
- [Repository Structure](#repository-structure)
- [Setup Guide](#setup-guide)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Download Pre-trained Weights](#download-pre-trained-weights)
- [Reproduction Steps](#reproduction-steps)
  - [Step 1: Baseline Reproduction](#step-1-baseline-reproduction)
  - [Step 2: Calibration Study (Temperature + CWDF)](#step-2-calibration-study-temperature--cwdf)
  - [Step 3: Platt Scaling + λ Re-tuning](#step-3-platt-scaling--λ-re-tuning)
- [Expected Output](#expected-output)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

---

## Overview

[DOR-Vul](https://github.com/csmuni/DOR-Vul) (Vafaei Moghadam & Giveki, *Neurocomputing* 2027) recently reported state-of-the-art vulnerability detection by distilling LLM reasoning into a compact CodeT5+ student. However, the original paper acknowledges a qualitative limitation—**head dissonance**—without quantifying its probabilistic root cause.

This repository reproduces DOR-Vul's inference pipeline and conducts the **first empirical calibration audit** of its multi-head architecture. We demonstrate that the semantic (CWE) head is **severely miscalibrated** (ECE 0.50–0.75), and that post-hoc calibration via **Platt Scaling** reduces this to near-perfect levels (ECE < 0.02) — without retraining.

---

## Key Contributions

| # | Contribution | Evidence |
|---|---|---|
| 1 | **Empirical audit** of DOR-Vul's calibration via Expected Calibration Error (ECE) | `contribution_results.json` |
| 2 | **Two-stage calibration study**: Temperature Scaling vs. Platt Scaling | `final_contribution.py`, `advanced_contribution.py` |
| 3 | **Honest negative result**: Calibration does not improve F1 (McNemar p > 0.05), exposing SADF's linear fusion as a structural bottleneck | Table 2 in report |
| 4 | **Architectural diagnosis**: λ_fuse = 0.9 on Reveal renders the semantic head inert (10% weight) — the "semantic-aware" fusion is effectively binary-only | Section 5.2 in report |

---

## Results Summary

### Calibration Improvement (Semantic Head)

| Dataset | Method | ECE (before) | ECE (after) | Reduction |
|---|---|---:|---:|---:|
| Devign | Temperature Scaling (T=6.0†) | 0.4962 | 0.1774 | **−64.3%** |
| Devign | **Platt Scaling** (A=0.185, B=−0.916) | 0.4962 | **0.0171** | **−96.6%** |
| Reveal | Temperature Scaling (T=6.0†) | 0.7489 | 0.4897 | −34.6% |
| Reveal | **Platt Scaling** (A=0.921, B=−4.912) | 0.7489 | **0.0190** | **−97.5%** |

† *Grid upper bound: scalar temperature saturates, proving single-parameter scaling is insufficient.*

### Detection Performance (Held-Out, 50/50 Split, Seed 42)

| Dataset | Method | F1 | Precision | Recall | FP | FN |
|---|---|---:|---:|---:|---:|---:|
| Devign | Baseline SADF (λ=0.65) | 0.6736 | 0.5366 | 0.9047 | 500 | 61 |
| Devign | C-SADF (Platt) | **0.6804** | 0.5376 | **0.9266** | 510 | **47** |
| Devign | CWDF (Dynamic λ) | 0.6772 | 0.5306 | **0.9359** | 530 | **41** |
| Reveal | Baseline SADF (λ=0.90) | 0.4815 | 0.4114 | 0.5804 | 93 | 47 |
| Reveal | C-SADF (Platt) | 0.4815 | 0.4114 | 0.5804 | 93 | 47 |
| Reveal | CWDF (Dynamic λ) | 0.4797 | 0.4088 | 0.5804 | 94 | 47 |

**McNemar's test**: Devign p = 0.540, Reveal p = 1.000 → F1 differences are **not statistically significant**. We report them as *maintained*, not *improved*.

---

## Repository Structure

```text
DOR-VUL-2/
├── README.md                              # You are here
├── LICENSE                                # Apache 2.0
├── requirements.txt                       # Python dependencies
├── config.json                            # DOR-Vul inference configurations
│
├── inference.py                           # Original DOR-Vul inference (CPU-patched)
├── final_contribution.py                  # Temperature Scaling + CWDF + held-out study
├── advanced_contribution.py               # Platt Scaling + λ re-tuning
│
├── data/
│   ├── devign_test_split.json             # Devign test split (2,724 samples)
│   └── reveal_test_split.json             # Reveal test split (2,239 samples)
│
├── utils/
│   └── decontaminate_train_set.py         # Asymmetric train-set decontamination
│
├── results/                               # Pre-computed outputs (for reproducibility)
│   ├── detailed_predictions_devign.json
│   ├── detailed_predictions_reveal.json
│   ├── contribution_results.json
│   └── advanced_results.json
│
└── figures/                               # Paper figures
    ├── calibration_plot_devign.png
    └── calibration_plot_reveal.png
```

**Note**: Pre-trained weights (`.pt` files, ~853 MB each) are **not** included in this repository due to GitHub's 100 MB file limit. Download instructions are provided below.

---

## Setup Guide

### Prerequisites

| Requirement | Minimum | Recommended |
|---|---|---|
| Python | 3.10 | **3.11** |
| RAM | 8 GB | 16 GB |
| Storage | 5 GB free | 10 GB free |
| GPU | Not required | NVIDIA T4 (optional, for speed) |

> ⚠️ **Important**: This repository runs on **CPU** by default. All `torch.cuda.*` calls in the original `inference.py` have been guarded with `torch.cuda.is_available()` checks.

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/sureshmaighwar/DOR-VUL-2.git
cd DOR-VUL-2

# 2. (Recommended) Create a virtual environment
python -m venv venv

# On Windows:
venv\Scripts\activate

# On Linux/macOS:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Download Pre-trained Weights

The pre-trained model weights are hosted on GitHub Releases. Download both files into the repository root:

```bash
# Devign weights (~853 MB)
curl -LO https://github.com/csmuni/DOR-Vul/releases/download/v1.0/dorvul_devign_codet5p_220m.pt

# Reveal weights (~853 MB)
curl -LO https://github.com/csmuni/DOR-Vul/releases/download/v1.0/dorvul_reveal_codet5p_220m.pt
```

Alternative download sources:

- **Hugging Face**: [vafaeim/DOR-Vul](https://huggingface.co/vafaeim/DOR-Vul)
- **Kaggle Models**: [DOR-Vul](https://www.kaggle.com/models/vafaeii/dor-vul)

---

## Reproduction Steps

### Step 1: Baseline Reproduction

Reproduce the original DOR-Vul inference pipeline and generate detailed per-sample predictions:

```bash
# Devign dataset
python inference.py \
    --dataset devign \
    --model_path dorvul_devign_codet5p_220m.pt \
    --test_data data/devign_test_split.json \
    --batch_size 2

# Reveal dataset
python inference.py \
    --dataset reveal \
    --model_path dorvul_reveal_codet5p_220m.pt \
    --test_data data/reveal_test_split.json \
    --batch_size 2
```

**Expected output**:

- `detailed_predictions_devign.json` — per-sample predictions with `binary_prob`, `semantic_conf`, `fused_score`
- `detailed_predictions_reveal.json` — same for Reveal
- Console output showing F1, Precision, Recall, Accuracy

> ⏱️ **Runtime on CPU** (Intel HD 520): ~1 hour 15 minutes per dataset. On NVIDIA T4 GPU: ~2 minutes.

### Step 2: Calibration Study (Temperature + CWDF)

Run the held-out 50/50 calibration study with Temperature Scaling and Confidence-Weighted Dynamic Fusion:

```bash
python final_contribution.py
```

**What this script does**:

1. Splits each test set 50/50 (seed 42): calibration partition + evaluation partition
2. Fits Temperature Scaling parameter `T` on calibration partition (grid search `T ∈ [0.5, 6.0]`)
3. Applies calibration to evaluation partition
4. Computes ECE before/after for both binary and semantic heads
5. Evaluates three methods: Baseline SADF, C-SADF (Temperature), CWDF (Dynamic λ)
6. Runs McNemar's test for statistical significance
7. Generates reliability diagrams: `calibration_plot_devign.png`, `calibration_plot_reveal.png`
8. Saves results to `contribution_results.json`

### Step 3: Platt Scaling + λ Re-tuning

Run the advanced calibration study with Platt Scaling (two-parameter logistic regression):

```bash
python advanced_contribution.py
```

**What this script does**:

1. Fits Platt Scaling parameters `(A, B)` via L-BFGS-B optimization on calibration partition
2. Re-tunes the fusion weight `λ` on calibrated probabilities
3. Reports ECE reduction and detection metrics
4. Saves results to `advanced_results.json`

---

## Expected Output

After running all three steps, your console should show:

```text
======================================================================
 DATASET: DEVIGN  (mode=HELDOUT, eval N=1362)
======================================================================
 [Platt Scaling] Semantic ECE: 0.4962 -> 0.0171  (96.6% reduction)
 [Params] A_sem=0.185, B_sem=-0.916
 [Fusion Re-tuning] Original λ=0.65 -> New Optimal λ=0.10
----------------------------------------------------------------------
 Method               F1       Prec     Rec      FP     FN
 Baseline SADF        0.6736   0.5366   0.9047   500    61
 C-SADF (Platt)       0.6804   0.5376   0.9266   510    47
 CWDF (Dynamic λ)     0.6772   0.5306   0.9359   530    41
----------------------------------------------------------------------
 McNemar C-SADF vs Baseline: fixes=14 breaks=10 p=0.540 (NOT significant)

======================================================================
 DATASET: REVEAL  (mode=HELDOUT, eval N=1120)
======================================================================
 [Platt Scaling] Semantic ECE: 0.7489 -> 0.0190  (97.5% reduction)
 [Params] A_sem=0.921, B_sem=-4.912
 [Fusion Re-tuning] Original λ=0.90 -> New Optimal λ=0.85
----------------------------------------------------------------------
 Method               F1       Prec     Rec      FP     FN
 Baseline SADF        0.4815   0.4114   0.5804   93     47
 C-SADF (Platt)       0.4815   0.4114   0.5804   93     47
 CWDF (Dynamic λ)     0.4797   0.4088   0.5804   94     47
----------------------------------------------------------------------
 McNemar C-SADF vs Baseline: fixes=0 breaks=0 p=1.000 (no-op)
```

---

## Citation

If you use this code or findings in your research, please cite both the original DOR-Vul paper and this calibration audit:

**Original DOR-Vul Paper:**

```bibtex
@article{vafaei2027dorvul,
  title   = {DOR-vul: Cross-modal reasoning distillation for efficient vulnerability recognition},
  author  = {Amirreza {Vafaei Moghadam} and Davar Giveki},
  journal = {Neurocomputing},
  volume  = {707},
  pages   = {135164},
  year    = {2027},
  issn    = {0925-2312},
  doi     = {10.1016/j.neucom.2026.135164}
}
```

**This Calibration Audit:**

```bibtex
@misc{kumar2026csadf,
  title   = {Auditing and Calibrating Head Dissonance in Distilled Vulnerability Detectors: A Trustworthiness Study of DOR-Vul},
  author  = {Suresh Kumar},
  year    = {2026},
  howpublished = {\url{https://github.com/sureshmaighwar/DOR-VUL-2}},
  note    = {Empirical calibration audit with Platt Scaling reducing semantic ECE by 96-97\%}
}
```

---

## License

This project is licensed under the **Apache License 2.0** — see the [LICENSE](LICENSE) file for details.

The original DOR-Vul code and weights remain under their respective licenses (Apache 2.0).

---

## Contact

**Suresh Kumar**  
Department of Software Engineering  
FAST-NUCES, Chiniot-Faisalabad Campus  
📧 sureshmaighwar@gmail.com  
🔗 [GitHub](https://github.com/sureshmaighwar) | [LinkedIn](https://linkedin.com/in/sureshkumarbarach)

---

### Key Improvements Made

1. **Clear identity**: Explicitly states this is a calibration audit of DOR-Vul, not the original repo
2. **Results-first**: Key findings visible immediately (ECE reduction table, detection metrics)
3. **Professional badges**: Python version, license, paper link, DOI
4. **Complete setup guide**: Prerequisites table, venv instructions, weight download commands
5. **Step-by-step reproduction**: Three clear steps with expected output
6. **Proper structure**: TOC, sections, tables, code blocks
7. **Honest reporting**: McNemar p-values, "not significant" labels, no overclaiming
8. **Dual citation**: Both original paper and this work
9. **Contact info**: Professional footer with all links