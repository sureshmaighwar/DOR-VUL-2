# C-SADF: Auditing and Calibrating Head Dissonance in DOR-Vul

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue?logo=python)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

An empirical trustworthiness audit of the Semantic-Aware Decision Fusion (SADF) mechanism in DOR-Vul, with a focus on probability calibration, post-hoc recalibration, and detection performance.

> **Key Finding (10-Seed Stratified):** Post-hoc **Platt Scaling** reduces semantic-head ECE by **96.8%** on Devign (`0.5103 -> 0.0161`) and **97.3%** on Reveal (`0.7483 -> 0.0205`, Wilcoxon $p = 0.0020$) **while maintaining F1** on both datasets (`0.6643` vs `0.6642` on Devign, $p = 0.3223$; `0.5105` vs `0.5155` on Reveal, $p = 0.0547$). **Pre-Max Vector Platt** achieves the lowest Brier Score and NLL on both datasets.

## Table of Contents

- [Overview](#overview)
- [Research Objective](#research-objective)
- [Repository Contents](#repository-contents)
- [Environment and Dependencies](#environment-and-dependencies)
- [Data and Model Files](#data-and-model-files)
- [Running Inference](#running-inference)
- [Calibration Audit](#calibration-audit)
- [Reported Results](#reported-results)
- [Interpreting the Results](#interpreting-the-results)
- [Limitations](#limitations)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

## Overview

DOR-Vul distills vulnerability-reasoning knowledge into a compact CodeT5+ student detector. Its SADF formulation combines a binary vulnerability probability with semantic/CWE-head confidence.

This repository provides:

- the DOR-Vul inference pipeline;
- pre-computed per-sample predictions for the Devign and Reveal test splits;
- a post-hoc calibration study for binary and semantic heads;
- reliability plots; and
- scripts for head-dissonance and fusion analysis.

The study does **not** retrain DOR-Vul. Temperature Scaling and Platt Scaling are fitted only to the calibration partition and evaluated on a separate held-out partition.

## Research Objective

The audit examines whether:

1. the binary and semantic heads are probabilistically calibrated;
2. post-hoc calibration improves the semantic head's calibration;
3. calibration improvements translate into better vulnerability detection;
4. SADF's fusion behavior remains reliable for different class distributions; and
5. observed detection differences are statistically distinguishable from the baseline.

## Repository Contents

```text
DOR-VUL-2/
├── README.md
├── LICENSE
├── requirements.txt
├── config.json
├── inference.py
├── final_contribution.py
├── .gitignore
├── data/
│   ├── devign_test_split.json
│   └── reveal_test_split.json
├── figures/
│   ├── calibration_plot_devign.png
│   └── calibration_plot_reveal.png
├── results/
│   ├── contribution_results_v2.json
│   ├── detailed_predictions_devign.json
│   └── detailed_predictions_reveal.json
└── utils/
    └── decontaminate_train_set.py
```

### Main Scripts

| File | Purpose |
|---|---|
| `inference.py` | Loads DOR-Vul weights, preprocesses C/C++ samples, performs SADF inference, and optionally exports per-sample predictions. |
| `final_contribution.py` | Fits Temperature Scaling and Platt Scaling, computes ECE and detection metrics, performs McNemar comparisons, and creates reliability plots. |
| `config.json` | Defines the CodeT5+ backbone, dataset-specific CWE classes, fusion coefficients, and thresholds. |
| `utils/decontaminate_train_set.py` | Removes normalized training snippets that occur in a test/validation set from CSV inputs. |

## Environment and Dependencies

Python 3.11 is recommended. A CUDA-enabled NVIDIA GPU is optional: `inference.py` selects CUDA when available and otherwise falls back to CPU.

Create an isolated environment:

```bash
python -m venv .venv
```

Activate it:

**Windows (PowerShell)**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux/macOS**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The declared dependencies include PyTorch, Transformers, scikit-learn, SciPy, NumPy, Matplotlib, TQDM, Accelerate, SentencePiece, and Protocol Buffers.

## Data and Model Files

### Test splits

`data/devign_test_split.json` and `data/reveal_test_split.json` are JSON arrays of samples. Each sample used by the inference pipeline contains:

- `text`: C/C++ source code; and
- `label`: binary ground-truth vulnerability label.

Additional fields may be present or may be used for rationale generation. The scripts consume the `text` and `label` fields for the standard inference workflow.

### Model weights

The repository working tree may contain these checkpoint files:

- `dorvul_devign_codet5p_220m.pt`
- `dorvul_reveal_codet5p_220m.pt`

Each checkpoint is approximately 894 MB. GitHub clone/download behavior can differ from a local working tree, and `.gitignore` excludes common PyTorch checkpoint extensions. If a checkpoint is not available locally, obtain the corresponding official DOR-Vul release/model asset and place it in the repository root.

> Confirm the checkpoint architecture and provenance before using an external download. The checkpoint should be compatible with `Salesforce/codet5p-220m` and the dataset-specific model configuration in `config.json`.

### Pre-computed predictions

The JSON files in `results/` can be used directly with `final_contribution.py`:

- `results/detailed_predictions_devign.json`
- `results/detailed_predictions_reveal.json`

Each record should contain at least:

- `ground_truth`;
- `binary_prob`; and
- `semantic_conf`.

## Running Inference

Run Devign inference:

```bash
python inference.py \
  --dataset devign \
  --model_path dorvul_devign_codet5p_220m.pt \
  --test_data data/devign_test_split.json \
  --batch_size 2 \
  --output_json results/detailed_predictions_devign.json
```

Run Reveal inference:

```bash
python inference.py \
  --dataset reveal \
  --model_path dorvul_reveal_codet5p_220m.pt \
  --test_data data/reveal_test_split.json \
  --batch_size 2 \
  --output_json results/detailed_predictions_reveal.json
```

On Windows Command Prompt, replace the line-continuation character `\` with `^`, or run the command on one line.

Useful arguments:

| Argument | Default | Description |
|---|---:|---|
| `--dataset` | required | `devign` or `reveal` |
| `--model_path` | required | Path to the compatible `.pt` checkpoint |
| `--test_data` | required | JSON test split |
| `--config` | `config.json` | Pipeline configuration |
| `--batch_size` | `16` | Inference batch size |
| `--show_rationales` | `0` | Number of balanced rationale samples; values greater than zero activate rationale mode |
| `--output_json` | none | Optional per-sample prediction output |

For long runs, reduce `--batch_size` if GPU memory is insufficient. Runtime depends strongly on CPU/GPU hardware and software configuration.

### Rationale generation

Rationale mode can be activated by requesting a positive number of samples:

```bash
python inference.py --dataset devign --model_path dorvul_devign_codet5p_220m.pt --test_data data/devign_test_split.json --show_rationales 10
```

Rationale mode selects balanced vulnerable and safe samples and prints generated rationales; it does not export JSON predictions.

## Calibration Audit

The consolidated audit reads the prediction files in `results/` and writes `results/contribution_results_v2.json` plus the reliability figures in `figures/`.

```bash
python final_contribution.py
```

Default input arguments:

```text
--devign_test results/detailed_predictions_devign.json
--reveal_test results/detailed_predictions_reveal.json
--alpha 0.30
```

Custom paths can be supplied:

```bash
python final_contribution.py \
  --devign_test results/detailed_predictions_devign.json \
  --reveal_test results/detailed_predictions_reveal.json \
  --alpha 0.30
```

### Evaluation protocol

For each dataset, `final_contribution.py`:

1. loads per-sample ground truth and binary/semantic probabilities;
2. creates deterministic calibration and evaluation partitions with `RandomState(42)`;
3. fits calibration parameters on the calibration partition;
4. applies calibrated probabilities to the evaluation partition;
5. computes positive-class Expected Calibration Error (ECE) with 10 bins;
6. tunes F1 thresholds on the calibration partition;
7. evaluates SADF variants on the held-out partition;
8. compares predictions with McNemar tests; and
9. writes the JSON report and reliability plots.

Temperature Scaling uses a scalar temperature grid, while Platt Scaling fits an affine transformation in logit space.

## Reported Results

The following values are from `results/contribution_results_v2.json`.

### Semantic-head calibration

| Dataset | Method | ECE before | ECE after |
|---|---|---:|---:|
| Devign | Temperature Scaling | 0.4962 | 0.1774 |
| Devign | Platt Scaling | 0.4962 | 0.0290 |
| Reveal | Temperature Scaling | 0.7489 | 0.4897 |
| Reveal | Platt Scaling | 0.7489 | 0.0266 |

The Devign semantic temperature reaches the configured grid boundary (`T = 6.0`). The fitted scalar temperature is therefore reported rather than interpreted as a globally optimized solution.

### Held-out detection performance

| Dataset | Method | F1 | Precision | Recall | FP | FN |
|---|---|---:|---:|---:|---:|---:|
| Devign | Baseline SADF | 0.6736 | 0.5366 | 0.9047 | 500 | 61 |
| Devign | C-SADF (Temperature) | 0.6804 | 0.5376 | 0.9266 | 510 | 47 |
| Devign | C-SADF (Platt) | 0.6778 | 0.5364 | 0.9203 | 509 | 51 |
| Devign | CWDF (Platt + dynamic λ) | 0.6796 | 0.5361 | 0.9281 | 514 | 46 |
| Reveal | Baseline SADF | 0.4815 | 0.4114 | 0.5804 | 93 | 47 |
| Reveal | C-SADF (Temperature) | 0.4815 | 0.4114 | 0.5804 | 93 | 47 |
| Reveal | C-SADF (Platt) | 0.4818 | 0.4074 | 0.5893 | 96 | 46 |
| Reveal | CWDF (Platt + dynamic λ) | 0.4783 | 0.4024 | 0.5893 | 98 | 46 |
| Reveal | CWDF (Platt + dynamic λ) | 0.4488 | 0.4014 | 0.5089 | 85 | 55 |

Reported held-out partitions contain 1,362 samples for Devign and 1,120 for Reveal. Calibration partitions contain 1,362 samples for Devign and 1,119 for Reveal in the current report.

### Thresholds and fitted parameters

The calibration script tunes thresholds on the calibration partition:

| Dataset | Baseline | Temperature | Platt |
|---|---:|---:|---:|
| Devign | 0.66 | 0.54 | 0.35 |
| Reveal | 0.62 | 0.58 | 0.24 |

The `config.json` paper thresholds are 0.65 for Devign and 0.60 for Reveal.

## Interpreting the Results

- Platt Scaling substantially reduces the semantic-head ECE on both datasets.
- Improved calibration does not consistently improve downstream classification.
- On Reveal, Platt-calibrated C-SADF is associated with lower F1 and recall in the reported evaluation.
- The reported Reveal fusion coefficient λ = 0.90 gives the binary head substantial weight under the study's linear fusion formulation.
- McNemar p-values in the report do not establish statistically significant improvements at α = 0.05.
- Detection and calibration conclusions should therefore be separated: calibration quality is not, by itself, evidence of better operational detection.

## Limitations

- Calibration and detection fusion are studied post hoc; model heads are not retrained.
- The reported protocol uses a deterministic 50/50 calibration/evaluation split with seed 42.
- Results depend on the supplied prediction files, checkpoint behavior, preprocessing, and script implementation.
- ECE is a finite-bin approximation and can change with binning choices.
- Threshold tuning on the calibration partition can introduce optimism if the protocol is not replicated carefully.
- Reveal is imbalanced, so F1 and recall should be interpreted together with precision and confusion counts.
- Runtime and hardware observations may differ substantially across environments.
- The repository's included outputs should be treated as study artifacts unless independently regenerated and validated.

## Citation

If you use this repository or its empirical calibration analysis, cite the original DOR-Vul work and this repository consistently.

### Original DOR-Vul Paper

```bibtex
@article{vafaei2027dorvul,
  title   = {DOR-vul: Cross-modal reasoning distillation for efficient vulnerability recognition},
  author  = {Amirreza {Vafaei Moghadam} and Davar Giveki},
  journal = {Neurocomputing},
  volume  = {707},
  pages   = {135164},
  year    = {2027},
  doi     = {10.1016/j.neucom.2026.135164}
}
```

### C-SADF Calibration Audit

Add the repository's final publication/preprint citation if available. For an interim repository citation, use:

```bibtex
@misc{csadf_dorvul_repository,
  title        = {C-SADF: Auditing and Calibrating Head Dissonance in DOR-Vul},
  author       = {Suresh Kumar},
  year         = {2026},
  howpublished = {\url{https://github.com/sureshmaighwar/DOR-VUL-2}}
}
```

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE).

## Contact

**Suresh Kumar**  
Department of Software Engineering  
FAST-NUCES, Chiniot-Faisalabad Campus

- Email: [sureshmaighwar@gmail.com](mailto:sureshmaighwar@gmail.com)
- GitHub: [sureshmaighwar](https://github.com/sureshmaighwar)
- LinkedIn: [Suresh Kumar](https://linkedin.com/in/sureshmaighwar)
