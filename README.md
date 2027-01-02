# Site-Aware Autism Connectome Classification

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg) ![Model: XGBoost](https://img.shields.io/badge/model-XGBoost-orange.svg) ![Data: ABIDE](https://img.shields.io/badge/data-ABIDE-9cf.svg) ![Status: archival demo](https://img.shields.io/badge/status-archival%20demo-lightgrey.svg)

Archival biomedical machine-learning demo for classifying autism spectrum disorder (ASD) versus typically developing controls from ABIDE functional-connectivity features.

The repository contains two related but distinct analyses:

1. **Pooled classification demo:** 569 quality-checked subjects from 17 imaging sites, evaluated with a stratified train/test split after randomized hyperparameter search.
2. **Site-aware ablation:** a broader 871-subject cohort from 20 sites, evaluated with leave-one-site-out (LOSO) analysis, learning curves, and site-distribution controls.

Keeping those cohorts separate matters: the pooled split gives a useful implementation benchmark, while the LOSO result is the more relevant estimate of cross-site generalization. Neither analysis is a clinical diagnostic study.

## Highlights

- Functional-connectivity features from the AAL atlas
- XGBoost classification with reproducible seeds and documented hyperparameters
- SHAP-based feature attribution for ranked brain connections
- Explicit site-aware evaluation rather than treating a pooled random split as cross-site evidence
- Scripted workflows and an exported static report

## Getting Started

### Prerequisites

- Python 3.10+
- [`uv`](https://github.com/astral-sh/uv) (recommended) or `pip`
- macOS, Linux, or Windows Subsystem for Linux

### Installation

Using `uv`:

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Using `pip`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Experiments

### Pooled classification demo

```bash
uv run python scripts/connectome_classification_demo.py
```

This workflow downloads the quality-checked ABIDE subset, builds correlation-based functional-connectivity features, tunes an XGBoost classifier, evaluates a stratified held-out split, and generates SHAP outputs.

### Site-aware ablation

- View the exported report in `docs/ablation_study.html`.
- Run the notebook with:

```bash
uv run jupyter notebook notebooks/ablation_study.ipynb
```

- Re-export it with:

```bash
uv run python scripts/export_notebook.py
```

## Results

### Pooled classification demo

**Cohort:** 569 subjects (403 ASD, 166 control) from 17 sites. Because **403/569 (70.8%)** are ASD, **ROC-AUC is the informative headline metric** — pooled accuracy (`71.9%`) is only `+1.1` percentage points above a trivial majority-class classifier.

| Metric | Score | Reference |
|---|---:|---|
| **ROC-AUC** | **0.772** | `0.500` chance |
| Accuracy | 71.9% | `70.8%` majority-class baseline (`403/569` ASD) |

This is a stratified pooled split, not a held-out-site estimate.

![SHAP summary plot highlighting the most influential model features](docs/assets/shap_summary_plot.png)

### Site-aware ablation

**Cohort:** 871 subjects (403 ASD, 468 control) from 20 sites.

| Evaluation | Sites | Mean accuracy (± SD) | Mean ROC-AUC (± SD) |
|---|---:|---:|---:|
| Leave-one-site-out (LOSO), all sites | 20 | 0.631 ± 0.073 | 0.683 ± 0.074 |
| LOSO, matched sites only | 8 | 0.624 | — |
| Within-site CV, matched sites only | 8 | 0.518 | — |

Each LOSO fold trains on 19 sites (~700–830 subjects) and tests on the remaining site, whereas within-site CV trains on only ~33–138 subjects per site. **LOSO beats within-site largely due to training-set size confounding (~5–20× more training data)**, not because cross-site transfer is easier. Performance varies substantially by site, which is the central result of the ablation.

![Within-site and cross-site evaluation summary across the 8 matched ABIDE sites](docs/assets/within_vs_cross_site.png)

## Dataset and Features

- ABIDE resting-state fMRI data
- AAL atlas time series and pairwise functional-connectivity features
- 6,670 upper-triangle connectivity features for 116 regions
- Main script restricted to a quality-checked subset; ablation notebook uses a broader site-aware cohort

## Interpretation Limits

- Exploratory retrospective analysis; not a diagnostic model
- Scanner, protocol, demographic, and site effects remain important confounders
- SHAP values describe model attribution, not causal neurobiology
- The 569- and 871-subject results come from different cohort definitions and should not be compared as if they were the same split

## Project Structure

```text
connectomic-demo/
├── scripts/
│   ├── connectome_classification_demo.py
│   ├── execute_and_export_notebook.py
│   └── export_notebook.py
├── notebooks/
│   └── ablation_study.ipynb
├── outputs/
├── docs/
│   └── index.html
├── requirements.txt
└── README.md
```

## License

Licensed under the MIT License. See `LICENSE`.

## Citation

If you use ABIDE data, cite:

> Di Martino, A., Yan, C. G., Li, Q., et al. (2014). The autism brain imaging data exchange: towards a large-scale evaluation of the intrinsic brain architecture in autism. *Molecular Psychiatry*, 19(6), 659–667.
