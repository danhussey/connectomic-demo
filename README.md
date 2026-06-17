# ABIDE Autism Connectome Classification

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg) ![Model: XGBoost](https://img.shields.io/badge/model-XGBoost-orange.svg) ![Data: ABIDE](https://img.shields.io/badge/data-ABIDE-9cf.svg) ![Status: archival demo](https://img.shields.io/badge/status-archival%20demo-lightgrey.svg)

Archival classical machine-learning demo for classifying autism spectrum disorder (ASD) vs. typically developing controls using functional connectivity features derived from the ABIDE (Autism Brain Imaging Data Exchange) dataset.

This is included in my portfolio as a clean example of cross-site generalisation and interpretability on noisy biomedical data: real rs-fMRI connectivity features, XGBoost classification, SHAP attribution, and leave-site-aware analysis. It is not positioned above the agent-evaluation or robotics work.

## Highlights
- Real rs-fMRI connectivity matrices built from 116 anatomical regions via the AAL atlas
- Transparent model behavior with SHAP-based feature attribution and ranked brain connections
- Reproducible experiments with fixed seeds, documented hyperparameters, and scripted workflows
- Cross-site analysis to understand generalization across 17 international imaging centers

## Table of Contents
- [Highlights](#highlights)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Running the Experiments](#running-the-experiments)
- [Results](#results)
- [Dataset](#dataset)
- [Model & Interpretability](#model--interpretability)
- [Key Outputs](#key-outputs)
- [License](#license)
- [Citation](#citation)

## Getting Started

### Prerequisites
- Python 3.10+
- [`uv`](https://github.com/astral-sh/uv) (recommended) or `pip`
- macOS, Linux, or Windows Subsystem for Linux (tested on macOS)

### Installation

Using `uv` (recommended):
```bash
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

Using `pip`:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running the Experiments

### Main Classification Demo
```bash
uv run python scripts/connectome_classification_demo.py
```
This command will:
1. Download the ABIDE dataset with pre-computed AAL ROI time series (~150 MB)
2. Build correlation-based functional connectivity matrices
3. Train an XGBoost classifier with randomized hyperparameter search
4. Evaluate accuracy and ROC-AUC
5. Generate SHAP analyses for interpretability

### Ablation Study Workflow
- **View pre-generated report (recommended):**
  ```bash
  open outputs/ablation_study.html  # use `xdg-open` on Linux or open the file directly in Explorer on Windows
  ```
- **Run the notebook interactively:**
  ```bash
  uv run jupyter notebook notebooks/ablation_study.ipynb
  ```
- **Re-export the notebook to HTML:**
  ```bash
  uv run python scripts/export_notebook.py
  ```
  (For automation, see `scripts/execute_and_export_notebook.py`.)

## Project Structure
```text
connectomic-demo/
├── scripts/
│   ├── connectome_classification_demo.py
│   ├── execute_and_export_notebook.py
│   └── export_notebook.py
├── notebooks/
│   └── ablation_study.ipynb
├── outputs/               # Derived figures/tables (gitignored)
│   ├── *.png              # Visualization plots
│   └── *.csv              # Result tables
├── docs/
│   └── index.html         # Static report for sharing
├── data/                  # Downloaded ABIDE data (gitignored)
├── requirements.txt
└── README.md
```

## Results

### Classification Performance (569 subjects: 403 ASD, 166 control)
| Metric   | Score |
|----------|-------|
| Accuracy | 71.9% |
| ROC-AUC  | 0.772 |

![SHAP summary plot highlighting most informative brain connections](docs/assets/shap_summary_plot.png)

### Ablation Study Highlights
![Cross-site vs within-site performance comparison](docs/assets/within_vs_cross_site.png)

- **Cross-site generalization:** Leave-one-site-out validation remains competitive, though within-site training performs slightly stronger.
- **Learning curves:** Accuracy plateaus once ~50% of the training set is used; marginal gains beyond ~300 samples.
- **Multi-site benefit:** Pooling multi-site data improves robustness despite scanner/protocol variability.

## Dataset
- **ABIDE (Autism Brain Imaging Data Exchange)** spanning 17 international imaging sites
- Resting-state functional MRI (rs-fMRI) data aligned to the AAL atlas (116 anatomically labeled regions)
- Connectivity matrices provided up front for faster experimentation
- Automatically downloaded from https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/

## Model & Interpretability
- **Classifier:** XGBoost with binary autism vs. control objective
- **Search:** `RandomizedSearchCV` over hyperparameters with stratified 5-fold cross-validation
- **Feature space:** 6,670 pairwise connectivity features (116 choose 2)
- **Interpretability:** SHAP TreeExplainer for global (mean absolute) feature importance and per-sample explanations

## Key Outputs
- `docs/assets/shap_summary_plot.png` - SHAP feature importance overview (mirrored under `docs/assets`)
- `docs/assets/within_vs_cross_site.png` - Cross-site vs. within-site comparison figure
- `outputs/top_connections.csv` - Detailed ranking of discriminative connections (generated locally)
- `outputs/ablation_study.html` - Cross-site analysis report with full context

## License
Licensed under the MIT License. See `LICENSE` for full terms.

## Citation
If you use ABIDE data, please cite:

> Di Martino, A., Yan, C. G., Li, Q., et al. (2014). The autism brain imaging data exchange: towards a large-scale evaluation of the intrinsic brain architecture in autism. Molecular Psychiatry, 19(6), 659-667.
