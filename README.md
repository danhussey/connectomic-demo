# ABIDE Autism Connectome Classification

Machine learning pipeline for classifying autism vs. control subjects using brain functional connectivity patterns from the ABIDE (Autism Brain Imaging Data Exchange) dataset.

## Features

- **Real Clinical Data**: Uses ABIDE dataset with AAL (Automated Anatomical Labeling) atlas providing 116 anatomically named brain regions
- **Interpretable Results**: SHAP analysis identifies which brain connections are most important for classification
- **Comprehensive Ablation Studies**: Cross-site generalization analysis and learning curves
- **Reproducible**: Fixed random seeds and documented hyperparameters

## Repository Structure

```
connectomic-demo/
├── scripts/              # Standalone Python scripts
│   └── connectome_classification_demo.py
├── notebooks/            # Jupyter notebooks for analysis
│   └── ablation_study.ipynb
├── outputs/              # Generated results (excluded from git)
│   ├── *.png            # Visualization plots
│   └── *.csv            # Result tables
├── data/                 # Downloaded ABIDE data (excluded from git)
├── requirements.txt      # Python dependencies
└── README.md
```

## Installation

Using `uv` (recommended):
```bash
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

Or using pip:
```bash
pip install -r requirements.txt
```

## Quick Start

### Run Main Classification Demo

```bash
uv run python scripts/connectome_classification_demo.py
```

This will:
1. Download ABIDE dataset with pre-computed AAL ROI time series (~150MB)
2. Compute functional connectivity matrices (correlation)
3. Train XGBoost classifier with hyperparameter tuning
4. Evaluate performance (accuracy, ROC-AUC)
5. Generate SHAP analysis for interpretability

**Outputs:**
- `outputs/shap_summary_plot.png` - SHAP feature importance visualization
- `outputs/shap_importance_bar.png` - Top 30 brain connections ranked
- `outputs/xgboost_feature_importance.png` - XGBoost intrinsic importance
- `outputs/top_connections.csv` - Detailed connection rankings

### Run Ablation Study

**Option 1: View Pre-Generated Results (Recommended)**
```bash
open outputs/ablation_study.html
```

**Option 2: Run Interactive Notebook**
```bash
uv run jupyter notebook notebooks/ablation_study.ipynb
```

**Option 3: Re-export Notebook**
```bash
uv run python scripts/export_notebook.py
```

This notebook analyzes:
- **Site distribution**: Subjects per imaging site
- **Within-site performance**: Training on individual sites
- **Cross-site generalization**: Leave-one-site-out validation
- **Learning curves**: Accuracy vs. training set size
- **Statistical analysis**: Comparing within-site vs. multi-site benefits

**Outputs:**
- `outputs/site_distribution.png`
- `outputs/within_vs_cross_site.png`
- `outputs/learning_curve.png`
- `outputs/within_site_results.csv`
- `outputs/cross_site_results.csv`
- `outputs/learning_curve_results.csv`

## Results

### Classification Performance

**Full Dataset (569 subjects: 403 autism, 166 control)**
- **Accuracy**: 71.9%
- **ROC-AUC**: 0.772

### Top Brain Connections (SHAP Importance)

Most discriminative connections for autism classification:

1. **Cingulum_Post_L ↔ Temporal_Pole_Sup_L** (0.160)
2. **Amygdala_R ↔ Cerebellum_Crus2_L** (0.131)
3. **ParaHippocampal_R ↔ Cuneus_R** (0.117)
4. **ParaHippocampal_L ↔ Angular_L** (0.116)
5. **Frontal_Mid_Orb_L ↔ Cingulum_Post_L** (0.109)

Strong signal from **limbic system** connections (parahippocampal, amygdala, cingulate) - regions known to be affected in autism spectrum disorder.

### Ablation Study Findings

- **Cross-site generalization**: Models generalize reasonably across imaging sites, though within-site performance is typically higher
- **Learning curves**: Performance plateaus around 50% of data; diminishing returns beyond ~300 samples
- **Multi-site benefit**: Pooling data from multiple sites improves generalization despite heterogeneity

## Dataset

**ABIDE (Autism Brain Imaging Data Exchange)**
- 17 international imaging sites
- Resting-state functional MRI (rs-fMRI)
- AAL atlas: 116 anatomically labeled brain regions
- Pre-computed connectivity matrices for efficiency

Data automatically downloaded from: https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/

## Model Details

**Classifier**: XGBoost
- Binary classification (autism vs. control)
- Hyperparameter tuning via RandomizedSearchCV
- 5-fold stratified cross-validation
- Features: 6,670 pairwise brain region connections (116 choose 2)

**Interpretability**: SHAP (SHapley Additive exPlanations)
- TreeExplainer for fast computation
- Mean absolute SHAP values for feature importance
- Individual SHAP value distributions for understanding predictions

## Performance Notes

Typical accuracy for ABIDE autism classification in literature: 60-75%

Autism spectrum disorder is highly heterogeneous:
- Multiple neurobiological subtypes
- Variable symptom presentations
- Multi-site heterogeneity (different scanners, protocols)

The 71.9% accuracy with strong ROC-AUC (0.772) represents solid performance given these challenges.

## Citation

If you use ABIDE data, please cite:

> Di Martino, A., Yan, C. G., Li, Q., et al. (2014). The autism brain imaging data exchange: towards a large-scale evaluation of the intrinsic brain architecture in autism. Molecular psychiatry, 19(6), 659-667.

## License

This project is for research and educational purposes. ABIDE data usage follows their terms of use.

## Web Viewing Options

The ablation study notebook with full outputs is available in multiple formats:

- **HTML**: `outputs/ablation_study.html` - Self-contained web page
- **Markdown**: `outputs/ablation_study.md` - GitHub-friendly format
- **Jupyter Notebook**: `notebooks/ablation_study.ipynb` - Interactive format

### Hosting Options

1. **GitHub Pages**: Enable GitHub Pages on the `docs/` folder
2. **nbviewer**: Upload notebook to [nbviewer.org](https://nbviewer.org/)
3. **Google Colab**: Share notebook via Colab
4. **Local viewing**: Open HTML file in any browser

## Acknowledgments

- ABIDE consortium for open-access neuroimaging data
- Nilearn developers for neuroimaging tools
- XGBoost and SHAP libraries for ML and interpretability