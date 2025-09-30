#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ABIDE Autism Connectome Classification

Classify brain functional connectivity patterns to distinguish between autism
patients and healthy controls using the ABIDE dataset with AAL atlas.
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
import platform
import warnings
warnings.filterwarnings('ignore')

# Create data directory
data_dir = Path("data")
data_dir.mkdir(exist_ok=True)

print("=" * 80)
print("ABIDE Autism Connectome Classification")
print("=" * 80)

# Step 1: Download ABIDE dataset with pre-computed correlation matrices
print("\n[1/4] Downloading ABIDE dataset with pre-computed connectomes...")
print("Using pre-computed correlation matrices - much faster!")

from nilearn import datasets
from nilearn.connectome import sym_matrix_to_vec

# Fetch ABIDE dataset with AAL atlas (anatomically labeled regions)
abide = datasets.fetch_abide_pcp(
    data_dir=str(data_dir),
    pipeline='cpac',
    band_pass_filtering=True,
    global_signal_regression=False,
    derivatives=['rois_aal'],  # AAL atlas with named anatomical regions
    quality_checked=True  # Only quality-checked subjects
)

print(f"Downloaded {len(abide.phenotypic)} subjects")
print(f"Available subjects: {len(abide.rois_aal)} with connectivity data")

# Step 2: Load connectivity matrices and extract features
print("\n[2/4] Loading pre-computed connectivity matrices...")

# Load AAL atlas to get region names
aal_atlas = datasets.fetch_atlas_aal()
aal_labels = aal_atlas.labels
print(f"AAL Atlas loaded: {len(aal_labels)} anatomical regions")
print(f"Sample regions: {aal_labels[:5]}")

connectivity_matrices = []
phenotypic_data = []

for i, rois_data in enumerate(abide.rois_aal):
    try:
        # Check if data is array or file path
        if isinstance(rois_data, np.ndarray):
            # Data already loaded as array
            pass
        elif isinstance(rois_data, str):
            # Load from file
            rois_data = pd.read_csv(rois_data, sep='\t').values
        else:
            raise ValueError(f"Unexpected data type: {type(rois_data)}")

        # Compute correlation matrix
        correlation_matrix = np.corrcoef(rois_data.T)

        # Extract upper triangle (unique connections)
        connectivity_vector = sym_matrix_to_vec(correlation_matrix, discard_diagonal=True)

        connectivity_matrices.append(connectivity_vector)
        phenotypic_data.append(abide.phenotypic.iloc[i])

        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(abide.rois_aal)} subjects...")

    except Exception as e:
        print(f"  Skipping subject {i}: {str(e)}")
        continue

print(f"Successfully processed {len(connectivity_matrices)} subjects")

# Create DataFrame with connectivity features
X = pd.DataFrame(connectivity_matrices)

# Generate feature names using AAL region labels
n_regions = len(aal_labels)
feature_names = []
for i in range(n_regions):
    for j in range(i + 1, n_regions):
        feature_names.append(f"{aal_labels[i]}--{aal_labels[j]}")

X.columns = feature_names[:X.shape[1]]  # Ensure we don't exceed actual features
print(f"Feature matrix shape: {X.shape}")
print(f"Sample features: {list(X.columns[:3])}")

# Step 3: Prepare labels
print("\n[3/4] Preparing clinical labels...")

phenotypic_df = pd.DataFrame(phenotypic_data)
# DX_GROUP: 1 = Autism, 2 = Control
y = (phenotypic_df['DX_GROUP'] == 1).astype(int)  # 1 = Autism, 0 = Control

print(f"Label distribution:")
print(f"  Autism: {y.sum()} subjects")
print(f"  Control: {(~y.astype(bool)).sum()} subjects")

# Step 4: Train classifier with hyperparameter tuning
print("\n[4/5] Training XGBoost classifier with hyperparameter tuning...")

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import xgboost as xgb

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} subjects")
print(f"Test set: {X_test.shape[0]} subjects")

# Detect device
def get_device():
    """Detect the best available device for XGBoost."""
    if platform.system() == "Darwin":  # macOS
        return 'cpu'  # XGBoost doesn't support MPS
    else:
        try:
            import subprocess
            result = subprocess.run(['nvidia-smi'], capture_output=True)
            if result.returncode == 0:
                return 'cuda'
        except:
            pass
    return 'cpu'

device = get_device()
print(f"Using device: {device}")

# Hyperparameter grid
param_grid = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 5, 7],
    'subsample': [0.7, 0.8, 0.9],
    'colsample_bytree': [0.7, 0.8, 0.9],
    'min_child_weight': [1, 3, 5],
    'gamma': [0, 0.1, 0.2]
}

# Create base model
if device == 'cpu':
    base_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=42
    )
else:
    base_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        device=device,
        random_state=42
    )

# Randomized search with cross-validation
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
random_search = RandomizedSearchCV(
    estimator=base_model,
    param_distributions=param_grid,
    cv=kf,
    scoring='roc_auc',
    verbose=1,
    n_iter=20,
    random_state=42,
    n_jobs=-1
)

random_search.fit(X_train, y_train)

print(f"\nBest hyperparameters: {random_search.best_params_}")
print(f"Best CV ROC-AUC: {random_search.best_score_:.4f}")

# Train final model
final_model = random_search.best_estimator_
final_model.fit(X_train, y_train)

# Evaluate
y_pred = final_model.predict(X_test)
y_pred_proba = final_model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_proba)

print(f"\n{'='*60}")
print("FINAL MODEL PERFORMANCE")
print(f"{'='*60}")
print(f"Accuracy: {accuracy:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Control', 'Autism']))
print(f"\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Step 5: SHAP analysis
print("\n[5/5] Performing SHAP analysis for model interpretability...")

import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Create SHAP explainer
explainer = shap.TreeExplainer(final_model)

# Calculate SHAP values (use subset for speed)
X_test_subset = X_test.iloc[:100] if len(X_test) > 100 else X_test
shap_values = explainer.shap_values(X_test_subset)

print(f"Computing SHAP values for {len(X_test_subset)} test samples...")

# Get top features by SHAP importance
shap_importance = np.abs(shap_values).mean(axis=0)
top_indices = np.argsort(shap_importance)[-30:][::-1]  # Top 30 features

# Create summary plot
plt.figure(figsize=(14, 10))
shap.summary_plot(
    shap_values[:, top_indices],
    X_test_subset.iloc[:, top_indices],
    show=False,
    max_display=30
)
plt.tight_layout()
plt.savefig('shap_summary_plot.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: shap_summary_plot.png")

# Create bar plot of mean absolute SHAP values
plt.figure(figsize=(12, 10))
top_features = X_test_subset.columns[top_indices]
top_values = shap_importance[top_indices]

plt.barh(range(len(top_indices)), top_values)
plt.yticks(range(len(top_indices)), top_features, fontsize=8)
plt.xlabel('Mean |SHAP value|', fontsize=12)
plt.title('Top 30 Most Important Brain Connections for Autism Classification', fontsize=14)
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('shap_importance_bar.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: shap_importance_bar.png")

# XGBoost feature importance for comparison
feature_importance = final_model.feature_importances_
top_xgb_indices = np.argsort(feature_importance)[-30:][::-1]

plt.figure(figsize=(12, 10))
top_xgb_features = X.columns[top_xgb_indices]
top_xgb_values = feature_importance[top_xgb_indices]

plt.barh(range(len(top_xgb_indices)), top_xgb_values)
plt.yticks(range(len(top_xgb_indices)), top_xgb_features, fontsize=8)
plt.xlabel('XGBoost Feature Importance (Gain)', fontsize=12)
plt.title('Top 30 Features by XGBoost Importance', fontsize=14)
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('xgboost_feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: xgboost_feature_importance.png")

# Print top connections for clinical interpretation
print(f"\n{'='*80}")
print("TOP BRAIN CONNECTIONS FOR AUTISM CLASSIFICATION")
print(f"{'='*80}")
print("\nTop 10 connections by SHAP importance:")
for i, (feat, val) in enumerate(zip(top_features[:10], top_values[:10]), 1):
    regions = feat.split('--')
    print(f"{i:2d}. {regions[0]:20s} <-> {regions[1]:20s} (SHAP: {val:.4f})")

# Save detailed results
results_df = pd.DataFrame({
    'Connection': top_features,
    'SHAP_Importance': top_values
})
results_df.to_csv('top_connections.csv', index=False)
print(f"\n✓ Saved detailed results to 'top_connections.csv'")

print(f"\n{'='*80}")
print("ANALYSIS COMPLETE!")
print(f"{'='*80}")
print("\nGenerated files:")
print("  • shap_summary_plot.png - SHAP feature importance with value distributions")
print("  • shap_importance_bar.png - Top 30 connections ranked by SHAP importance")
print("  • xgboost_feature_importance.png - XGBoost's intrinsic feature importance")
print("  • top_connections.csv - Detailed list of important connections")
print(f"\nModel Performance: {accuracy:.1%} accuracy, {roc_auc:.3f} ROC-AUC")
print(f"Dataset: {len(y)} subjects ({y.sum()} autism, {len(y)-y.sum()} control)")
print(f"Features: {X.shape[1]} brain connections from {n_regions} AAL regions")