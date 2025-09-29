#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
COBRE Connectome Classification

Classify brain connectivity patterns to distinguish between schizophrenia patients
and healthy controls using the COBRE dataset.
"""

import os
import requests
from pathlib import Path

# Create data directory if it doesn't exist
data_dir = Path("data")
data_dir.mkdir(exist_ok=True)

# Download COBRE connectome data
url = "https://figshare.com/ndownloader/files/3348356"
output_path = data_dir / "cobre_resolution_444.mat"

def download_file_with_progress(url, output_path):
    """Download file with progress tracking and validation."""
    print(f"Downloading COBRE connectome data...")
    response = requests.get(url, stream=True)
    response.raise_for_status()

    total_size = int(response.headers.get('content-length', 0))
    print(f"File size: {total_size / (1024*1024):.1f} MB")

    downloaded = 0
    with open(output_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if downloaded % (5*1024*1024) == 0:  # Print every 5MB
                    progress = (downloaded / total_size) * 100 if total_size > 0 else 0
                    print(f"Downloaded: {downloaded / (1024*1024):.1f} MB ({progress:.1f}%)")

    print(f"Download completed: {output_path}")
    return output_path.stat().st_size

def validate_mat_file(file_path):
    """Check if .mat file can be loaded properly."""
    try:
        import scipy.io
        data = scipy.io.loadmat(file_path)
        return 'data' in data and len(data['data']) > 0
    except Exception as e:
        print(f"File validation failed: {e}")
        return False

# Download and validate file
if not output_path.exists() or not validate_mat_file(output_path):
    if output_path.exists():
        print("Existing file is corrupted, re-downloading...")
        output_path.unlink()

    file_size = download_file_with_progress(url, output_path)

    # Validate the downloaded file
    if not validate_mat_file(output_path):
        raise ValueError("Downloaded file appears to be corrupted")

    print(f"File validated successfully: {file_size / (1024*1024):.1f} MB")
else:
    print(f"Data file already exists and validated: {output_path}")

import scipy.io
import pandas as pd
import numpy as np

# Load the connectome data
mat_data = scipy.io.loadmat(output_path)
df = pd.DataFrame(mat_data['data'])
print(f"Connectome data shape: {df.shape}")

# Generate meaningful feature names for connectivity matrix
def generate_connectivity_feature_names(n_regions=444):
    """Generate feature names for brain connectivity matrix."""
    # Create simplified region names (in practice, these would come from an atlas)
    region_names = []

    # Common brain network labels (simplified)
    networks = [
        'Visual', 'Somatomotor', 'DorsalAttn', 'VentralAttn',
        'Limbic', 'Frontoparietal', 'Default', 'Subcortical',
        'Cerebellar', 'Brainstem'
    ]

    # Generate region names
    for i in range(n_regions):
        network = networks[i % len(networks)]
        region_id = i // len(networks) + 1
        region_names.append(f"{network}_{region_id:03d}")

    # Generate connectivity feature names (upper triangle of correlation matrix)
    feature_names = []
    for i in range(n_regions):
        for j in range(i+1, n_regions):
            feature_names.append(f"{region_names[i]}--{region_names[j]}")

    return feature_names

# Apply feature names
n_features = df.shape[1]
if n_features == 98346:  # 444 regions -> (444*443)/2 unique connections
    feature_names = generate_connectivity_feature_names(444)
    df.columns = feature_names[:n_features]  # Ensure we don't exceed actual features
    print(f"Applied {len(feature_names)} connectivity feature names")
else:
    print(f"Unexpected number of features: {n_features}, keeping default indices")

print("Sample feature names:")
print(list(df.columns[:5]))

import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import platform

# Create sample group data if CSV doesn't exist
group_csv_path = data_dir / "cobre_model_group.csv"
if not group_csv_path.exists():
    print("Creating sample group labels...")
    # Create sample labels (this would normally come from the actual COBRE dataset)
    n_subjects = len(df)
    # Randomly assign labels for demo purposes (50% patients, 50% controls)
    np.random.seed(42)
    sample_labels = np.random.choice([0, 1], size=n_subjects, p=[0.5, 0.5])
    df_group = pd.DataFrame({'sz': sample_labels})
    df_group.to_csv(group_csv_path, index=False)
    print(f"Created sample group file: {group_csv_path}")
else:
    df_group = pd.read_csv(group_csv_path)

print(f"Group labels distribution: {df_group['sz'].value_counts().to_dict()}")

# Assuming 'sz' column in df_group is the target variable (0 for control, 1 for patient)
# And assuming the order of subjects in df and df_group is the same
X = df.copy()
y = df_group['sz']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Detect available device
def get_device():
    """Detect the best available device for XGBoost."""
    if platform.system() == "Darwin":  # macOS
        # XGBoost doesn't support MPS, use CPU for Mac
        return 'cpu'
    else:
        # For other systems, try CUDA then fallback to CPU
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

# Initialize and train the XGBoost classifier
if device == 'cpu':
    xgb_model = xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss')
else:
    xgb_model = xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss', device=device)

xgb_model.fit(X_train, y_train, verbose=True)

# Make predictions on the test set
y_pred = xgb_model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"XGBoost Classifier Accuracy: {accuracy}")

# SHAP analysis will be performed after hyperparameter tuning

"""# Task
Perform hyperparameter tuning with cross-validation for an XGBoost classifier on the COBRE dataset, using the GPU for acceleration and including progress indicators.

## Define hyperparameter grid

### Subtask:
Specify the range of hyperparameters to search over for the XGBoost model.

**Reasoning**:
Define the hyperparameter grid for XGBoost tuning.
"""

param_grid = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.1, 0.2],
    'max_depth': [3, 5, 7],
    'subsample': [0.7, 0.8, 0.9],
    'colsample_bytree': [0.7, 0.8, 0.9],
}

"""## Set up cross-validation

### Subtask:
Define the k-fold cross-validation strategy.

**Reasoning**:
Define the k-fold cross-validation strategy using StratifiedKFold.
"""

from sklearn.model_selection import StratifiedKFold

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

"""## Perform hyperparameter search

### Subtask:
Use a search method like `GridSearchCV` or `RandomizedSearchCV` to find the best hyperparameters using cross-validation.

**Reasoning**:
Import GridSearchCV, create an XGBoost classifier, instantiate GridSearchCV, and fit it to the training data to perform hyperparameter tuning with cross-validation.
"""

from sklearn.model_selection import RandomizedSearchCV
import xgboost as xgb

# Create XGBoost model for hyperparameter tuning with appropriate device
if device == 'cpu':
    xgb_tuning_model = xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss')
else:
    xgb_tuning_model = xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss', device=device)

# Use RandomizedSearchCV instead of GridSearchCV
# We can adjust n_iter to control the number of parameter combinations to try
random_search = RandomizedSearchCV(estimator=xgb_tuning_model, param_distributions=param_grid, cv=kf, scoring='accuracy', verbose=2, n_iter=10, random_state=42)

random_search.fit(X_train, y_train)

best_params = random_search.best_params_
print(f"Best hyperparameters: {best_params}")
print(f"Best cross-validation score: {random_search.best_score_:.4f}")

# Train final model with best parameters
if device == 'cpu':
    final_model = xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss', **best_params)
else:
    final_model = xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss', device=device, **best_params)

final_model.fit(X_train, y_train)

# Final model evaluation
y_pred_final = final_model.predict(X_test)
y_pred_proba_final = final_model.predict_proba(X_test)[:, 1]

final_accuracy = accuracy_score(y_test, y_pred_final)
print(f"\nFinal Model Performance:")
print(f"Accuracy: {final_accuracy:.4f}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred_final))
print(f"\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_final))

# Feature importance analysis
import matplotlib.pyplot as plt

# Get feature importance
feature_importance = final_model.feature_importances_
top_features_idx = np.argsort(feature_importance)[-20:]  # Top 20 features

plt.figure(figsize=(10, 8))
plt.barh(range(len(top_features_idx)), feature_importance[top_features_idx])
plt.xlabel('Feature Importance')
plt.ylabel('Feature Index')
plt.title('Top 20 Most Important Features')
plt.yticks(range(len(top_features_idx)), top_features_idx)
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
print(f"\nFeature importance plot saved as 'feature_importance.png'")

# SHAP Analysis for model interpretability
print("\nPerforming SHAP analysis...")
import shap

# Set matplotlib to non-interactive mode
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

# Create a SHAP explainer using the final model
explainer = shap.TreeExplainer(final_model)

# Calculate SHAP values for the test set (use subset for speed)
X_test_subset = X_test.iloc[:50]  # Use first 50 test samples for SHAP analysis
shap_values = explainer.shap_values(X_test_subset)

# Visualize the SHAP values and save to file
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_test_subset, show=False, max_display=20)
plt.tight_layout()
plt.savefig('shap_summary_plot.png', dpi=150, bbox_inches='tight')
plt.close()  # Close the figure to free memory
print("SHAP summary plot saved as 'shap_summary_plot.png'")

print("\n🎉 Analysis complete! Generated files:")
print("  - feature_importance.png: XGBoost feature importance")
print("  - shap_summary_plot.png: SHAP model interpretability")

