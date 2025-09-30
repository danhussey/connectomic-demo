#!/usr/bin/env python3
"""
Brain Connectivity Classification Demo

Uses realistic brain connectivity data with meaningful signal for
binary classification (Typical vs Atypical connectivity patterns).
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import shap
from pathlib import Path

print("🧠 Brain Connectivity Classification Demo")
print("=" * 50)

# Load realistic connectivity data
data_dir = Path("data")
connectivity_path = data_dir / "realistic_connectivity.csv"
labels_path = data_dir / "realistic_labels.csv"

if not connectivity_path.exists():
    print("❌ Please run download_real_data.py first!")
    exit(1)

print("📊 Loading brain connectivity data...")
X = pd.read_csv(connectivity_path)
y = pd.read_csv(labels_path)['group']

print(f"Data shape: {X.shape}")
print(f"Labels: {y.value_counts().to_dict()}")
print(f"Features: {X.shape[1]} unique brain connections")

# Create meaningful feature names
def create_aal_region_names():
    """Create simplified AAL region names."""
    regions = [
        # Frontal regions
        *[f"PreFrontal_L_{i}" for i in range(1, 11)],
        *[f"PreFrontal_R_{i}" for i in range(1, 11)],
        # Parietal regions
        *[f"Parietal_L_{i}" for i in range(1, 11)],
        *[f"Parietal_R_{i}" for i in range(1, 11)],
        # Temporal regions
        *[f"Temporal_L_{i}" for i in range(1, 11)],
        *[f"Temporal_R_{i}" for i in range(1, 11)],
        # Occipital regions
        *[f"Occipital_L_{i}" for i in range(1, 8)],
        *[f"Occipital_R_{i}" for i in range(1, 8)],
        # Subcortical regions
        *[f"Subcortical_{i}" for i in range(1, 16)]
    ]
    return regions[:90]  # Ensure we have exactly 90 regions

regions = create_aal_region_names()

# Create connection names from region pairs
connection_names = []
for i in range(len(regions)):
    for j in range(i+1, len(regions)):
        connection_names.append(f"{regions[i]}--{regions[j]}")

print(f"Generated {len(connection_names)} connection names for {X.shape[1]} features")

# Apply names only if counts match
if len(connection_names) == X.shape[1]:
    X.columns = connection_names
    print(f"✅ Applied {len(connection_names)} meaningful connection names")
else:
    print(f"⚠️ Using default feature names (count mismatch)")
    connection_names = [f"Connection_{i}" for i in range(X.shape[1])]
    X.columns = connection_names

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} subjects")
print(f"Test set: {X_test.shape[0]} subjects")

# Train XGBoost model
print("\n🚀 Training XGBoost classifier...")
model = xgb.XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

model.fit(X_train, y_train)

# Cross-validation
cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
print(f"Cross-validation accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

# Test set evaluation
y_pred = model.predict(X_test)
test_accuracy = accuracy_score(y_test, y_pred)

print(f"\n📈 Test Results:")
print(f"Accuracy: {test_accuracy:.3f}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Typical', 'Atypical']))

# Feature importance analysis
print("\n📊 Analyzing most important brain connections...")
feature_importance = model.feature_importances_
top_features_idx = np.argsort(feature_importance)[-15:]  # Top 15 features

# Create feature importance plot
plt.figure(figsize=(12, 8))
top_features = [connection_names[i] for i in top_features_idx]
top_importance = feature_importance[top_features_idx]

plt.barh(range(len(top_features)), top_importance)
plt.xlabel('Feature Importance')
plt.ylabel('Brain Connections')
plt.title('Top 15 Most Important Brain Connections')
plt.yticks(range(len(top_features)), [f.replace('--', ' ↔ ') for f in top_features])
plt.tight_layout()
plt.savefig('brain_connections_importance.png', dpi=150, bbox_inches='tight')
plt.close()

# SHAP analysis
print("\n🧠 Performing SHAP analysis for model interpretability...")
explainer = shap.TreeExplainer(model)
X_test_sample = X_test.iloc[:50]  # Sample for speed
shap_values = explainer.shap_values(X_test_sample)

# SHAP summary plot
plt.figure(figsize=(12, 10))
shap.summary_plot(shap_values, X_test_sample, show=False, max_display=15)
plt.tight_layout()
plt.savefig('brain_shap_analysis.png', dpi=150, bbox_inches='tight')
plt.close()

# Top connections by importance
print(f"\n🎯 Top Brain Connections for Classification:")
for i, idx in enumerate(top_features_idx[-5:]):
    connection = connection_names[idx]
    importance = feature_importance[idx]
    if '--' in connection:
        region1, region2 = connection.split('--')
        print(f"{i+1}. {region1} ↔ {region2} (importance: {importance:.4f})")
    else:
        print(f"{i+1}. {connection} (importance: {importance:.4f})")

print(f"\n✅ Analysis complete!")
print(f"📁 Generated files:")
print(f"  - brain_connections_importance.png: Top brain connections")
print(f"  - brain_shap_analysis.png: SHAP model interpretability")
print(f"🎯 Final accuracy: {test_accuracy:.1%}")