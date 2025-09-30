#!/usr/bin/env python3
"""
Autism Classification Demo using ABIDE Dataset

Real-world classification of Autism Spectrum Disorder vs Controls
using brain connectivity patterns from the ABIDE dataset.
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from pathlib import Path

print("🧠 ABIDE Autism Classification Demo")
print("Real brain connectivity data for ASD detection")
print("=" * 50)

# Load ABIDE data
data_dir = Path("data")
connectivity_path = data_dir / "abide_connectivity.csv"
labels_path = data_dir / "abide_labels.csv"

if not connectivity_path.exists():
    print("❌ Please run download_abide.py first!")
    exit(1)

print("📊 Loading ABIDE autism dataset...")
X = pd.read_csv(connectivity_path)
y_df = pd.read_csv(labels_path)

# Extract labels and demographics
y = y_df['diagnosis']  # 0=Control, 1=Autism
groups = y_df['group']

print(f"Dataset: {X.shape[0]} subjects, {X.shape[1]} brain connections")
print(f"Groups: {groups.value_counts().to_dict()}")

# Check if demographic data is available
has_demographics = 'age' in y_df.columns and 'sex' in y_df.columns

if has_demographics:
    print(f"Age range: {y_df['age'].min():.1f} - {y_df['age'].max():.1f} years")
    print(f"Sex distribution: {y_df['sex'].value_counts().to_dict()} (0=Female, 1=Male)")

    # Check for autism's known male bias
    autism_subjects = y_df[y_df['diagnosis'] == 1]
    control_subjects = y_df[y_df['diagnosis'] == 0]
    autism_male_pct = (autism_subjects['sex'] == 1).mean() * 100
    control_male_pct = (control_subjects['sex'] == 1).mean() * 100

    print(f"Male prevalence: Autism={autism_male_pct:.1f}%, Control={control_male_pct:.1f}%")
else:
    print("Demographic data not available in this dataset")

# Split data stratified by diagnosis
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

print(f"\nTraining: {len(X_train)} subjects")
print(f"Testing: {len(X_test)} subjects")
print(f"Train groups: {pd.Series(y_train).value_counts().to_dict()}")
print(f"Test groups: {pd.Series(y_test).value_counts().to_dict()}")

# Feature scaling (important for brain connectivity data)
print("\n⚖️ Standardizing connectivity features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train XGBoost classifier
print("\n🚀 Training XGBoost autism classifier...")
model = xgb.XGBClassifier(
    objective='binary:logistic',
    eval_metric='auc',
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1,
    random_state=42,
    class_weight='balanced'  # Handle potential class imbalance
)

# Cross-validation
print("🔄 Performing 5-fold cross-validation...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring='roc_auc')

print(f"CV AUC: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

# Train final model
model.fit(X_train_scaled, y_train)

# Predictions
y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

# Evaluation metrics
test_accuracy = accuracy_score(y_test, y_pred)
test_auc = roc_auc_score(y_test, y_pred_proba)

print(f"\n📈 Autism Classification Results:")
print(f"Test Accuracy: {test_accuracy:.3f}")
print(f"Test AUC: {test_auc:.3f}")

print(f"\n📋 Detailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Control', 'Autism']))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print(f"\nConfusion Matrix:")
print(f"              Predicted")
print(f"Actual    Control  Autism")
print(f"Control      {cm[0,0]:3d}     {cm[0,1]:3d}")
print(f"Autism       {cm[1,0]:3d}     {cm[1,1]:3d}")

# Visualization: Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Control', 'Autism'],
            yticklabels=['Control', 'Autism'])
plt.title('Autism Classification Confusion Matrix')
plt.ylabel('True Diagnosis')
plt.xlabel('Predicted Diagnosis')
plt.tight_layout()
plt.savefig('autism_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()

# Feature importance analysis
print(f"\n🧠 Analyzing most discriminative brain connections...")
feature_importance = model.feature_importances_
top_features_idx = np.argsort(feature_importance)[-20:]

# Create feature importance plot
plt.figure(figsize=(12, 10))
top_importance = feature_importance[top_features_idx]
top_features = [X.columns[i] for i in top_features_idx]

plt.barh(range(len(top_features)), top_importance)
plt.xlabel('Feature Importance')
plt.ylabel('Brain Connections')
plt.title('Top 20 Brain Connections for Autism Classification')

# Clean up connection names for display
display_names = []
for name in top_features:
    if 'conn_' in name:
        parts = name.replace('conn_', '').split('_')
        if len(parts) >= 2:
            display_names.append(f"Region {parts[0]} ↔ Region {parts[1]}")
        else:
            display_names.append(name)
    else:
        display_names.append(name)

plt.yticks(range(len(display_names)), display_names)
plt.tight_layout()
plt.savefig('autism_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()

# SHAP analysis for model interpretability
print(f"\n🔍 Performing SHAP analysis...")
explainer = shap.TreeExplainer(model)
X_test_sample = pd.DataFrame(X_test_scaled[:30], columns=X.columns)  # Sample for speed
shap_values = explainer.shap_values(X_test_sample)

# SHAP summary plot
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_test_sample, show=False, max_display=15)
plt.title('SHAP Analysis: Brain Connections Impact on Autism Classification')
plt.tight_layout()
plt.savefig('autism_shap_analysis.png', dpi=150, bbox_inches='tight')
plt.close()

# Demographic analysis (if available)
if has_demographics:
    print(f"\n👥 Demographic Analysis:")
    test_demographics = y_df.iloc[X_test.index]

    # Accuracy by sex
    for sex, sex_name in [(0, 'Female'), (1, 'Male')]:
        sex_mask = test_demographics['sex'] == sex
        if sex_mask.sum() > 0:
            sex_accuracy = accuracy_score(y_test[sex_mask], y_pred[sex_mask])
            print(f"{sex_name} accuracy: {sex_accuracy:.3f} (n={sex_mask.sum()})")
else:
    print(f"\n👥 Demographics not available for analysis")

# Performance summary
print(f"\n🎯 Summary:")
print(f"• Dataset: ABIDE autism brain connectivity")
print(f"• Model: XGBoost with {X.shape[1]} connectivity features")
print(f"• Performance: {test_accuracy:.1%} accuracy, {test_auc:.3f} AUC")
print(f"• Clinical relevance: Real autism vs control classification")

print(f"\n✅ Analysis complete!")
print(f"📁 Generated files:")
print(f"  - autism_confusion_matrix.png: Classification results")
print(f"  - autism_feature_importance.png: Top discriminative connections")
print(f"  - autism_shap_analysis.png: Model interpretability")

# Save model performance details
results = {
    'accuracy': test_accuracy,
    'auc': test_auc,
    'cv_auc_mean': cv_scores.mean(),
    'cv_auc_std': cv_scores.std(),
    'n_features': X.shape[1],
    'n_subjects': X.shape[0]
}

results_path = data_dir / "autism_classification_results.json"
import json
with open(results_path, 'w') as f:
    json.dump(results, f, indent=2)

print(f"  - autism_classification_results.json: Detailed metrics")
print(f"\n🧠 Real autism classification model ready for clinical insights!")