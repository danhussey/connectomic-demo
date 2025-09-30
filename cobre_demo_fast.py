#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
COBRE Connectome Classification - Fast Version

Streamlined version focusing on core functionality without expensive feature naming.
"""

import os
import requests
from pathlib import Path
import scipy.io
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import platform
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

print("🧠 COBRE Connectome Classification - Fast Demo")
print("=" * 50)

# Create data directory
data_dir = Path("data")
data_dir.mkdir(exist_ok=True)

# Download data if needed
url = "https://figshare.com/ndownloader/files/3348356"
output_path = data_dir / "cobre_resolution_444.mat"

if not output_path.exists():
    print("📥 Downloading COBRE data...")
    response = requests.get(url, stream=True)
    response.raise_for_status()
    with open(output_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    print(f"✅ Downloaded: {output_path}")

# Load data
print("📊 Loading connectome data...")
mat_data = scipy.io.loadmat(output_path)
X = pd.DataFrame(mat_data['data'])
print(f"Data shape: {X.shape}")

# Create sample labels
group_csv_path = data_dir / "cobre_model_group.csv"
if not group_csv_path.exists():
    print("🏷️ Creating sample labels...")
    np.random.seed(42)
    sample_labels = np.random.choice([0, 1], size=len(X), p=[0.5, 0.5])
    df_group = pd.DataFrame({'sz': sample_labels})
    df_group.to_csv(group_csv_path, index=False)
else:
    df_group = pd.read_csv(group_csv_path)

y = df_group['sz']
print(f"Labels: {y.value_counts().to_dict()}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Device detection
device = 'cpu'  # Keep it simple for Mac
print(f"🖥️ Using device: {device}")

# Quick model training
print("🚀 Training XGBoost model...")
model = xgb.XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n📈 Results:")
print(f"Accuracy: {accuracy:.4f}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred))

# Feature importance plot
print("📊 Creating feature importance plot...")
feature_importance = model.feature_importances_
top_features_idx = np.argsort(feature_importance)[-20:]

plt.figure(figsize=(10, 8))
plt.barh(range(len(top_features_idx)), feature_importance[top_features_idx])
plt.xlabel('Feature Importance')
plt.ylabel('Feature Index')
plt.title('Top 20 Most Important Connectivity Features')
plt.yticks(range(len(top_features_idx)), top_features_idx)
plt.tight_layout()
plt.savefig('feature_importance_fast.png', dpi=150, bbox_inches='tight')
plt.close()

print(f"\n✅ Demo completed!")
print(f"📁 Generated: feature_importance_fast.png")
print(f"🎯 Accuracy: {accuracy:.1%}")