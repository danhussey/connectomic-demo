# ABIDE Autism Classification: Ablation Study

This notebook analyzes:
1. **Cross-site generalization**: How well do models trained on one site generalize to others?
2. **Learning curves**: How much data is needed before diminishing returns?
3. **Multi-site benefit**: Does pooling data from multiple sites improve performance?


```python
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from nilearn import datasets
from nilearn.connectome import sym_matrix_to_vec
from sklearn.model_selection import StratifiedKFold, learning_curve, cross_val_score
from sklearn.metrics import accuracy_score, roc_auc_score
import xgboost as xgb

# Set random seeds for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
```

## 1. Load ABIDE Dataset with Site Information


```python
# Create data directory
data_dir = Path("data")
data_dir.mkdir(exist_ok=True)

print("Loading ABIDE dataset with AAL atlas...")
abide = datasets.fetch_abide_pcp(
    data_dir=str(data_dir),
    pipeline='cpac',
    band_pass_filtering=True,
    global_signal_regression=False,
    derivatives=['rois_aal'],
    quality_checked=True
)

# Load AAL atlas for region names
aal_atlas = datasets.fetch_atlas_aal()
aal_labels = aal_atlas.labels

print(f"Loaded {len(abide.phenotypic)} subjects with {len(aal_labels)} AAL regions")
```

    Loading ABIDE dataset with AAL atlas...
    [fetch_abide_pcp] Dataset found in data/ABIDE_pcp
    [fetch_atlas_aal] Dataset found in /Users/danielhussey/nilearn_data/aal_SPM12
    Loaded 871 subjects with 117 AAL regions



```python
# Extract connectivity matrices and phenotypic data
print("Computing connectivity matrices...")

connectivity_matrices = []
phenotypic_data = []

for i, rois_data in enumerate(abide.rois_aal):
    try:
        if isinstance(rois_data, np.ndarray):
            pass
        elif isinstance(rois_data, str):
            rois_data = pd.read_csv(rois_data, sep='\t').values
        else:
            raise ValueError(f"Unexpected data type: {type(rois_data)}")

        correlation_matrix = np.corrcoef(rois_data.T)
        connectivity_vector = sym_matrix_to_vec(correlation_matrix, discard_diagonal=True)
        
        connectivity_matrices.append(connectivity_vector)
        phenotypic_data.append(abide.phenotypic.iloc[i])
        
        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{len(abide.rois_aal)} subjects...")
    except Exception as e:
        continue

print(f"Successfully processed {len(connectivity_matrices)} subjects")
```

    Computing connectivity matrices...
      Processed 100/871 subjects...
      Processed 200/871 subjects...
      Processed 300/871 subjects...
      Processed 400/871 subjects...
      Processed 500/871 subjects...
      Processed 600/871 subjects...
      Processed 700/871 subjects...
      Processed 800/871 subjects...
    Successfully processed 871 subjects



```python
# Create feature matrix
X = pd.DataFrame(connectivity_matrices)

# Generate feature names
n_regions = len(aal_labels)
feature_names = []
for i in range(n_regions):
    for j in range(i + 1, n_regions):
        feature_names.append(f"{aal_labels[i]}--{aal_labels[j]}")

X.columns = feature_names[:X.shape[1]]

# Create labels and site information
phenotypic_df = pd.DataFrame(phenotypic_data)
y = (phenotypic_df['DX_GROUP'] == 1).astype(int)  # 1 = Autism, 0 = Control
sites = phenotypic_df['SITE_ID'].values

print(f"Feature matrix shape: {X.shape}")
print(f"Total subjects: {len(y)} ({y.sum()} autism, {(~y.astype(bool)).sum()} control)")
print(f"Number of sites: {len(np.unique(sites))}")
```

    Feature matrix shape: (871, 6670)
    Total subjects: 871 (403 autism, 468 control)
    Number of sites: 20


## 2. Site Distribution Analysis


```python
# Analyze site distribution
site_stats = pd.DataFrame({
    'site': sites,
    'diagnosis': ['Autism' if label == 1 else 'Control' for label in y]
})

site_counts = site_stats.groupby(['site', 'diagnosis']).size().unstack(fill_value=0)
site_counts['Total'] = site_counts.sum(axis=1)
site_counts = site_counts.sort_values('Total', ascending=False)

print("\nSubjects per site:")
print(site_counts)

# Identify sites with sufficient data for within-site training (≥40 subjects)
sites_with_sufficient_data = site_counts[site_counts['Total'] >= 40].index.tolist()
print(f"\nSites with ≥40 subjects: {len(sites_with_sufficient_data)}")
print(sites_with_sufficient_data)
```

    
    Subjects per site:
    diagnosis  Autism  Control  Total
    site                             
    NYU            74       98    172
    UM_1           34       52     86
    USM            43       24     67
    UCLA_1         37       27     64
    PITT           24       26     50
    MAX_MUN        19       27     46
    TRINITY        19       25     44
    YALE           22       19     41
    UM_2           13       21     34
    KKI            12       21     33
    LEUVEN_1       14       14     28
    LEUVEN_2       12       16     28
    OLIN           14       14     28
    SDSU            8       19     27
    SBL            12       14     26
    STANFORD       12       13     25
    OHSU           12       13     25
    UCLA_2         11       10     21
    CALTECH         5       10     15
    CMU             6        5     11
    
    Sites with ≥40 subjects: 8
    ['NYU', 'UM_1', 'USM', 'UCLA_1', 'PITT', 'MAX_MUN', 'TRINITY', 'YALE']



```python
# Plot site distribution
fig, ax = plt.subplots(figsize=(14, 8))

site_counts_plot = site_counts.drop('Total', axis=1)
site_counts_plot.plot(kind='barh', stacked=True, ax=ax, color=['#e74c3c', '#3498db'])

ax.set_xlabel('Number of Subjects', fontsize=12)
ax.set_ylabel('Site', fontsize=12)
ax.set_title('ABIDE Dataset: Subject Distribution Across Sites', fontsize=14, fontweight='bold')
ax.legend(title='Diagnosis', fontsize=10)
ax.axvline(x=40, color='green', linestyle='--', linewidth=2, label='Min for within-site training')

plt.tight_layout()
plt.savefig('site_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

print("✓ Saved: site_distribution.png")
```


    
![png](output_8_0.png)
    


    ✓ Saved: site_distribution.png


## 3. Within-Site Performance

Train and test on the same site to establish single-site baselines.


```python
# Train within-site models
within_site_results = []

print("Training within-site models...\n")

for site in sites_with_sufficient_data:
    # Get data for this site
    site_mask = sites == site
    X_site = X[site_mask]
    y_site = y[site_mask]
    
    # Check if site has both classes
    if len(np.unique(y_site)) < 2:
        print(f"Skipping {site}: only one class present")
        continue
    
    # 5-fold cross-validation
    model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        n_estimators=100,
        max_depth=5,
        learning_rate=0.05,
        random_state=RANDOM_STATE
    )
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_site, y_site, cv=cv, scoring='accuracy')
    
    within_site_results.append({
        'site': site,
        'n_subjects': len(y_site),
        'n_autism': y_site.sum(),
        'n_control': len(y_site) - y_site.sum(),
        'accuracy_mean': scores.mean(),
        'accuracy_std': scores.std()
    })
    
    print(f"{site:20s} (n={len(y_site):3d}): {scores.mean():.3f} ± {scores.std():.3f}")

within_site_df = pd.DataFrame(within_site_results)
print(f"\nMean within-site accuracy: {within_site_df['accuracy_mean'].mean():.3f}")
```

    Training within-site models...
    
    NYU                  (n=172): 0.628 ± 0.049
    UM_1                 (n= 86): 0.535 ± 0.039
    USM                  (n= 67): 0.610 ± 0.067
    UCLA_1               (n= 64): 0.546 ± 0.062
    PITT                 (n= 50): 0.500 ± 0.089
    MAX_MUN              (n= 46): 0.369 ± 0.084
    TRINITY              (n= 44): 0.592 ± 0.046
    YALE                 (n= 41): 0.367 ± 0.081
    
    Mean within-site accuracy: 0.518


## 4. Cross-Site Generalization (Leave-One-Site-Out)

Train on N-1 sites, test on the held-out site.


```python
# Leave-one-site-out cross-validation
loso_results = []

print("Running leave-one-site-out cross-validation...\n")

unique_sites = np.unique(sites)

for test_site in unique_sites:
    # Split data
    test_mask = sites == test_site
    train_mask = ~test_mask
    
    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]
    
    # Check if test site has both classes
    if len(np.unique(y_test)) < 2 or len(y_test) < 10:
        print(f"Skipping {test_site}: insufficient test data")
        continue
    
    # Train model
    model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        n_estimators=100,
        max_depth=5,
        learning_rate=0.05,
        random_state=RANDOM_STATE
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) == 2 else np.nan
    
    loso_results.append({
        'test_site': test_site,
        'n_train': len(y_train),
        'n_test': len(y_test),
        'accuracy': accuracy,
        'roc_auc': roc_auc
    })
    
    print(f"Test site: {test_site:20s} (n_test={len(y_test):3d}): Acc={accuracy:.3f}, AUC={roc_auc:.3f}")

loso_df = pd.DataFrame(loso_results)
print(f"\nMean cross-site accuracy: {loso_df['accuracy'].mean():.3f} ± {loso_df['accuracy'].std():.3f}")
print(f"Mean cross-site ROC-AUC: {loso_df['roc_auc'].mean():.3f} ± {loso_df['roc_auc'].std():.3f}")
```

    Running leave-one-site-out cross-validation...
    
    Test site: CALTECH              (n_test= 15): Acc=0.800, AUC=0.700
    Test site: CMU                  (n_test= 11): Acc=0.545, AUC=0.867
    Test site: KKI                  (n_test= 33): Acc=0.485, AUC=0.567
    Test site: LEUVEN_1             (n_test= 28): Acc=0.607, AUC=0.714
    Test site: LEUVEN_2             (n_test= 28): Acc=0.643, AUC=0.688
    Test site: MAX_MUN              (n_test= 46): Acc=0.609, AUC=0.587
    Test site: NYU                  (n_test=172): Acc=0.651, AUC=0.694
    Test site: OHSU                 (n_test= 25): Acc=0.640, AUC=0.609
    Test site: OLIN                 (n_test= 28): Acc=0.750, AUC=0.786
    Test site: PITT                 (n_test= 50): Acc=0.640, AUC=0.694
    Test site: SBL                  (n_test= 26): Acc=0.577, AUC=0.649
    Test site: SDSU                 (n_test= 27): Acc=0.667, AUC=0.645
    Test site: STANFORD             (n_test= 25): Acc=0.560, AUC=0.545
    Test site: TRINITY              (n_test= 44): Acc=0.682, AUC=0.705
    Test site: UCLA_1               (n_test= 64): Acc=0.531, AUC=0.686
    Test site: UCLA_2               (n_test= 21): Acc=0.667, AUC=0.755
    Test site: UM_1                 (n_test= 86): Acc=0.640, AUC=0.649
    Test site: UM_2                 (n_test= 34): Acc=0.676, AUC=0.718
    Test site: USM                  (n_test= 67): Acc=0.582, AUC=0.694
    Test site: YALE                 (n_test= 41): Acc=0.659, AUC=0.701
    
    Mean cross-site accuracy: 0.631 ± 0.073
    Mean cross-site ROC-AUC: 0.683 ± 0.074



```python
# Plot within-site vs cross-site comparison
fig, ax = plt.subplots(figsize=(12, 6))

# Merge dataframes for sites present in both
comparison_data = []

for _, row in loso_df.iterrows():
    site = row['test_site']
    comparison_data.append({
        'Site': site,
        'Type': 'Cross-Site (LOSO)',
        'Accuracy': row['accuracy']
    })

for _, row in within_site_df.iterrows():
    site = row['site']
    comparison_data.append({
        'Site': site,
        'Type': 'Within-Site',
        'Accuracy': row['accuracy_mean']
    })

comparison_df = pd.DataFrame(comparison_data)

# Box plot comparison
sns.boxplot(data=comparison_df, x='Type', y='Accuracy', ax=ax, palette=['#3498db', '#e74c3c'])
sns.swarmplot(data=comparison_df, x='Type', y='Accuracy', ax=ax, color='black', alpha=0.5, size=4)

ax.set_ylabel('Accuracy', fontsize=12)
ax.set_xlabel('Evaluation Type', fontsize=12)
ax.set_title('Within-Site vs Cross-Site Performance', fontsize=14, fontweight='bold')
ax.axhline(y=0.5, color='gray', linestyle='--', linewidth=1, label='Chance')

plt.tight_layout()
plt.savefig('within_vs_cross_site.png', dpi=300, bbox_inches='tight')
plt.show()

print("✓ Saved: within_vs_cross_site.png")
```


    
![png](output_13_0.png)
    


    ✓ Saved: within_vs_cross_site.png


## 5. Learning Curves

Analyze how performance scales with training set size.


```python
# Compute learning curves
print("Computing learning curves...\n")

model = xgb.XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    n_estimators=100,
    max_depth=5,
    learning_rate=0.05,
    random_state=RANDOM_STATE
)

train_sizes = np.linspace(0.1, 1.0, 10)

train_sizes_abs, train_scores, test_scores = learning_curve(
    model, X, y,
    train_sizes=train_sizes,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    random_state=RANDOM_STATE
)

train_scores_mean = train_scores.mean(axis=1)
train_scores_std = train_scores.std(axis=1)
test_scores_mean = test_scores.mean(axis=1)
test_scores_std = test_scores.std(axis=1)

print("Training samples -> Test accuracy:")
for size, score in zip(train_sizes_abs, test_scores_mean):
    print(f"  {int(size):4d} samples: {score:.3f}")
```

    Computing learning curves...
    
    Training samples -> Test accuracy:
        69 samples: 0.579
       139 samples: 0.557
       208 samples: 0.573
       278 samples: 0.577
       348 samples: 0.568
       417 samples: 0.588
       487 samples: 0.577
       556 samples: 0.588
       626 samples: 0.604
       696 samples: 0.633



```python
# Plot learning curves
fig, ax = plt.subplots(figsize=(12, 8))

ax.plot(train_sizes_abs, train_scores_mean, 'o-', color='#e74c3c', 
        label='Training accuracy', linewidth=2, markersize=8)
ax.fill_between(train_sizes_abs, 
                 train_scores_mean - train_scores_std,
                 train_scores_mean + train_scores_std, 
                 alpha=0.2, color='#e74c3c')

ax.plot(train_sizes_abs, test_scores_mean, 'o-', color='#3498db', 
        label='Cross-validation accuracy', linewidth=2, markersize=8)
ax.fill_between(train_sizes_abs, 
                 test_scores_mean - test_scores_std,
                 test_scores_mean + test_scores_std, 
                 alpha=0.2, color='#3498db')

ax.set_xlabel('Training Set Size (subjects)', fontsize=12)
ax.set_ylabel('Accuracy', fontsize=12)
ax.set_title('Learning Curve: Accuracy vs Training Set Size', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=11)
ax.grid(True, alpha=0.3)
ax.axhline(y=0.5, color='gray', linestyle='--', linewidth=1, label='Chance')

plt.tight_layout()
plt.savefig('learning_curve.png', dpi=300, bbox_inches='tight')
plt.show()

print("✓ Saved: learning_curve.png")
```


    
![png](output_16_0.png)
    


    ✓ Saved: learning_curve.png


## 6. Summary & Statistical Analysis


```python
# Statistical comparison
from scipy import stats

# Compare within-site vs cross-site accuracies for sites in both
sites_in_both = set(within_site_df['site']).intersection(set(loso_df['test_site']))

within_site_acc = []
cross_site_acc = []

for site in sites_in_both:
    within_site_acc.append(within_site_df[within_site_df['site'] == site]['accuracy_mean'].values[0])
    cross_site_acc.append(loso_df[loso_df['test_site'] == site]['accuracy'].values[0])

if len(within_site_acc) > 0:
    t_stat, p_value = stats.ttest_rel(within_site_acc, cross_site_acc)
    print("Within-Site vs Cross-Site Statistical Test:")
    print(f"  Paired t-test: t={t_stat:.3f}, p={p_value:.4f}")
    print(f"  Mean difference: {np.mean(within_site_acc) - np.mean(cross_site_acc):.3f}")
    
    if p_value < 0.05:
        print("  Result: Statistically significant difference (p < 0.05)")
    else:
        print("  Result: No statistically significant difference (p ≥ 0.05)")
```

    Within-Site vs Cross-Site Statistical Test:
      Paired t-test: t=-2.595, p=0.0357
      Mean difference: -0.106
      Result: Statistically significant difference (p < 0.05)



```python
# Save results to CSV
within_site_df.to_csv('within_site_results.csv', index=False)
loso_df.to_csv('cross_site_results.csv', index=False)

# Save learning curve data
learning_curve_df = pd.DataFrame({
    'train_size': train_sizes_abs,
    'train_accuracy_mean': train_scores_mean,
    'train_accuracy_std': train_scores_std,
    'test_accuracy_mean': test_scores_mean,
    'test_accuracy_std': test_scores_std
})
learning_curve_df.to_csv('learning_curve_results.csv', index=False)

print("\n✓ Saved results:")
print("  - within_site_results.csv")
print("  - cross_site_results.csv")
print("  - learning_curve_results.csv")
```

    
    ✓ Saved results:
      - within_site_results.csv
      - cross_site_results.csv
      - learning_curve_results.csv


## 7. Key Findings Summary


```python
print("="*80)
print("KEY FINDINGS")
print("="*80)

print("\n1. WITHIN-SITE PERFORMANCE")
print(f"   Mean accuracy: {within_site_df['accuracy_mean'].mean():.3f} ± {within_site_df['accuracy_mean'].std():.3f}")
print(f"   Best site: {within_site_df.loc[within_site_df['accuracy_mean'].idxmax(), 'site']} "
      f"({within_site_df['accuracy_mean'].max():.3f})")
print(f"   Worst site: {within_site_df.loc[within_site_df['accuracy_mean'].idxmin(), 'site']} "
      f"({within_site_df['accuracy_mean'].min():.3f})")

print("\n2. CROSS-SITE GENERALIZATION (LOSO)")
print(f"   Mean accuracy: {loso_df['accuracy'].mean():.3f} ± {loso_df['accuracy'].std():.3f}")
print(f"   Mean ROC-AUC: {loso_df['roc_auc'].mean():.3f} ± {loso_df['roc_auc'].std():.3f}")
print(f"   Best test site: {loso_df.loc[loso_df['accuracy'].idxmax(), 'test_site']} "
      f"({loso_df['accuracy'].max():.3f})")
print(f"   Worst test site: {loso_df.loc[loso_df['accuracy'].idxmin(), 'test_site']} "
      f"({loso_df['accuracy'].min():.3f})")

if len(within_site_acc) > 0:
    generalization_gap = np.mean(within_site_acc) - np.mean(cross_site_acc)
    print(f"\n   Generalization gap: {generalization_gap:.3f}")
    print(f"   (within-site minus cross-site accuracy)")

print("\n3. LEARNING CURVE INSIGHTS")
print(f"   Accuracy at 10% data ({int(train_sizes_abs[0])} samples): {test_scores_mean[0]:.3f}")
print(f"   Accuracy at 50% data ({int(train_sizes_abs[4])} samples): {test_scores_mean[4]:.3f}")
print(f"   Accuracy at 100% data ({int(train_sizes_abs[-1])} samples): {test_scores_mean[-1]:.3f}")

# Calculate marginal gain (50% to 100%)
marginal_gain = test_scores_mean[-1] - test_scores_mean[4]
print(f"   Marginal gain (50% → 100%): {marginal_gain:.3f}")

if marginal_gain < 0.02:
    print(f"   → Diminishing returns observed: limited benefit from >50% data")
else:
    print(f"   → Continued improvement: more data still beneficial")

print("\n" + "="*80)
```

    ================================================================================
    KEY FINDINGS
    ================================================================================
    
    1. WITHIN-SITE PERFORMANCE
       Mean accuracy: 0.518 ± 0.102
       Best site: NYU (0.628)
       Worst site: YALE (0.367)
    
    2. CROSS-SITE GENERALIZATION (LOSO)
       Mean accuracy: 0.631 ± 0.073
       Mean ROC-AUC: 0.683 ± 0.074
       Best test site: CALTECH (0.800)
       Worst test site: KKI (0.485)
    
       Generalization gap: -0.106
       (within-site minus cross-site accuracy)
    
    3. LEARNING CURVE INSIGHTS
       Accuracy at 10% data (69 samples): 0.579
       Accuracy at 50% data (348 samples): 0.568
       Accuracy at 100% data (696 samples): 0.633
       Marginal gain (50% → 100%): 0.064
       → Continued improvement: more data still beneficial
    
    ================================================================================

